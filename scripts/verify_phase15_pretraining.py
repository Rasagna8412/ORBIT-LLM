"""Controlled Phase 15 verification of the dedicated pretraining pipeline (no full pretraining)."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.storage import DocumentMemmapDataset
from orbit.model import ORBITConfig, ORBITModel
from orbit.training import ORBITTrainer, TrainingConfig, create_dataloader, verify_checkpoint_integrity
from orbit.utilities import detect_hardware, get_memory_stats, resolve_device, set_seed

REPORT_PATH = PROJECT_ROOT / "data" / "manifests" / "phase15_pipeline_verification_report.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_protected_hashes() -> Dict[str, str]:
    protected_paths = [
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT / "orbit" / "model",
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "cleaned",
        PROJECT_ROOT / "data" / "deduplicated",
        PROJECT_ROOT / "data" / "training",
        PROJECT_ROOT / "data" / "validation",
        PROJECT_ROOT / "data" / "tokenized",
        PROJECT_ROOT / "configs" / "model_config.json",
        PROJECT_ROOT / "configs" / "model_config_small.json",
        PROJECT_ROOT / "configs" / "training_config.json",
        PROJECT_ROOT / "configs" / "training_config_gpu.json",
        PROJECT_ROOT / "configs" / "generation_config.json",
    ]
    hashes: Dict[str, str] = {}
    for target in protected_paths:
        if target.is_file():
            hashes[str(target.relative_to(PROJECT_ROOT))] = _sha256_file(target)
        elif target.is_dir():
            for p in sorted(target.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    hashes[str(p.relative_to(PROJECT_ROOT))] = _sha256_file(p)
    return hashes


def _verify_protected_hashes(before: Dict[str, str]) -> Dict[str, Any]:
    after = _snapshot_protected_hashes()
    mismatches: List[Dict[str, Any]] = []
    for k, digest in before.items():
        if k not in after or after[k] != digest:
            mismatches.append({"path": k, "before": digest, "after": after.get(k)})
    added = sorted(set(after.keys()) - set(before.keys()))
    for k in added:
        mismatches.append({"path": k, "before": None, "after": after[k]})
    return {
        "protected_files_checked": len(before),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def main() -> int:
    before_hashes = _snapshot_protected_hashes()
    hw = detect_hardware()
    if not hw.cuda_available:
        raise RuntimeError("Phase 15 GPU dry-run verification requires CUDA PyTorch.")

    device = resolve_device("cuda")
    cfg_path = PROJECT_ROOT / "configs" / "pretraining_config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_cfg = ORBITConfig.from_json(PROJECT_ROOT / cfg_json["model_config_path"])

    # Verify launcher AST strictly excludes packed MultiShardMemmapDataset
    pretrain_tree = ast.parse((PROJECT_ROOT / "scripts" / "pretrain.py").read_text(encoding="utf-8"))
    imported_names = {
        alias.name
        for node in ast.walk(pretrain_tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    referenced_names = {node.id for node in ast.walk(pretrain_tree) if isinstance(node, ast.Name)}
    assert "MultiShardMemmapDataset" not in imported_names
    assert "MultiShardMemmapDataset" not in referenced_names
    assert "DocumentMemmapDataset" in imported_names and "DocumentMemmapDataset" in referenced_names

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_dir = tmp / "pretrain_ckpts"
        log_dir = tmp / "pretrain_logs"

        # 1. Preflight check via real CLI script
        preflight_proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "pretrain.py"),
                "--config",
                str(cfg_path),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--log-dir",
                str(log_dir),
                "--preflight-only",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        preflight_res = json.loads(preflight_proc.stdout)

        # 2. Initial 8-step controlled GPU dry run via real CLI script (isolated temp dir)
        run1 = subprocess.run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "pretrain.py"),
                "--config",
                str(cfg_path),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--log-dir",
                str(log_dir),
                "--max-steps",
                "8",
                "--warmup-steps",
                "4",
                "--eval-interval",
                "4",
                "--max-eval-batches",
                "16",
                "--save-interval",
                "4",
                "--log-interval",
                "2",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        summary1 = json.loads((log_dir / "pretrain_last_summary.json").read_text(encoding="utf-8"))
        assert summary1["steps_completed"] == 8
        assert summary1["amp_enabled"] is True
        assert summary1["amp_dtype"] == "torch.bfloat16"
        assert summary1["interrupted"] is False
        assert (ckpt_dir / "orbit_pretraining_step_4.pt").is_file()
        assert (ckpt_dir / "orbit_pretraining_step_8.pt").is_file()
        assert (ckpt_dir / "orbit_pretraining_latest.pt").is_file()

        payload_step8 = verify_checkpoint_integrity(
            ckpt_dir / "orbit_pretraining_step_8.pt",
            expected_config=model_cfg,
        )

        # 3. Graceful SIGINT signal interruption at step 10 using child harness calling real pretrain.main()
        interrupt_driver = tmp / "interrupt_driver.py"
        interrupt_driver.write_text(
            "\n".join(
                [
                    "import os, signal, sys",
                    f"sys.path.insert(0, {str(PROJECT_ROOT)!r})",
                    "from orbit.training.trainer import ORBITTrainer",
                    "from scripts.pretrain import main as pretrain_main",
                    "_orig_step = None",
                    "# Hook ORBITTrainer.save/metrics.record to fire real SIGINT right after step 10 completes",
                    "from orbit.training.metrics import TrainingMetricsTracker",
                    "_orig_record = TrainingMetricsTracker.record",
                    "def _sigint_on_step_10(self, *args, **kwargs):",
                    "    res = _orig_record(self, *args, **kwargs)",
                    "    if res.step == 10:",
                    "        signal.raise_signal(signal.SIGINT)",
                    "    return res",
                    "TrainingMetricsTracker.record = _sigint_on_step_10",
                    f"rc = pretrain_main(['--config', {str(cfg_path)!r}, '--checkpoint-dir', {str(ckpt_dir)!r}, '--log-dir', {str(log_dir)!r}, '--resume', '--max-steps', '14', '--warmup-steps', '4', '--eval-interval', '0', '--save-interval', '12', '--log-interval', '1'])",
                    "raise SystemExit(rc)",
                ]
            ),
            encoding="utf-8",
        )
        run2_int = subprocess.run(
            [sys.executable, "-u", str(interrupt_driver)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert run2_int.returncode == 130, (
            f"Expected exit code 130 on graceful SIGINT, got {run2_int.returncode}\n"
            f"STDOUT:\n{run2_int.stdout}\nSTDERR:\n{run2_int.stderr}"
        )
        summary2 = json.loads((log_dir / "pretrain_last_summary.json").read_text(encoding="utf-8"))
        assert summary2["interrupted"] is True
        assert summary2["steps_completed"] == 10
        assert (ckpt_dir / "orbit_pretraining_interrupted.pt").is_file()
        payload_int = verify_checkpoint_integrity(
            ckpt_dir / "orbit_pretraining_interrupted.pt",
            expected_config=model_cfg,
        )
        assert payload_int.step == 10

        # 4. Automatic resume from latest valid checkpoint to step 12 via real CLI script
        run3_res = subprocess.run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "pretrain.py"),
                "--config",
                str(cfg_path),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--log-dir",
                str(log_dir),
                "--resume",
                "--max-steps",
                "12",
                "--warmup-steps",
                "4",
                "--eval-interval",
                "12",
                "--max-eval-batches",
                "16",
                "--save-interval",
                "12",
                "--log-interval",
                "1",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        summary3 = json.loads((log_dir / "pretrain_last_summary.json").read_text(encoding="utf-8"))
        assert summary3["steps_completed"] == 12
        assert summary3["interrupted"] is False
        assert (ckpt_dir / "orbit_pretraining_step_12.pt").is_file()
        payload_step12 = verify_checkpoint_integrity(
            ckpt_dir / "orbit_pretraining_step_12.pt",
            expected_config=model_cfg,
        )
        assert payload_step12.step == 12

        # 5. Confirm validation isolation & parameter mutation on real validation shard
        val_ds = DocumentMemmapDataset(PROJECT_ROOT / "data" / "tokenized" / "validation", context_length=256)
        train_ds = DocumentMemmapDataset(PROJECT_ROOT / "data" / "tokenized" / "training", context_length=256)
        try:
            set_seed(42)
            init_model = ORBITModel(model_cfg)
            init_emb = init_model.token_embedding.embedding.weight.detach().clone()

            resumed_model = ORBITModel(model_cfg).to(device)
            val_loader = create_dataloader(val_ds, batch_size=8, shuffle=False, pin_memory=True)
            train_loader = create_dataloader(train_ds, batch_size=8, shuffle=False, pin_memory=True)
            eval_trainer = ORBITTrainer(
                resumed_model,
                train_loader=train_loader,
                val_loader=val_loader,
                config=TrainingConfig(
                    device="cuda",
                    batch_size=8,
                    gradient_accumulation_steps=4,
                    amp_dtype="bfloat16",
                    use_amp=True,
                    max_eval_batches=16,
                    checkpoint_dir=str(tmp / "eval_ckpts"),
                    log_dir=str(tmp / "eval_logs"),
                    training_stage="pretraining",
                ),
            )
            eval_trainer.resume_from_checkpoint(ckpt_dir / "orbit_pretraining_step_12.pt")
            after_emb = resumed_model.token_embedding.embedding.weight.detach().cpu()
            weight_delta_from_init = float((after_emb - init_emb).abs().max().item())
            assert weight_delta_from_init > 0.0

            eval_before = [p.detach().clone() for p in resumed_model.parameters()]
            resumed_model.train()
            val_loss_16 = eval_trainer.evaluate()
            assert resumed_model.training is True
            assert val_loss_16 is not None and val_loss_16 > 0.0
            eval_mutated = any(
                not torch.equal(p_b, p_a.detach())
                for p_b, p_a in zip(eval_before, resumed_model.parameters())
            )
            eval_populated_grads = any(p.grad is not None for p in resumed_model.parameters())
            assert not eval_mutated
            assert not eval_populated_grads
            eval_trainer.close()
        finally:
            val_ds.close()
            train_ds.close()

        # Verify step metrics history captured all 12 steps cleanly
        metrics_lines = [
            json.loads(line)
            for line in (log_dir / "metrics_pretraining.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        all_finite = all(
            torch.isfinite(torch.tensor(m["train_loss"])).item()
            and torch.isfinite(torch.tensor(m["grad_norm"])).item()
            for m in metrics_lines
        )
        assert all_finite and len(metrics_lines) == 12

    integrity = _verify_protected_hashes(before_hashes)
    assert integrity["mismatch_count"] == 0, f"Protected files modified: {integrity['mismatches']}"
    assert not (PROJECT_ROOT / "checkpoints" / "pretraining_v1").exists()

    report = {
        "phase": "phase_15_pipeline_verification",
        "hardware": hw.to_dict(),
        "config": cfg_json,
        "dataset_exclusively_document_aligned": True,
        "packed_sequences_forbidden": True,
        "preflight_summary": {
            "status": preflight_res["status"],
            "training_documents": preflight_res["run_config"]["datasets"]["training_documents"],
            "training_tokens": preflight_res["run_config"]["datasets"]["training_tokens"],
            "training_windows": preflight_res["run_config"]["datasets"]["training_windows"],
            "validation_documents": preflight_res["run_config"]["datasets"]["validation_documents"],
            "validation_tokens": preflight_res["run_config"]["datasets"]["validation_tokens"],
            "validation_windows": preflight_res["run_config"]["datasets"]["validation_windows"],
            "model_parameters": preflight_res["run_config"]["parameter_summary"]["total_parameters"],
        },
        "controlled_dry_run": {
            "initial_run_8_steps": summary1,
            "sigint_interrupt_at_step_10": {
                "returncode": run2_int.returncode,
                "summary": summary2,
                "checkpoint_step": payload_int.step,
                "training_config_recorded": "training_config" in payload_int.experiment_metadata,
            },
            "resumed_run_to_step_12": summary3,
            "step_8_checkpoint_step": payload_step8.step,
            "step_12_checkpoint_step": payload_step12.step,
            "metrics_records_count": len(metrics_lines),
            "all_losses_and_grads_finite": all_finite,
            "max_embedding_delta_from_init": round(weight_delta_from_init, 6),
            "validation_isolation": {
                "val_loss_16_batches": round(val_loss_16, 6),
                "eval_mutated_weights": eval_mutated,
                "eval_populated_grads": eval_populated_grads,
            },
            "step_history_tail": metrics_lines[-4:],
        },
        "protected_integrity": integrity,
        "memory_after": get_memory_stats(device),
        "cli_stdout_tails": {
            "run1": run1.stdout.splitlines()[-8:],
            "run2_int": run2_int.stdout.splitlines()[-8:],
            "run3_res": run3_res.stdout.splitlines()[-8:],
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 15 verification report -> {REPORT_PATH}")
    print(json.dumps({
        "protected_files_checked": integrity["protected_files_checked"],
        "protected_mismatch_count": integrity["mismatch_count"],
        "step_8_loss": summary1["final_loss"],
        "interrupt_returncode": run2_int.returncode,
        "interrupt_step": payload_int.step,
        "resume_step_12_loss": summary3["final_loss"],
        "peak_gpu_memory_mb_run1": summary1["peak_gpu_memory_mb"],
        "peak_gpu_memory_mb_run3": summary3["peak_gpu_memory_mb"],
        "all_losses_and_grads_finite": all_finite,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
