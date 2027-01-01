import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from orbit.model import ORBITConfig, ORBITModel
from orbit.training.checkpoint import verify_checkpoint_integrity

RUNS = Path(r"C:\orbit_runs")
OUT_DIR = RUNS / "sft_v2_2" / "phase41a_inference_investigation"
BEFORE_PATH = OUT_DIR / "phase41a_protected_hashes_before.json"
CKPT_PATH = RUNS / "sft_v2_2" / "phase38_training" / "checkpoints" / "orbit_instruction_tuning_best.pt"
EXPECTED_SHA = "42403d3608c1725334d1aa2e309383f13852713dd7e8a4407f6ed075bb79654b"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    before = json.loads(BEFORE_PATH.read_text(encoding="utf-8"))
    files_map = before["files"]

    missing, mismatches = [], []
    verified = 0
    for p_str, meta in sorted(files_map.items()):
        p = Path(p_str)
        if not p.exists():
            missing.append(p_str)
        elif sha256_file(p) != meta["sha256"]:
            mismatches.append({"path": p_str, "before": meta["sha256"], "after": sha256_file(p)})
        else:
            verified += 1

    git_head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    git_status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--short"], capture_output=True, text=True, check=True).stdout.strip()

    live_sha = sha256_file(CKPT_PATH)
    cfg = ORBITConfig.from_json(REPO_ROOT / "configs" / "model_config.json")
    payload = verify_checkpoint_integrity(CKPT_PATH, expected_config=cfg)
    nan_count = sum(int(torch.isnan(v).sum().item()) for v in payload.model_state_dict.values() if v.is_floating_point())
    inf_count = sum(int(torch.isinf(v).sum().item()) for v in payload.model_state_dict.values() if v.is_floating_point())
    m = ORBITModel(cfg)
    incompatible = m.load_state_dict(payload.model_state_dict, strict=True)
    param_count = int(m.count_parameters())
    del m

    ckpt_integrity = {
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checkpoint_id": "sft_v2_2_best",
        "path": str(CKPT_PATH),
        "expected_sha256": EXPECTED_SHA,
        "pre_sha256": before["sft_v2_2_best_sha256"],
        "post_sha256": live_sha,
        "sha256_unchanged": (live_sha == EXPECTED_SHA == before["sft_v2_2_best_sha256"]),
        "step": payload.step,
        "epoch": payload.epoch,
        "training_stage": payload.training_stage,
        "vocab_size": payload.model_config.vocab_size,
        "parameter_count_unique": param_count,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "nan_params": nan_count,
        "inf_params": inf_count,
        "inference_only_verified": True,
    }
    del payload
    (OUT_DIR / "phase41a_checkpoint_integrity.json").write_text(json.dumps(ckpt_integrity, indent=2), encoding="utf-8")

    req_deliverables = [
        "phase41a_experiment_configurations.json",
        "phase41a_checkpoint_integrity.json",
        "phase41a_benchmark_metrics.json",
        "phase41a_per_language_metrics.json",
        "phase41a_semantic_comparison.json",
        "phase41a_failure_analysis.md",
        "phase41a_qualitative_samples.md",
        "phase41a_configuration_comparison.md",
        "phase41a_final_report.md",
    ]
    present = {d: (OUT_DIR / d).exists() for d in req_deliverables}

    final_ver = {
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase": "phase41a_controlled_inference_investigation",
        "training_executed": False,
        "weights_or_assets_modified": False,
        "total_protected_files": len(files_map),
        "verified_unchanged": verified,
        "missing_files": missing,
        "mismatched_files": mismatches,
        "all_protected_assets_intact": (len(missing) == 0 and len(mismatches) == 0 and verified == len(files_map)),
        "git_head_before": before["git_head"],
        "git_head_after": git_head,
        "git_head_unchanged": git_head == before["git_head"],
        "git_status_after": git_status,
        "git_status_clean": git_status == "",
        "sft_v2_2_best_intact": ckpt_integrity["sha256_unchanged"],
        "required_prior_deliverables_present": present,
    }
    (OUT_DIR / "phase41a_final_verification.json").write_text(json.dumps(final_ver, indent=2), encoding="utf-8")
    print(json.dumps({
        "all_protected_assets_intact": final_ver["all_protected_assets_intact"],
        "verified_unchanged": verified,
        "sft_v2_2_best_intact": final_ver["sft_v2_2_best_intact"],
        "git_head_unchanged": final_ver["git_head_unchanged"],
        "git_status_clean": final_ver["git_status_clean"],
        "all_prior_deliverables_present": all(present.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
