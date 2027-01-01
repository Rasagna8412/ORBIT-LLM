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
from orbit.generation import GenerationConfig
from orbit.generation.sampler import apply_no_repeat_ngram_blocking
from orbit.model import ORBITConfig
from orbit.training.checkpoint import verify_checkpoint_integrity

RUNS = Path(r"C:\orbit_runs")
OUT_DIR = RUNS / "sft_v2_2" / "phase41a_inference_investigation"
CKPT_PATH = RUNS / "sft_v2_2" / "phase38_training" / "checkpoints" / "orbit_instruction_tuning_best.pt"
EXPECTED_SHA = "42403d3608c1725334d1aa2e309383f13852713dd7e8a4407f6ed075bb79654b"
PHASE40_BEFORE = RUNS / "sft_v2_2" / "phase40_investigation" / "integrity_verification" / "phase40_protected_hashes_before.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    before_p40 = json.loads(PHASE40_BEFORE.read_text(encoding="utf-8"))
    files_map = dict(before_p40["files"])
    for cur_root, _, fns in os.walk(RUNS / "sft_v2_2" / "phase40_investigation"):
        for fn in sorted(fns):
            p = (Path(cur_root) / fn).resolve()
            files_map[str(p)] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}

    missing, mismatches = [], []
    for p_str, meta in before_p40["files"].items():
        p = Path(p_str)
        if not p.exists():
            missing.append(p_str)
        elif sha256_file(p) != meta["sha256"]:
            mismatches.append(p_str)

    git_head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    git_status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--short"], capture_output=True, text=True, check=True).stdout.strip()

    live_ckpt_sha = sha256_file(CKPT_PATH)
    cfg = ORBITConfig.from_json(REPO_ROOT / "configs" / "model_config.json")
    ckpt_chk = verify_checkpoint_integrity(CKPT_PATH, expected_config=cfg)

    # CPU-only API validation test for soft_penalty=None when high_conf_soft_threshold=0.95 triggers
    none_penalty_error = None
    try:
        logits = torch.full((1, 10), -10.0)
        logits[0, 5] = 10.0  # >99.9% probability on token 5
        _ = apply_no_repeat_ngram_blocking(
            logits,
            token_history=[[1, 2, 5, 1, 2]],
            no_repeat_ngram_size=3,
            high_conf_soft_threshold=0.95,
            min_remaining_prob=0.005,
            soft_penalty=None,  # type: ignore[arg-type]
        )
        none_penalty_error = "no_error"
    except Exception as exc:
        none_penalty_error = f"{type(exc).__name__}: {exc}"

    snap = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": git_head,
        "git_status_clean": git_status == "",
        "prior_protected_intact": len(missing) == 0 and len(mismatches) == 0,
        "missing_count": len(missing),
        "mismatch_count": len(mismatches),
        "total_locked_files": len(files_map),
        "sft_v2_2_best_sha256": live_ckpt_sha,
        "sft_v2_2_best_matches_expected": live_ckpt_sha == EXPECTED_SHA,
        "checkpoint_payload": {
            "step": ckpt_chk.step,
            "epoch": ckpt_chk.epoch,
            "training_stage": ckpt_chk.training_stage,
            "vocab_size": ckpt_chk.model_config.vocab_size,
        },
        "api_soft_penalty_None_cpu_test": none_penalty_error,
        "files": files_map,
    }
    (OUT_DIR / "phase41a_protected_hashes_before.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print(json.dumps({
        "total_locked_files": len(files_map),
        "prior_protected_intact": snap["prior_protected_intact"],
        "sft_v2_2_best_ok": snap["sft_v2_2_best_matches_expected"],
        "git_head": git_head,
        "git_status_clean": snap["git_status_clean"],
        "api_soft_penalty_None_cpu_test": none_penalty_error,
    }, indent=2))


if __name__ == "__main__":
    main()
