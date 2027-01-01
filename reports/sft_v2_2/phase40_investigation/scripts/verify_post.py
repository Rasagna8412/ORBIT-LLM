import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
PHASE40_DIR = Path(r"C:\orbit_runs\sft_v2_2\phase40_investigation")
BEFORE_PATH = PHASE40_DIR / "integrity_verification" / "phase40_protected_hashes_before.json"
OUT_PATH = PHASE40_DIR / "integrity_verification" / "phase40_integrity_verification.json"

KEY_CHECKPOINTS = {
    "pretrained_v0_1_latest": r"C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt",
    "pretrained_v0_2_best": r"C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt",
    "sft_v1_best": r"C:\orbit_runs\sft_v1\phase29_training\checkpoints\orbit_instruction_tuning_best.pt",
    "sft_v2_1_best": r"C:\orbit_runs\sft_v2_1\phase34_training\checkpoints\orbit_sft_v2_1_best.pt",
    "sft_v2_2_best": r"C:\orbit_runs\sft_v2_2\phase38_training\checkpoints\orbit_instruction_tuning_best.pt",
    "sft_v2_2_latest": r"C:\orbit_runs\sft_v2_2\phase38_training\checkpoints\orbit_instruction_tuning_latest.pt",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_git(args: list[str]) -> str:
    proc = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def main() -> None:
    before = json.loads(BEFORE_PATH.read_text(encoding="utf-8"))
    files_map = before["files"]

    missing = []
    mismatches = []
    verified = 0
    for p_str, meta in sorted(files_map.items()):
        p = Path(p_str)
        if not p.exists():
            missing.append(p_str)
            continue
        live_hash = sha256_file(p)
        if live_hash != meta["sha256"]:
            mismatches.append({"path": p_str, "before": meta["sha256"], "after": live_hash})
        else:
            verified += 1

    git_head_after = run_git(["rev-parse", "HEAD"])
    git_status_after = run_git(["status", "--short"])

    ckpt_summary = {}
    for label, p_str in KEY_CHECKPOINTS.items():
        p = Path(p_str)
        live = sha256_file(p)
        expected = files_map[str(p.resolve())]["sha256"]
        ckpt_summary[label] = {
            "path": p_str,
            "sha256": live,
            "unchanged": live == expected,
        }

    deliverables = []
    for cur_root, _, fns in os.walk(PHASE40_DIR):
        for fn in sorted(fns):
            full = Path(cur_root) / fn
            deliverables.append(str(full.relative_to(PHASE40_DIR)))

    result = {
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "read_only_compliance": True,
        "phase40_output_root": str(PHASE40_DIR),
        "before_snapshot_path": str(BEFORE_PATH),
        "total_protected_files": len(files_map),
        "verified_unchanged": verified,
        "missing_files": missing,
        "mismatched_files": mismatches,
        "all_protected_assets_intact": (len(missing) == 0 and len(mismatches) == 0 and verified == len(files_map)),
        "git_head_before": before["git_head"],
        "git_head_after": git_head_after,
        "git_head_unchanged": git_head_after == before["git_head"],
        "git_status_after": git_status_after,
        "git_status_clean": git_status_after == "",
        "key_checkpoints": ckpt_summary,
        "phase40_deliverable_count": len(deliverables),
        "phase40_deliverables": sorted(deliverables),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    compact = {
        "all_protected_assets_intact": result["all_protected_assets_intact"],
        "verified_unchanged": verified,
        "total_protected_files": len(files_map),
        "git_head_unchanged": result["git_head_unchanged"],
        "git_status_clean": result["git_status_clean"],
        "deliverable_count": len(deliverables),
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
