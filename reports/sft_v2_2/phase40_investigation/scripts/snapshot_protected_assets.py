import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
RUNS = Path(r"C:\orbit_runs")
OUT_DIR = RUNS / "sft_v2_2" / "phase40_investigation" / "integrity_verification"
HIST_MANIFEST = RUNS / "sft_v2_2" / "phase39_evaluation" / "logs" / "protected_hashes_before.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(base: Path, skip_dirs: set[str] | None = None) -> list[Path]:
    if not base.exists():
        return []
    out: list[Path] = []
    skip_dirs = skip_dirs or set()
    for cur_root, dirs, files in os.walk(base):
        dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]
        for fn in sorted(files):
            out.append(Path(cur_root) / fn)
    return out


def run_git(args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hist_data = json.loads(HIST_MANIFEST.read_text(encoding="utf-8"))
    hist_files = hist_data.get("files", {})

    candidate_paths: set[Path] = set()
    hist_missing: list[str] = []
    hist_mismatches: list[dict] = []

    for p_str, meta in sorted(hist_files.items()):
        p = Path(p_str)
        if not p.exists():
            hist_missing.append(p_str)
        else:
            digest = sha256_file(p)
            if digest != meta["sha256"]:
                hist_mismatches.append(
                    {"path": p_str, "expected": meta["sha256"], "actual": digest}
                )
            candidate_paths.add(p.resolve())

    # Additional protected directories to lock during Phase 40
    extra_roots = [
        (ROOT, {".git", "__pycache__", ".pytest_cache", ".venv"}),
        (RUNS / "sft_v2_2" / "processed", set()),
        (RUNS / "sft_v2_2" / "filtered", set()),
        (RUNS / "sft_v2_2" / "manifests", set()),
        (RUNS / "sft_v2_2" / "raw", set()),
        (RUNS / "sft_v2_2" / "phase37_remediation", set()),
        (RUNS / "sft_v2_2" / "phase38_training", set()),
        (RUNS / "sft_v2_2" / "phase39_evaluation", set()),
        (RUNS / "sft_v2_1" / "phase34_training" / "checkpoints", set()),
        (RUNS / "sft_v2_1" / "phase35_evaluation", set()),
        (RUNS / "sft_v1" / "phase29_training" / "checkpoints", set()),
        (RUNS / "sft_v1" / "phase30_evaluation", set()),
        (RUNS / "pretraining_v1", set()),
        (RUNS / "pretraining_v2", set()),
    ]
    for base, skip in extra_roots:
        for p in collect_files(base, skip):
            candidate_paths.add(p.resolve())

    snapshot_files: dict[str, dict] = {}
    for p in sorted(candidate_paths, key=lambda x: str(x).lower()):
        snapshot_files[str(p)] = {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }

    git_head = run_git(["rev-parse", "HEAD"])
    git_status = run_git(["status", "--short"])

    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": git_head,
        "git_status": git_status,
        "git_status_clean": git_status == "",
        "historical_manifest_path": str(HIST_MANIFEST),
        "historical_manifest_count": len(hist_files),
        "historical_missing": hist_missing,
        "historical_mismatches": hist_mismatches,
        "historical_all_intact": len(hist_missing) == 0 and len(hist_mismatches) == 0,
        "total_snapshot_files": len(snapshot_files),
        "files": snapshot_files,
    }
    out_path = OUT_DIR / "phase40_protected_hashes_before.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = {
        "git_head": git_head,
        "git_status_clean": payload["git_status_clean"],
        "historical_manifest_count": len(hist_files),
        "historical_all_intact": payload["historical_all_intact"],
        "total_snapshot_files": len(snapshot_files),
        "snapshot_path": str(out_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
