import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit.generation import AutoregressiveGenerator, GenerationConfig
from orbit.inference import ORBITInference
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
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


def load_p26_prompts():
    d = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_p26_c5_outputs.json").read_text(encoding="utf-8"))
    return d["models"]["sft_v2_2_best"]


def load_p27_prompts():
    raw = json.loads((RUNS / "pretraining_v2" / "reports" / "phase27" / "sft_eval_benchmark.json").read_text(encoding="utf-8"))
    for k in ("items", "cases", "prompts"):
        if k in raw:
            return raw[k]
    raise KeyError(list(raw.keys()))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Snapshot protected assets cleanly before Phase 41A
    before_p40 = json.loads(PHASE40_BEFORE.read_text(encoding="utf-8"))
    files_map = dict(before_p40["files"])
    # Also include all Phase 40 outputs cleanly under lock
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

    snapshot_out = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": git_head,
        "git_status_clean": git_status == "",
        "phase40_locked_intact": len(missing) == 0 and len(mismatches) == 0,
        "total_locked_files": len(files_map),
        "sft_v2_2_best_sha256": live_ckpt_sha,
        "sft_v2_2_best_matches_expected": live_ckpt_sha == EXPECTED_SHA,
        "checkpoint_integrity_check": {
            "step": ckpt_chk.step,
            "epoch": ckpt_chk.epoch,
            "training_stage": ckpt_chk.training_stage,
            "verified": True,
        },
        "files": files_map,
    }
    (OUT_DIR / "phase41a_protected_hashes_before.json").write_text(json.dumps(snapshot_out, indent=2), encoding="utf-8")

    tok = ORBITTokenizer.load(REPO_ROOT / "checkpoints" / "tokenizer_production_v1")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = ORBITModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    del ckpt
    model.cuda().eval()
    inf = ORBITInference(model, tok, training_stage="instruction_tuning", checkpoint_name="sft_v2_2_best")

    # 2. Verify GenerationConfig API behavior & canary on p35_ta_arith_1
    none_crash = None
    try:
        bad_cfg = GenerationConfig(
            max_new_tokens=4,
            strategy="top_p",
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            protect_utf8_bytes=True,
            ngram_soft_guard_threshold=0.95,
            ngram_soft_penalty=None,  # type: ignore[arg-type]
        )
        _ = inf.generator.generate([1, 5, 5, 5, 5, 5], config=bad_cfg)
        none_crash = "no_crash"
    except Exception as exc:
        none_crash = f"{type(exc).__name__}: {exc}"

    p35 = json.loads((RUNS / "sft_v2_1" / "phase35_evaluation" / "benchmarks" / "phase35_new_benchmark_160.json").read_text(encoding="utf-8"))["items"]
    ta_item = next(x for x in p35 if x["id"] == "p35_ta_arith_1")
    p35_ref = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_p35_c5_outputs.json").read_text(encoding="utf-8"))["models"]["sft_v2_2_best"]
    ta_ref = next(x for x in p35_ref if x["id"] == "p35_ta_arith_1")
    pids = inf.encode_conversation_prompt(ta_item["turns"])

    canary = {}
    for cname, th, sp in [
        ("C5_baseline_6.0", 0.95, 6.0),
        ("C5-P45_4.5", 0.95, 4.5),
        ("C5-P30_3.0", 0.95, 3.0),
        ("C5-P20_2.0", 0.95, 2.0),
        ("C5-NONE_threshold_None", None, 6.0),
        ("C5-ZERO_penalty_0.0", 0.95, 0.0),
    ]:
        gcfg = GenerationConfig(
            max_new_tokens=96,
            strategy="top_p",
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            penalize_prompt_tokens=False,
            protect_utf8_bytes=True,
            ngram_soft_guard_threshold=th,
            ngram_min_remaining_prob=0.005,
            ngram_soft_penalty=sp,
            seed=ta_ref["seed"],
            stop_on_eos=True,
            truncate_prompt=True,
        )
        res = inf.generator.generate(pids, config=gcfg)
        txt = tok.decode(res.generated_ids, skip_special_tokens=True)
        canary[cname] = {"tokens": res.tokens_generated, "eos": res.stopped_on_eos, "text": txt}

    p27_items = load_p27_prompts()
    print(json.dumps({
        "locked_files": len(files_map),
        "ckpt_ok": live_ckpt_sha == EXPECTED_SHA,
        "p27_count": len(p27_items),
        "p27_sample_keys": list(p27_items[0].keys()),
        "p26_count": len(load_p26_prompts()),
        "ngram_soft_penalty_None_test": none_crash,
        "p35_ta_arith_1_expected": ta_ref["generated_text"],
        "p35_ta_arith_1_canary": canary,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
