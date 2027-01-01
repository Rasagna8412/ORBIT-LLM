import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch

REPO_ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit.generation import GenerationConfig
from orbit.inference import ORBITInference
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer

RUNS = Path(r"C:\orbit_runs")
OUT_DIR = RUNS / "sft_v2_2" / "phase41a_inference_investigation"
RAW_DIR = OUT_DIR / "raw_outputs"
CFG_PATH = OUT_DIR / "phase41a_experiment_configurations.json"
CKPT_PATH = RUNS / "sft_v2_2" / "phase38_training" / "checkpoints" / "orbit_instruction_tuning_best.pt"


def build_prompt_records(tok: ORBITTokenizer, inf: ORBITInference) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # 1. Phase 26 (80 prompts, seed=42, raw continuation)
    p26_cfg = json.loads((RUNS / "pretraining_v2" / "reports" / "phase26" / "evaluation_config.json").read_text(encoding="utf-8"))
    p26_ref = {
        x["id"]: x
        for x in json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_p26_c5_outputs.json").read_text(encoding="utf-8"))["models"]["sft_v2_2_best"]
    }
    for it in p26_cfg["prompts"]:
        pid = it["id"]
        ptxt = it["prompt"]
        pids = tok.encode(ptxt, add_bos=True, add_eos=False, parse_special_tokens=False)
        records.append({
            "suite": "phase26",
            "id": pid,
            "language": it["language"],
            "category": it["category"],
            "seed": 42,
            "prompt_display": ptxt,
            "prompt_ids": pids,
            "turns": None,
            "ref_c5_text": p26_ref[pid]["generated_text"],
            "ref_c5_tokens": p26_ref[pid]["tokens_generated"],
        })

    # 2. Phase 27 (48 prompts, seed=42, canonical chat)
    p27_cfg = json.loads((RUNS / "pretraining_v2" / "reports" / "phase27" / "sft_eval_benchmark.json").read_text(encoding="utf-8"))
    p27_ref = {
        x["id"]: x
        for x in json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_p27_c5_outputs.json").read_text(encoding="utf-8"))["models"]["sft_v2_2_best"]
    }
    for it in p27_cfg["items"]:
        pid = it["id"]
        turns = it["turns"]
        pids = inf.encode_conversation_prompt(turns)
        ptxt = inf.format_conversation_prompt(turns)
        records.append({
            "suite": "phase27",
            "id": pid,
            "language": it["language"],
            "category": it["category"],
            "seed": 42,
            "prompt_display": ptxt,
            "prompt_ids": pids,
            "turns": turns,
            "expected_answers": it.get("expected_signals") or it.get("expected_answers"),
            "ref_c5_text": p27_ref[pid]["generated_text"],
            "ref_c5_tokens": p27_ref[pid]["tokens_generated"],
        })

    # 3. Phase 35 (160 prompts, seed=1000+idx, canonical chat)
    p35_cfg = json.loads((RUNS / "sft_v2_1" / "phase35_evaluation" / "benchmarks" / "phase35_new_benchmark_160.json").read_text(encoding="utf-8"))
    p35_ref = {
        x["id"]: x
        for x in json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_p35_c5_outputs.json").read_text(encoding="utf-8"))["models"]["sft_v2_2_best"]
    }
    for idx, it in enumerate(p35_cfg["items"]):
        pid = it["id"]
        turns = it["turns"]
        pids = inf.encode_conversation_prompt(turns)
        ptxt = inf.format_conversation_prompt(turns)
        records.append({
            "suite": "phase35",
            "id": pid,
            "language": it["language"],
            "category": it["category"],
            "seed": 1000 + idx,
            "prompt_display": ptxt,
            "prompt_ids": pids,
            "turns": turns,
            "expected_answers": it.get("expected_answers"),
            "ref_c5_text": p35_ref[pid]["generated_text"],
            "ref_c5_tokens": p35_ref[pid]["tokens_generated"],
        })

    # 4. Phase 39 (160 prompts, seed=2000+idx, canonical chat)
    p39_cfg = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "benchmarks" / "phase39_new_benchmark_160.json").read_text(encoding="utf-8"))
    p39_ref = {
        x["id"]: x
        for x in json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_new160_c5_outputs.json").read_text(encoding="utf-8"))["models"]["sft_v2_2_best"]
    }
    for idx, it in enumerate(p39_cfg["items"]):
        pid = it["id"]
        turns = it["turns"]
        pids = inf.encode_conversation_prompt(turns)
        ptxt = inf.format_conversation_prompt(turns)
        records.append({
            "suite": "phase39",
            "id": pid,
            "language": it["language"],
            "category": it["category"],
            "seed": 2000 + idx,
            "prompt_display": ptxt,
            "prompt_ids": pids,
            "turns": turns,
            "expected_answers": it.get("expected_answers"),
            "criteria": it.get("criteria"),
            "ref_c5_text": p39_ref[pid]["generated_text"],
            "ref_c5_tokens": p39_ref[pid]["tokens_generated"],
        })

    return records


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    exp_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    model_cfg = ORBITConfig.from_json(REPO_ROOT / "configs" / "model_config.json")
    tok = ORBITTokenizer.load(REPO_ROOT / "checkpoints" / "tokenizer_production_v1")

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = ORBITModel(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    del ckpt
    gc.collect()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    inf = ORBITInference(model, tok, training_stage="instruction_tuning", checkpoint_name="sft_v2_2_best")

    prompts = build_prompt_records(tok, inf)
    assert len(prompts) == 448, f"Expected 448 prompts, got {len(prompts)}"

    # Warmup once cleanly
    _ = inf.generator.generate(prompts[0]["prompt_ids"], config=GenerationConfig(max_new_tokens=8, seed=42))
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    proc = psutil.Process()
    common = exp_cfg["locked_common_decoding_params"]

    for cfg_entry in exp_cfg["configurations"]:
        cid = cfg_entry["config_id"]
        out_path = RAW_DIR / f"{cid}.json"
        if out_path.exists():
            print(f"[SKIP] {cid} already saved at {out_path}", flush=True)
            continue

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_cfg_start = time.perf_counter()
        results = []
        parity_mismatches = 0

        for idx, rec in enumerate(prompts):
            gcfg = GenerationConfig(
                max_new_tokens=common["max_new_tokens"],
                strategy=common["strategy"],
                temperature=common["temperature"],
                top_k=common["top_k"],
                top_p=common["top_p"],
                repetition_penalty=common["repetition_penalty"],
                no_repeat_ngram_size=common["no_repeat_ngram_size"],
                penalize_prompt_tokens=common["penalize_prompt_tokens"],
                protect_utf8_bytes=common["protect_utf8_bytes"],
                ngram_soft_guard_threshold=cfg_entry["ngram_soft_guard_threshold"],
                ngram_min_remaining_prob=common["ngram_min_remaining_prob"],
                ngram_soft_penalty=cfg_entry["ngram_soft_penalty"],
                seed=rec["seed"],
                stop_on_eos=common["stop_on_eos"],
                truncate_prompt=common["truncate_prompt"],
            )
            gen_res = inf.generator.generate(rec["prompt_ids"], config=gcfg)
            gen_text = tok.decode(gen_res.generated_ids, skip_special_tokens=True)
            raw_text = tok.decode(gen_res.generated_ids, skip_special_tokens=False)

            matches_ref_c5 = (gen_text == rec["ref_c5_text"])
            if cid == "C5" and not matches_ref_c5:
                parity_mismatches += 1

            results.append({
                "suite": rec["suite"],
                "id": rec["id"],
                "language": rec["language"],
                "category": rec["category"],
                "seed": rec["seed"],
                "prompt_tokens": gen_res.prompt_length,
                "tokens_generated": gen_res.tokens_generated,
                "stopped_on_eos": gen_res.stopped_on_eos,
                "elapsed_seconds": round(gen_res.elapsed_seconds, 5),
                "tokens_per_second": round(gen_res.tokens_per_second, 2),
                "generated_ids": gen_res.generated_ids,
                "generated_text": gen_text,
                "raw_decoded_with_special": raw_text,
                "matches_phase39_c5": matches_ref_c5,
            })
            if (idx + 1) % 112 == 0:
                print(f"[{cid}] progress {idx+1}/448 ({time.perf_counter()-t_cfg_start:.1f}s)", flush=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
            reserved_vram_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
        else:
            peak_vram_mb, reserved_vram_mb = 0.0, 0.0

        vm = psutil.virtual_memory()
        payload = {
            "config_id": cid,
            "config": cfg_entry,
            "device": str(device),
            "elapsed_seconds_total": round(time.perf_counter() - t_cfg_start, 3),
            "peak_gpu_allocated_mb": peak_vram_mb,
            "peak_gpu_reserved_mb": reserved_vram_mb,
            "process_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
            "system_ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "phase39_c5_parity_mismatches": parity_mismatches if cid == "C5" else None,
            "differs_from_c5_count": sum(1 for r in results if not r["matches_phase39_c5"]),
            "total_prompts": len(results),
            "outputs": results,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[DONE] {cid} | time={payload['elapsed_seconds_total']}s | vram_peak={peak_vram_mb}MB | "
            f"diffs_vs_c5={payload['differs_from_c5_count']}/448 | c5_parity_err={parity_mismatches}",
            flush=True,
        )


if __name__ == "__main__":
    main()
