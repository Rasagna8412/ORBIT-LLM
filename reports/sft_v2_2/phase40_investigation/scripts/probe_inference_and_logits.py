import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit.generation.generator import (
    _collect_utf8_byte_token_ids,
    _ends_with_incomplete_utf8,
)
from orbit.generation.sampler import (
    apply_no_repeat_ngram_blocking,
    apply_repetition_penalty,
    apply_top_k,
    apply_top_p,
)
from orbit.inference import ORBITInference
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training.sft_dataset import COMPACT_ROLE_FORMAT, encode_inference_turns

RUNS = Path(r"C:\orbit_runs")
OUT_INF = RUNS / "sft_v2_2" / "phase40_investigation" / "inference_analysis"

CHECKPOINTS = {
    "pretrained_v0_2_best": (RUNS / "pretraining_v2" / "orbit_pretraining_best.pt", "pretraining"),
    "sft_v2_1_best": (RUNS / "sft_v2_1" / "phase34_training" / "checkpoints" / "orbit_sft_v2_1_best.pt", "instruction_tuning"),
    "sft_v2_2_best": (RUNS / "sft_v2_2" / "phase38_training" / "checkpoints" / "orbit_instruction_tuning_best.pt", "instruction_tuning"),
}


def load_model_gpu(path: Path, cfg: ORBITConfig, device: torch.device) -> ORBITModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ORBITModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    del ckpt
    model.to(device)
    model.eval()
    return model


def entropy_from_probs(probs_1d: torch.Tensor) -> float:
    p = probs_1d.clamp_min(1e-12)
    return float(-(p * p.log()).sum().item())


@torch.no_grad()
def probe_p26_step0_and_cutoff_traces(tok: ORBITTokenizer, cfg: ORBITConfig, device: torch.device) -> dict[str, Any]:
    p26_data = json.loads(
        (RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_p26_c5_outputs.json").read_text(encoding="utf-8")
    )
    prompts = p26_data["models"]["sft_v2_2_best"]
    eos_id = tok.eos_token_id

    # Pick shortest premature EOS examples in sft_v2_2 for multi-step trace
    cutoff_items = [it for it in prompts if it.get("stopped_on_eos") and it.get("tokens_generated", 99) < 8]
    cutoff_items.sort(key=lambda x: (x["language"], x["tokens_generated"]))
    sample_cutoffs = cutoff_items[:6]

    results: dict[str, Any] = {"step0_by_model": {}, "cutoff_step_traces": {}}
    for m_name, (ckpt_path, stage) in CHECKPOINTS.items():
        model = load_model_gpu(ckpt_path, cfg, device)
        by_lang: dict[str, dict[str, list[float]]] = {
            l: {"p_eos": [], "rank_eos": [], "entropy": [], "top1_p": []} for l in ("en", "hi", "te", "ta")
        }
        all_p_eos, all_ranks, all_ent = [], [], []
        top40_count = 0

        for it in prompts:
            ids = tok.encode(it["prompt_text"], add_bos=True, add_eos=False, parse_special_tokens=False)
            x = torch.tensor([ids[-cfg.context_length:]], dtype=torch.long, device=device)
            out = model(x)
            logits = out.logits[0, -1].float()
            probs = F.softmax(logits, dim=-1)
            p_eos = float(probs[eos_id].item())
            rank_eos = int((probs > probs[eos_id]).sum().item())
            ent = entropy_from_probs(probs)
            top1_p = float(probs.max().item())
            lang = it["language"]
            by_lang[lang]["p_eos"].append(p_eos)
            by_lang[lang]["rank_eos"].append(rank_eos)
            by_lang[lang]["entropy"].append(ent)
            by_lang[lang]["top1_p"].append(top1_p)
            all_p_eos.append(p_eos)
            all_ranks.append(rank_eos)
            all_ent.append(ent)
            if rank_eos < 40:
                top40_count += 1

        results["step0_by_model"][m_name] = {
            "overall": {
                "count": len(prompts),
                "mean_p_eos": round(statistics.mean(all_p_eos), 6),
                "median_p_eos": round(statistics.median(all_p_eos), 6),
                "median_rank_eos": round(statistics.median(all_ranks), 1),
                "mean_entropy_nats": round(statistics.mean(all_ent), 3),
                "eos_in_top40_count": top40_count,
            },
            "per_language": {
                l: {
                    "mean_p_eos": round(statistics.mean(d["p_eos"]), 6),
                    "median_p_eos": round(statistics.median(d["p_eos"]), 6),
                    "median_rank_eos": round(statistics.median(d["rank_eos"]), 1),
                    "mean_entropy_nats": round(statistics.mean(d["entropy"]), 3),
                    "mean_top1_p": round(statistics.mean(d["top1_p"]), 4),
                    "eos_in_top40_count": sum(1 for r in d["rank_eos"] if r < 40),
                }
                for l, d in by_lang.items()
            },
        }

        # Trace actual token-by-token EOS progression on sft_v2_2's premature cutoff strings
        trace_list = []
        for it in sample_cutoffs:
            p_ids = tok.encode(it["prompt_text"], add_bos=True, add_eos=False, parse_special_tokens=False)
            g_ids = tok.encode(it["generated_text"], add_bos=False, add_eos=False, parse_special_tokens=False)
            seq = list(p_ids)
            steps = []
            # probe up to and including final step where sft_v2_2 emitted EOS
            for step_idx in range(len(g_ids) + 1):
                x = torch.tensor([seq[-cfg.context_length:]], dtype=torch.long, device=device)
                logits = model(x).logits[0, -1].float()
                probs = F.softmax(logits, dim=-1)
                p_eos = float(probs[eos_id].item())
                r_eos = int((probs > probs[eos_id]).sum().item())
                top_v, top_i = torch.topk(probs, 3)
                top3 = [{"tok": tok.decode([int(i)], skip_special_tokens=False), "p": round(float(v), 4)} for v, i in zip(top_v, top_i)]
                steps.append({
                    "step": step_idx,
                    "prefix_tail": tok.decode(seq[len(p_ids):], skip_special_tokens=False),
                    "p_eos": round(p_eos, 6),
                    "rank_eos": r_eos,
                    "top3": top3,
                })
                if step_idx < len(g_ids):
                    seq.append(g_ids[step_idx])
            trace_list.append({
                "id": it["id"],
                "language": it["language"],
                "prompt": it["prompt_text"],
                "v2_2_generated": it["generated_text"],
                "v2_2_tokens": it["tokens_generated"],
                "steps": steps,
            })
        results["cutoff_step_traces"][m_name] = trace_list
        del model
        torch.cuda.empty_cache()

    return results


@torch.no_grad()
def probe_synthetic_prior_and_p35_ta(tok: ORBITTokenizer, cfg: ORBITConfig, device: torch.device) -> dict[str, Any]:
    # Load benchmark items
    p27_bench = {
        x["id"]: x
        for x in json.loads((RUNS / "pretraining_v2" / "reports" / "phase27" / "sft_eval_benchmark.json").read_text(encoding="utf-8"))["prompts"]
    } if "prompts" in json.loads((RUNS / "pretraining_v2" / "reports" / "phase27" / "sft_eval_benchmark.json").read_text(encoding="utf-8")) else {}
    p27_raw = json.loads((RUNS / "pretraining_v2" / "reports" / "phase27" / "sft_eval_benchmark.json").read_text(encoding="utf-8"))
    if not p27_bench:
        for k in ("items", "cases", "prompts"):
            if k in p27_raw:
                p27_bench = {x["id"]: x for x in p27_raw[k]}
                break

    p35_bench = {
        x["id"]: x
        for x in json.loads((RUNS / "sft_v2_1" / "phase35_evaluation" / "benchmarks" / "phase35_new_benchmark_160.json").read_text(encoding="utf-8"))["items"]
    }
    p39_bench = {
        x["id"]: x
        for x in json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "benchmarks" / "phase39_new_benchmark_160.json").read_text(encoding="utf-8"))["items"]
    }

    target_probes = [
        ("sft_en_inst_1", p27_bench.get("sft_en_inst_1")),
        ("sft_en_multi_1", p27_bench.get("sft_en_multi_1")),
        ("p35_en_fact_1", p35_bench.get("p35_en_fact_1")),
        ("p35_en_inst_1", p35_bench.get("p35_en_inst_1")),
        ("p39_en_ctx_2", p39_bench.get("p39_en_ctx_2")),
        ("p39_en_mt_4", p39_bench.get("p39_en_mt_4")),
        ("p39_hi_arith_2", p39_bench.get("p39_hi_arith_2")),
        ("p39_te_arith_8", p39_bench.get("p39_te_arith_8")),
        ("p39_ta_arith_1", p39_bench.get("p39_ta_arith_1")),
        ("p35_ta_arith_1", p35_bench.get("p35_ta_arith_1")),
    ]

    sub_tok_ids = {
        "Sub": tok.encode(" Subtracting", add_bos=False, add_eos=False)[0],
        "Subtract": tok.encode(" Subtract", add_bos=False, add_eos=False)[0],
        "Add": tok.encode(" Adding", add_bos=False, add_eos=False)[0],
    }

    # Check exact synthetic arith substring frequency in sft_v2_2 train.jsonl across all 4 langs
    train_recs = [json.loads(l) for l in (RUNS / "sft_v2_2" / "processed" / "train.jsonl").open("r", encoding="utf-8") if l.strip()]
    markers = ["Subtracting", "Adding", "subtract", "घटाने", "जोड़ने", "తీసివేస్తే", "కూడితే", "கழித்தால்", "கூட்டினால்"]
    train_marker_counts = {l: Counter() for l in ("en", "hi", "te", "ta")}
    for r in train_recs:
        lang = r["language"]
        asst_txt = "\n".join(t["content"] for t in r["turns"] if t["role"] == "assistant")
        for m in markers:
            if m in asst_txt:
                train_marker_counts[lang][m] += 1

    step0_results: dict[str, Any] = {}
    p35_ta_trace: dict[str, Any] = {}

    for m_name, (ckpt_path, stage) in CHECKPOINTS.items():
        model = load_model_gpu(ckpt_path, cfg, device)
        step0_results[m_name] = []
        for item_id, item in target_probes:
            if not item:
                continue
            turns = item.get("turns") or [{"role": "user", "content": item.get("prompt") or item.get("user")}]
            # Convert into inference turns ending at user
            if turns[-1]["role"] == "assistant":
                turns = turns[:-1]
            ids = encode_inference_turns(tok, turns, chat_format=COMPACT_ROLE_FORMAT, context_length=cfg.context_length)
            x = torch.tensor([ids[-cfg.context_length:]], dtype=torch.long, device=device)
            logits = model(x).logits[0, -1].float()
            probs = F.softmax(logits, dim=-1)
            top_v, top_i = torch.topk(probs, 8)
            tracked = {
                label: {
                    "id": tid,
                    "tok": tok.decode([tid], skip_special_tokens=False),
                    "p": round(float(probs[tid].item()), 6),
                    "rank": int((probs > probs[tid]).sum().item()),
                }
                for label, tid in sub_tok_ids.items()
            }
            step0_results[m_name].append({
                "id": item_id,
                "category": item.get("category"),
                "prompt_tok_len": len(ids),
                "entropy_nats": round(entropy_from_probs(probs), 3),
                "tracked_arith_tokens": tracked,
                "top8": [{"id": int(i), "tok": tok.decode([int(i)], skip_special_tokens=False), "p": round(float(v), 5)} for v, i in zip(top_v, top_i)],
            })

        # Trace p35_ta_arith_1 specifically on sft_v2_2_best using exact Phase 39 seed & C5
        if m_name == "sft_v2_2_best" and "p35_ta_arith_1" in p35_bench:
            p35_c5_outputs = json.loads(
                (RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_p35_c5_outputs.json").read_text(encoding="utf-8")
            )
            match_out = next(x for x in p35_c5_outputs["models"]["sft_v2_2_best"] if x["id"] == "p35_ta_arith_1")
            seed = match_out["seed"]
            turns = p35_bench["p35_ta_arith_1"]["turns"]
            seq = encode_inference_turns(tok, turns, chat_format=COMPACT_ROLE_FORMAT, context_length=cfg.context_length)
            prompt_len = len(seq)
            gen_rng = torch.Generator(device=device).manual_seed(seed)
            eos_id = tok.eos_token_id
            partial_ids, raw_byte_map = _collect_utf8_byte_token_ids(tok)
            step_records = []
            for st in range(30):
                x = torch.tensor([seq[-cfg.context_length:]], dtype=torch.long, device=device)
                raw_logits = model(x).logits[0, -1:].float()  # (1, V)
                raw_probs = F.softmax(raw_logits[0], dim=-1)
                gen_hist = seq[prompt_len:]
                is_partial_utf8 = _ends_with_incomplete_utf8(seq, raw_byte_map)
                step_rep_pen = 1.0 if is_partial_utf8 else 1.15
                step_ngram = 0 if is_partial_utf8 else 3
                work = raw_logits
                if step_rep_pen > 1.0:
                    work = apply_repetition_penalty(work, token_ids=gen_hist, repetition_penalty=step_rep_pen, exempt_token_ids=partial_ids)
                if step_ngram > 0:
                    work = apply_no_repeat_ngram_blocking(
                        work,
                        token_history=gen_hist,
                        no_repeat_ngram_size=step_ngram,
                        exempt_token_ids=partial_ids,
                        high_conf_soft_threshold=0.95,
                        min_remaining_prob=0.005,
                        soft_penalty=6.0,
                    )
                scaled = work / 0.8
                scaled = apply_top_k(scaled, 40)
                scaled = apply_top_p(scaled, 0.9)
                fprobs = F.softmax(scaled[0], dim=-1)
                picked = int(torch.multinomial(fprobs, 1, generator=gen_rng).item())
                raw_top3_v, raw_top3_i = torch.topk(raw_probs, 3)
                step_records.append({
                    "step": st,
                    "partial_utf8": is_partial_utf8,
                    "picked_id": picked,
                    "picked_repr": repr(tok.decode([picked], skip_special_tokens=False)),
                    "picked_raw_p": round(float(raw_probs[picked].item()), 5),
                    "picked_filt_p": round(float(fprobs[picked].item()), 5),
                    "raw_top3": [{"tok": repr(tok.decode([int(i)], skip_special_tokens=False)), "p": round(float(v), 4)} for v, i in zip(raw_top3_v, raw_top3_i)],
                })
                seq.append(picked)
                if picked == eos_id:
                    break
            p35_ta_trace = {
                "seed": seed,
                "reported_generated_text": match_out["generated_text"],
                "reproduced_text": tok.decode(seq[prompt_len:], skip_special_tokens=True),
                "first_30_steps": step_records,
            }
        del model
        torch.cuda.empty_cache()

    return {
        "train_marker_counts_in_assistant": {l: dict(c) for l, c in train_marker_counts.items()},
        "step0_probes": step0_results,
        "p35_ta_arith_1_trace": p35_ta_trace,
    }


@torch.no_grad()
def probe_greedy_loops_and_kv_latency(tok: ORBITTokenizer, cfg: ORBITConfig, device: torch.device) -> dict[str, Any]:
    p39_bench = {
        x["id"]: x
        for x in json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "benchmarks" / "phase39_new_benchmark_160.json").read_text(encoding="utf-8"))["items"]
    }
    p39_greedy = json.loads(
        (RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / "phase39_greedy_diagnostic_outputs.json").read_text(encoding="utf-8")
    )
    # Pick 1 prompt per language where sft_v2_2_best STILL looped under greedy (didn't stop on EOS or low distinct-3)
    greedy_items = p39_greedy["models"]["sft_v2_2_best"]
    probe_ids = []
    for lang in ("en", "hi", "te", "ta"):
        cand = next((it for it in greedy_items if it["language"] == lang and not it.get("stopped_on_eos")), None)
        if cand:
            probe_ids.append(cand["id"])

    traces = {}
    latency_bench = {}
    for m_name, (ckpt_path, stage) in CHECKPOINTS.items():
        model = load_model_gpu(ckpt_path, cfg, device)
        traces[m_name] = []
        for pid in probe_ids:
            turns = p39_bench[pid]["turns"]
            if turns[-1]["role"] == "assistant":
                turns = turns[:-1]
            seq = encode_inference_turns(tok, turns, chat_format=COMPACT_ROLE_FORMAT, context_length=cfg.context_length)
            prompt_len = len(seq)
            max_ps, ents, p_eoss, tids = [], [], [], []
            for st in range(48):
                x = torch.tensor([seq[-cfg.context_length:]], dtype=torch.long, device=device)
                logits = model(x).logits[0, -1].float()
                probs = F.softmax(logits, dim=-1)
                nid = int(torch.argmax(logits).item())
                max_ps.append(round(float(probs[nid].item()), 4))
                ents.append(round(entropy_from_probs(probs), 3))
                p_eoss.append(round(float(probs[tok.eos_token_id].item()), 5))
                tids.append(nid)
                seq.append(nid)
                if nid == tok.eos_token_id:
                    break
            # Detect first repeated 3-gram in greedy trace
            seen_3 = {}
            first_3gram_step = None
            for i in range(len(tids) - 2):
                tg = tuple(tids[i:i + 3])
                if tg in seen_3:
                    first_3gram_step = i + 2
                    break
                seen_3[tg] = i
            traces[m_name].append({
                "id": pid,
                "steps_run": len(tids),
                "stopped_eos": tids[-1] == tok.eos_token_id if tids else False,
                "first_3gram_repeat_step": first_3gram_step,
                "mean_entropy_first16": round(statistics.mean(ents[:16]), 3),
                "mean_entropy_after16": round(statistics.mean(ents[16:]), 3) if len(ents) > 16 else None,
                "mean_max_p_after16": round(statistics.mean(max_ps[16:]), 4) if len(max_ps) > 16 else None,
                "text": tok.decode(tids, skip_special_tokens=True),
            })

        if m_name == "sft_v2_2_best":
            inf = ORBITInference(model, tok, training_stage=stage, checkpoint_name=m_name)
            # Warmup
            _ = inf.generate("Hello", max_tokens=16, strategy="greedy", stop_on_eos=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            for length in (16, 32, 64, 96, 128):
                times = []
                for rep in range(3):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    res = inf.generate_with_metrics(
                        "Explain briefly how rivers form across mountains and plains.",
                        max_tokens=length,
                        strategy="top_p",
                        temperature=0.8,
                        top_k=40,
                        top_p=0.9,
                        repetition_penalty=1.15,
                        no_repeat_ngram_size=3,
                        protect_utf8_bytes=True,
                        ngram_soft_guard_threshold=0.95,
                        stop_on_eos=False,
                        seed=100 + rep,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                med = statistics.median(times)
                latency_bench[f"len_{length}"] = {
                    "tokens_generated": res.tokens_generated,
                    "median_seconds": round(med, 4),
                    "effective_tok_per_s": round(length / med, 2),
                    "ms_per_token": round(1000.0 * med / length, 2),
                }
        del model
        torch.cuda.empty_cache()

    return {"greedy_loop_traces": traces, "no_kv_cache_latency_bench": latency_bench}


def main() -> None:
    OUT_INF.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ORBITConfig.from_json(REPO_ROOT / "configs" / "model_config.json")
    tok = ORBITTokenizer.load(REPO_ROOT / "checkpoints" / "tokenizer_production_v1")

    p26_probe = probe_p26_step0_and_cutoff_traces(tok, cfg, device)
    bleed_probe = probe_synthetic_prior_and_p35_ta(tok, cfg, device)
    greedy_latency = probe_greedy_loops_and_kv_latency(tok, cfg, device)

    payload = {
        "device": str(device),
        "p26_eos_calibration": p26_probe,
        "synthetic_prior_and_ta_trace": bleed_probe,
        "greedy_and_latency": greedy_latency,
    }
    out_file = OUT_INF / "phase40_inference_diagnostics.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "device": str(device),
        "p26_step0_eos_overall": {m: d["overall"] for m, d in p26_probe["step0_by_model"].items()},
        "train_marker_counts_in_assistant": bleed_probe["train_marker_counts_in_assistant"],
        "kv_latency": greedy_latency["no_kv_cache_latency_bench"],
        "greedy_trace_summary": {
            m: [{"id": x["id"], "first_3gram": x["first_3gram_repeat_step"], "stopped_eos": x["stopped_eos"], "ent_after16": x["mean_entropy_after16"]} for x in lst]
            for m, lst in greedy_latency["greedy_loop_traces"].items()
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
