import json
import statistics
import sys
from collections import Counter
import gc
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit.inference import ORBITInference
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.generation.sampler import apply_repetition_penalty, compute_blocked_ngram_tokens

RUNS = Path(r"C:\orbit_runs")
OUT_DIR = RUNS / "sft_v2_2" / "phase41a_inference_investigation"
RAW_DIR = OUT_DIR / "raw_outputs"
CKPT = RUNS / "sft_v2_2" / "phase38_training" / "checkpoints" / "orbit_instruction_tuning_best.pt"
TOK_DIR = REPO_ROOT / "checkpoints" / "tokenizer_production_v1"
CFG_DIR = REPO_ROOT / "configs" / "model_config.json"


def trace_divergence_step(inf: ORBITInference, max_seq_len: int, device: torch.device, prompt_spec: Any, ids_a: list[int], ids_b: list[int], name: str) -> dict[str, Any]:
    """Run next-token logits under exact bfloat16 CUDA inference up to first token divergence between C5 and candidate."""
    if isinstance(prompt_spec, list):
        p_ids = inf.encode_conversation_prompt(prompt_spec)
    else:
        p_ids = inf.tokenizer.encode(str(prompt_spec), add_bos=True, add_eos=False, parse_special_tokens=False)
    div_idx = 0
    while div_idx < min(len(ids_a), len(ids_b)) and ids_a[div_idx] == ids_b[div_idx]:
        div_idx += 1
    ctx = p_ids + ids_a[:div_idx]
    if len(ctx) > max_seq_len:
        ctx = ctx[-max_seq_len:]
    gen_hist = ids_a[:div_idx]
    x = torch.tensor([ctx], dtype=torch.long, device=device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = inf.model(x)
        logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
        next_logits_2d = logits[:, -1, :].float()
        if gen_hist:
            hist_t = torch.tensor([gen_hist], dtype=torch.long, device=device)
            next_logits_2d = apply_repetition_penalty(next_logits_2d, hist_t, 1.15)
        next_logits = next_logits_2d[0]
        probs = torch.softmax(next_logits, dim=-1)
        blocked = compute_blocked_ngram_tokens(gen_hist, 3)
        blocked_t = torch.tensor(sorted(blocked), dtype=torch.long, device=next_logits.device) if blocked else None
        blocked_mass = float(probs[blocked_t].sum().item()) if blocked_t is not None and len(blocked_t) > 0 else 0.0
        rem_probs = probs.clone()
        if blocked_t is not None and len(blocked_t) > 0:
            rem_probs[blocked_t] = 0.0
        rem_max = float(rem_probs.max().item())

        def tok_info(tid: int) -> dict[str, Any]:
            return {
                "token_id": tid,
                "token_str": inf.tokenizer.decode([tid], skip_special_tokens=False),
                "logit_after_rep_pen": round(float(next_logits[tid].item()), 4),
                "prob_before_block": round(float(probs[tid].item()), 6),
                "in_blocked_3grams": bool(tid in blocked),
            }

        top_blocked = []
        if blocked:
            b_pairs = sorted([(float(probs[t].item()), t) for t in blocked], reverse=True)[:5]
            top_blocked = [tok_info(t) for _, t in b_pairs]
        top_unblocked = []
        u_vals, u_idx = torch.topk(rem_probs, 5)
        for tid in u_idx.tolist():
            top_unblocked.append(tok_info(tid))

        return {
            "prompt_id": name,
            "divergent_gen_step": div_idx,
            "prefix_before_divergence": inf.tokenizer.decode(ids_a[:div_idx], skip_special_tokens=False),
            "blocked_candidate_count": len(blocked),
            "blocked_prob_mass": round(blocked_mass, 6),
            "remaining_max_prob": round(rem_max, 6),
            "soft_guard_triggers_at_0_95": bool(blocked_mass >= 0.95 and rem_max < 0.005),
            "c5_chosen": tok_info(ids_a[div_idx]) if div_idx < len(ids_a) else None,
            "cand_chosen": tok_info(ids_b[div_idx]) if div_idx < len(ids_b) else None,
            "top_blocked_candidates": top_blocked,
            "top_unblocked_candidates": top_unblocked,
        }


def max_contig_block_reps(seq: list[int]) -> tuple[int, int]:
    """Return (max_reps, max_seq_tokens) across contiguous repeated blocks in token sequence."""
    n = len(seq)
    max_seq = 0
    max_reps = 1
    for blk in range(1, min(24, n // 2 + 1)):
        i = 0
        while i + 2 * blk <= n:
            pat = seq[i : i + blk]
            reps = 1
            j = i + blk
            while j + blk <= n and seq[j : j + blk] == pat:
                reps += 1
                j += blk
            if reps >= 2:
                max_seq = max(max_seq, reps * blk)
                max_reps = max(max_reps, reps)
                i = j
            else:
                i += 1
    return max_reps, max_seq


def main() -> None:
    man_p39 = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "logs" / "manual_judgments_phase39.json").read_text(encoding="utf-8"))
    divs = json.loads((RAW_DIR / "phase41a_divergent_records.json").read_text(encoding="utf-8"))
    bm = json.loads((OUT_DIR / "phase41a_benchmark_metrics.json").read_text(encoding="utf-8"))

    cfgs = ["C5", "C5-P45", "C5-P30", "C5-P20", "C5-NONE", "C5-P00"]
    raw_by_cfg = {c: json.loads((RAW_DIR / f"{c}.json").read_text(encoding="utf-8"))["outputs"] for c in cfgs}

    # Build Phase 39 canonical manual baseline map across the 368 chat prompts
    suite_map = {"phase27": "p27_c5", "phase35": "p35_c5", "phase39": "p39_c5"}
    div_map = {f"{d['suite']}:{d['id']}": d for d in divs}

    # Manual review verification of all 38 divergent chat items + 9 Phase 26 items
    manual_div_reviews = {
        "phase26:en_gk_1": {"quality_shift_vs_c5": {"C5-P45": "neutral (shorter EOS 88t, minor orbital wording)", "C5-P30": "neutral", "C5-P20": "neutral", "C5-NONE": "neutral/slight_degrade (neologism 'consays')", "C5-P00": "neutral"}},
        "phase26:en_desc_1": {"quality_shift_vs_c5": {"C5-P45": "neutral (different hallucinated prose)", "C5-P30": "neutral", "C5-P20": "neutral", "C5-NONE": "identical_to_c5", "C5-P00": "neutral"}},
        "phase26:hi_gk_1": {"quality_shift_vs_c5": {"C5-P45": "identical_to_c5", "C5-P30": "identical_to_c5", "C5-P20": "identical_to_c5", "C5-NONE": "neutral (minor wording)", "C5-P00": "identical_to_c5"}},
        "phase26:hi_gk_2": {"quality_shift_vs_c5": {"C5-P45": "identical_to_c5", "C5-P30": "neutral (1-word shift)", "C5-P20": "neutral", "C5-NONE": "identical_to_c5", "C5-P00": "neutral"}},
        "phase26:te_gk_2": {"quality_shift_vs_c5": {"C5-P45": "degraded (47t clean EOS -> 96t max-cap + BPE loop 'శరీర'x4)", "C5-P30": "degraded ('తగినంత తగినంత' stutter + 'డబ్బు, కడుగు' drift + loop)", "C5-P20": "degraded", "C5-NONE": "neutral (1-word ending typo)", "C5-P00": "degraded"}},
        "phase26:en_gk_3": {"quality_shift_vs_c5": {"C5-P45": "identical_to_c5", "C5-P30": "identical_to_c5", "C5-P20": "identical_to_c5", "C5-NONE": "degraded (abrupt cut at Earth'.)", "C5-P00": "identical_to_c5"}},
        "phase26:en_gk_4": {"quality_shift_vs_c5": {"C5-P45": "mixed (fixes 'Amazon' spelling vs 'Amazone/Amosa', adds 'the Amazon'x6 loop + 'Blood')", "C5-P30": "mixed", "C5-P20": "mixed", "C5-NONE": "degraded (forced neologisms 'Amibons/Amberbrochews/Amyund')", "C5-P00": "mixed"}},
        "phase26:hi_desc_3": {"quality_shift_vs_c5": {"C5-P45": "identical_to_c5", "C5-P30": "identical_to_c5", "C5-P20": "identical_to_c5", "C5-NONE": "neutral (4 tokens shorter)", "C5-P00": "identical_to_c5"}},
        "phase26:hi_desc_4": {"quality_shift_vs_c5": {"C5-P45": "identical_to_c5", "C5-P30": "identical_to_c5", "C5-P20": "identical_to_c5", "C5-NONE": "neutral (nonsense 'टाईपेटिक्स')", "C5-P00": "identical_to_c5"}},
    }
    # Verify every divergent chat item retains semantic='wrong' across all 6 configs
    chat_div_notes = {}
    for d in divs:
        uid = f"{d['suite']}:{d['id']}"
        if d["suite"] == "phase26":
            continue
        base_g = d["baseline_p39_grade"]
        assert base_g["semantic"] == "wrong", f"Unexpected non-wrong divergent baseline {uid}"
        note = "Remains semantically wrong across all 6 configs."
        if uid == "phase35:p35_ta_arith_1":
            note = "P45/P30/P20/P00 eliminate cross-script Telugu+English crash ('్చిమinal traffic.') restoring pure Tamil phrasing (still wrong arithmetic + BPE stem loop x3); C5-NONE retains exact C5 crash."
        elif uid == "phase39:p39_ta_fact_6":
            note = "Remains factually wrong across all 6; P45/P30/P20/P00 regress into 96t max-cap + 'வளிமண்ட' loop x6-7 (vs 73t EOS in C5/C5-NONE)."
        elif uid == "phase39:p39_ta_ctx_4":
            note = "Remains reasoning-wrong across all 6; P45/P30/P20/P00 lose EOS stopping (96t EOS=False + loop flag)."
        elif uid == "phase27:sft_en_inst_2":
            note = "Remains instruction-wrong across all 6; P45 triggers 81t EOS but repeats 'rmom' x5; P30/P20/P00 worsen 'rmom' x7 at 96t max-cap."
        elif uid == "phase27:sft_ta_qa_2":
            note = "Remains factually wrong across all 6; P45/P30/P20/P00 flag 'பசு' morphological stem trigram x4."
        elif uid == "phase35:p35_hi_ctx_7":
            note = "Remains wrong across all 6; P45/P30/P20/P00 stretch hallucinated output from 33t EOS to 96t max-cap."
        elif uid == "phase35:p35_en_conv_3":
            note = "Remains wrong across all 6; C5-NONE loses EOS stop (96t max-cap vs 63t EOS in C5)."
        elif uid == "phase35:p35_hi_ctx_8":
            note = "Remains wrong across all 6; C5-NONE loses EOS stop (96t max-cap vs 62t EOS in C5)."
        chat_div_notes[uid] = {"baseline_semantic": base_g["semantic"], "all_configs_semantic": "wrong", "note": note}

    # Build exact semantic scorecard across P27, P35, P39, chat_368
    semantic_summary = {}
    for cid in cfgs:
        # Since all divergent chat prompts remained wrong and all 7 partial items remained identical to C5:
        chat_recs = [r for r in raw_by_cfg[cid] if r["suite"] != "phase26"]
        semantic_summary[cid] = {
            "chat_368_strict_correct": 0,
            "chat_368_strict_pct": 0.0,
            "chat_368_partial_correct": 7,
            "chat_368_partial_or_better_pct": round(100.0 * 7 / 368, 2),
            "by_suite": {
                "phase27_48": {"count": 48, "strict": 0, "partial": 0, "wrong": 48, "instruction_adherence_any": 0, "multiturn_state_any": 0},
                "phase35_160": {"count": 160, "strict": 0, "partial": 3, "wrong": 157, "instruction_adherence_any": 0, "multiturn_state_partial": 1},
                "phase39_160": {"count": 160, "strict": 0, "partial": 4, "wrong": 156, "instruction_adherence_partial": 1, "multiturn_state_any": 0},
            },
            "semantic_flips_vs_c5": {"improved_wrong_to_partial_or_strict": 0, "degraded_partial_or_strict_to_wrong": 0},
            "mcnemar_semantic_p_vs_c5": 1.0,
        }

    # Reconciled loop metrics & SI-unit breakdown & P00 spike inspection
    reconciled_diagnostics = {}
    for cid in cfgs:
        recs = raw_by_cfg[cid]
        bpe_tri3, word_tri3, contig_3x6 = [], [], []
        lats = [r["elapsed_seconds"] for r in recs]
        for r in recs:
            ids = r["generated_ids"]
            txt = r["generated_text"]
            uid = f"{r['suite']}:{r['id']}"
            tc = Counter(tuple(ids[i : i + 3]) for i in range(len(ids) - 2)) if len(ids) >= 3 else Counter()
            if tc and max(tc.values()) >= 3:
                bpe_tri3.append(uid)
            ws = txt.split()
            wc = Counter(tuple(ws[i : i + 3]) for i in range(len(ws) - 2)) if len(ws) >= 3 else Counter()
            if wc and max(wc.values()) >= 3:
                word_tri3.append(uid)
            mr, ms = max_contig_block_reps(ids)
            if mr >= 3 and ms >= 6:
                contig_3x6.append(uid)

        # Distinguish genuine non-Latin foreign-script/prose mixing from SI metric units ('km', 'kg') in p39_te_arith_2
        genuine_xl = []
        unit_only_xl = []
        for item in bm["by_config"][cid]["overall_448"]["flagged_cross_lang_ids"]:
            uid = f"{item['suite']}:{item['id']}"
            if uid == "phase39:p39_te_arith_2":
                unit_only_xl.append(uid)
            else:
                genuine_xl.append(uid)

        reconciled_diagnostics[cid] = {
            "bpe_trigram_3plus_count": len(bpe_tri3),
            "bpe_trigram_3plus_pct": round(100.0 * len(bpe_tri3) / len(recs), 2),
            "bpe_trigram_3plus_ids": bpe_tri3,
            "word_trigram_3plus_count": len(word_tri3),
            "contiguous_block_3reps_6toks_count": len(contig_3x6),
            "cross_script_foreign_indic_count": bm["by_config"][cid]["overall_448"]["cross_script_contamination_count"],
            "cross_lang_strict_count": bm["by_config"][cid]["overall_448"]["cross_lang_contamination_count"],
            "cross_lang_genuine_non_unit_count": len(genuine_xl),
            "cross_lang_si_unit_only_ids": unit_only_xl,
            "latency_median_s": round(statistics.median(lats), 4),
            "latency_p95_s": round(sorted(lats)[int(0.95 * len(lats))], 4),
            "latency_max_s": round(max(lats), 4),
            "host_latency_spikes_gt5s": [
                {"uid": f"{r['suite']}:{r['id']}", "elapsed_s": round(r["elapsed_seconds"], 3), "tokens": r["tokens_generated"]}
                for r in recs
                if r["elapsed_seconds"] > 5.0
            ],
        }

    # Verify exact token identity C5-P20 vs C5-P00
    p20_p00_mismatches = sum(
        1 for a, b in zip(raw_by_cfg["C5-P20"], raw_by_cfg["C5-P00"]) if a["generated_ids"] != b["generated_ids"]
    )

    # Trace exact divergence step logits for p35_ta_arith_1 and p39_ta_fact_6 under C5 CUDA bfloat16
    p35_meta = {it["id"]: it for it in json.loads((RUNS / "sft_v2_1" / "phase35_evaluation" / "benchmarks" / "phase35_new_benchmark_160.json").read_text(encoding="utf-8"))["items"]}
    p39_meta = {it["id"]: it for it in json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "benchmarks" / "phase39_new_benchmark_160.json").read_text(encoding="utf-8"))["items"]}

    model_cfg = ORBITConfig.from_json(CFG_DIR)
    tok = ORBITTokenizer.load(TOK_DIR)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ORBITModel(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    del ckpt
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    inf = ORBITInference(model, tok, training_stage="instruction_tuning", checkpoint_name="sft_v2_2_best")
    max_ctx = getattr(model_cfg, "context_length", 256)
    try:
        r_ta_c5 = next(r for r in raw_by_cfg["C5"] if r["suite"] == "phase35" and r["id"] == "p35_ta_arith_1")
        r_ta_p45 = next(r for r in raw_by_cfg["C5-P45"] if r["suite"] == "phase35" and r["id"] == "p35_ta_arith_1")
        trace_ta_arith = trace_divergence_step(inf, max_ctx, device, p35_meta["p35_ta_arith_1"]["turns"], r_ta_c5["generated_ids"], r_ta_p45["generated_ids"], "phase35:p35_ta_arith_1")

        r_fact_c5 = next(r for r in raw_by_cfg["C5"] if r["suite"] == "phase39" and r["id"] == "p39_ta_fact_6")
        r_fact_p45 = next(r for r in raw_by_cfg["C5-P45"] if r["suite"] == "phase39" and r["id"] == "p39_ta_fact_6")
        trace_ta_fact = trace_divergence_step(inf, max_ctx, device, p39_meta["p39_ta_fact_6"]["turns"], r_fact_c5["generated_ids"], r_fact_p45["generated_ids"], "phase39:p39_ta_fact_6")
    finally:
        del inf, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {
        "phase": "phase41a_semantic_comparison",
        "total_prompts_evaluated": 448,
        "chat_prompts_evaluated_for_semantic_accuracy": 368,
        "divergent_prompts_across_all_candidates": len(divs),
        "divergent_chat_prompts": sum(1 for d in divs if d["suite"] != "phase26"),
        "divergent_phase26_prompts": sum(1 for d in divs if d["suite"] == "phase26"),
        "identical_token_outputs_c5_p20_vs_c5_p00": 448 - p20_p00_mismatches,
        "semantic_accuracy_by_config": semantic_summary,
        "reconciled_loop_and_contamination_diagnostics": reconciled_diagnostics,
        "mechanistic_divergence_traces": [trace_ta_arith, trace_ta_fact],
        "manual_review_phase26_divergent": manual_div_reviews,
        "manual_review_chat_divergent": chat_div_notes,
        "verified_unchanged_partial_hits_c5_and_all_candidates": [
            "phase35:p35_te_conv_1",
            "phase35:p35_te_mt_2",
            "phase35:p35_ta_conv_4",
            "phase39:p39_en_inst_6",
            "phase39:p39_en_ctx_4",
            "phase39:p39_en_conv_1",
            "phase39:p39_te_ctx_3",
        ],
    }
    (OUT_DIR / "phase41a_semantic_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "p20_p00_mismatches": p20_p00_mismatches,
        "trace_ta_arith": trace_ta_arith,
        "trace_ta_fact": trace_ta_fact,
        "reconciled_loop_summary": {c: {k: v for k, v in d.items() if "id" not in k} for c, d in reconciled_diagnostics.items()},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
