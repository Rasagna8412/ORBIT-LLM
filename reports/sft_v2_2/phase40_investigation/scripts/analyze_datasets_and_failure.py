import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit.tokenizer import ORBITTokenizer

RUNS = Path(r"C:\orbit_runs")
OUT_DS = RUNS / "sft_v2_2" / "phase40_investigation" / "dataset_analysis"
OUT_FAIL = RUNS / "sft_v2_2" / "phase40_investigation" / "failure_analysis"


def percentile(vals: list[int | float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(float(s[lo] * (1.0 - frac) + s[hi] * frac), 2)


def detect_scripts(text: str) -> dict[str, int]:
    counts = {"latin": 0, "devanagari": 0, "telugu": 0, "tamil": 0, "other_indic": 0}
    for ch in text:
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["latin"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["telugu"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["tamil"] += 1
        elif unicodedata.category(ch).startswith("L"):
            # check other Indic blocks (Kannada, Malayalam, Bengali, etc.)
            if 0x0980 <= cp <= 0x0DFF:
                counts["other_indic"] += 1
    return counts


def audit_tokenizer_fertility_and_sft_v2_2(tok: ORBITTokenizer) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        p = RUNS / "sft_v2_2" / "processed" / f"{split_name}.jsonl"
        records = [json.loads(line) for line in p.open("r", encoding="utf-8") if line.strip()]
        by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_lang[r["language"]].append(r)

        split_stats: dict[str, Any] = {"total_records": len(records), "by_language": {}}
        for lang in ("en", "hi", "te", "ta"):
            recs = by_lang.get(lang, [])
            prov = Counter(r.get("provenance_category", "unknown") for r in recs)
            sources = Counter(r.get("source_id", "unknown") for r in recs)
            task_cats = Counter(r.get("task_category", "unknown") for r in recs)
            tmpl_fams = Counter(r.get("template_family") or "none" for r in recs)

            mt_recs = sum(1 for r in recs if r.get("num_exchanges", 1) >= 2)
            turn_hist = Counter(r.get("num_turns", len(r.get("turns", []))) for r in recs)

            resp_toks: list[int] = []
            sup_toks: list[int] = []
            prompt_toks: list[int] = []
            total_toks: list[int] = []
            per_turn_resp_toks: list[int] = []
            eos_weights: list[float] = []

            # Fertility metrics on assistant responses (train only detailed, or all splits)
            chars_sum = 0
            utf8_bytes_sum = 0
            words_sum = 0
            toks_sum = 0
            byte_fallback_sum = 0

            open2 = Counter()
            open3 = Counter()
            arith_open_hits = Counter()

            foreign_script_records = []
            latin_only_words_hi_te_ta = 0
            repl_chars = 0
            hi_da_prefix = 0

            synth_keywords = {
                "en_Subtracting": "Subtracting ",
                "en_Adding": "Adding ",
                "hi_ghatane": "घटाने",
                "hi_jodne": "जोड़ने",
                "te_teesiveste": "తీసివేస్తే",
                "te_koodite": "కూడితే",
                "ta_kazhithal": "கழித்தால்",
                "ta_koottinal": "கூட்டினால்",
            }

            for r in recs:
                rt = int(r["response_tokens"])
                st = int(r["supervised_tokens"])
                pt = int(r["prompt_tokens"])
                et = int(r["eos_targets"])
                resp_toks.append(rt)
                sup_toks.append(st)
                prompt_toks.append(pt)
                total_toks.append(1 + pt + rt + et)  # approximate shifted token count (+BOS)
                eos_weights.append(et / max(1, st))

                asst_turns = [t["content"] for t in r["turns"] if t["role"] == "assistant"]
                for idx_t, txt in enumerate(asst_turns):
                    ids = tok.encode(" " + txt, add_bos=False, add_eos=False, parse_special_tokens=False)
                    per_turn_resp_toks.append(len(ids))
                    chars_sum += len(txt)
                    utf8_bytes_sum += len(txt.encode("utf-8"))
                    words_sum += len(txt.split())
                    toks_sum += len(ids)
                    byte_fallback_sum += sum(1 for tid in ids if 4 <= tid <= 259)

                    words = txt.strip().split()
                    if len(words) >= 2:
                        open2[" ".join(words[:2])] += 1
                    if len(words) >= 3:
                        open3[" ".join(words[:3])] += 1

                    for kw_label, kw in synth_keywords.items():
                        if txt.strip().startswith(kw):
                            arith_open_hits[kw_label] += 1

                    if "\ufffd" in txt:
                        repl_chars += txt.count("\ufffd")
                    if lang == "hi" and re.match(r"^द\s+", txt.strip()):
                        hi_da_prefix += 1

                    sc = detect_scripts(txt)
                    # Check foreign Indic scripts inside target language
                    expected_key = {"hi": "devanagari", "te": "telugu", "ta": "tamil"}.get(lang)
                    if expected_key:
                        other_indic = sum(
                            sc[k] for k in ("devanagari", "telugu", "tamil", "other_indic") if k != expected_key
                        )
                        if other_indic > 0 and idx_t == 0:
                            foreign_script_records.append(
                                {"id": r["id"], "source_id": r["source_id"], "other_indic_chars": other_indic, "preview": txt[:80]}
                            )
                        if sc["latin"] > sc[expected_key] and sc["latin"] > 10:
                            latin_only_words_hi_te_ta += 1

            exact_dups_asst = len(recs) - len({tuple(t["content"] for t in r["turns"] if t["role"] == "assistant") for r in recs})

            split_stats["by_language"][lang] = {
                "count": len(recs),
                "provenance": dict(prov),
                "sources": dict(sources.most_common()),
                "task_categories": dict(task_cats.most_common()),
                "synthetic_template_families": dict(tmpl_fams.most_common()),
                "multiturn_records": mt_recs,
                "multiturn_pct": round(100.0 * mt_recs / max(1, len(recs)), 2),
                "turn_count_hist": dict(turn_hist),
                "supervised_tokens_total": sum(sup_toks),
                "eos_targets_total": sum(r["eos_targets"] for r in recs),
                "eos_loss_share_pct": round(100.0 * sum(r["eos_targets"] for r in recs) / max(1, sum(sup_toks)), 2),
                "eos_gt_10pct_records": sum(1 for ew in eos_weights if ew > 0.10),
                "response_tokens": {
                    "mean": round(statistics.mean(resp_toks), 2),
                    "p10": percentile(resp_toks, 0.10),
                    "p50": percentile(resp_toks, 0.50),
                    "p95": percentile(resp_toks, 0.95),
                    "max": max(resp_toks),
                    "le_12_count": sum(1 for x in resp_toks if x <= 12),
                    "le_15_count": sum(1 for x in resp_toks if x <= 15),
                },
                "per_turn_response_tokens": {
                    "total_turns": len(per_turn_resp_toks),
                    "mean": round(statistics.mean(per_turn_resp_toks), 2),
                    "p10": percentile(per_turn_resp_toks, 0.10),
                    "p50": percentile(per_turn_resp_toks, 0.50),
                    "le_8_turns": sum(1 for x in per_turn_resp_toks if x <= 8),
                    "le_12_turns": sum(1 for x in per_turn_resp_toks if x <= 12),
                },
                "sequence_total_tokens_approx": {
                    "mean": round(statistics.mean(total_toks), 2),
                    "p95": percentile(total_toks, 0.95),
                    "max": max(total_toks),
                    "ge_220_pct": round(100.0 * sum(1 for x in total_toks if x >= 220) / max(1, len(total_toks)), 2),
                },
                "tokenizer_fertility_on_responses": {
                    "chars_per_token": round(chars_sum / max(1, toks_sum), 3),
                    "utf8_bytes_per_token": round(utf8_bytes_sum / max(1, toks_sum), 3),
                    "tokens_per_word": round(toks_sum / max(1, words_sum), 3),
                    "byte_fallback_pct": round(100.0 * byte_fallback_sum / max(1, toks_sum), 2),
                },
                "top10_2word_openings": open2.most_common(10),
                "top10_3word_openings": open3.most_common(10),
                "synthetic_arith_opening_hits": dict(arith_open_hits),
                "exact_dup_assistant_tuple_count": exact_dups_asst,
                "foreign_indic_script_first_turn_count": len(foreign_script_records),
                "foreign_indic_script_examples": foreign_script_records[:5],
                "latin_heavy_turns_in_indic": latin_only_words_hi_te_ta,
                "hi_da_prefix_count": hi_da_prefix,
                "replacement_char_count": repl_chars,
            }
        out[split_name] = split_stats
    return out


def audit_historical_sft_comparison(tok: ORBITTokenizer) -> dict[str, Any]:
    datasets = {
        "sft_v1_processed_v2_train": RUNS / "sft_v1" / "processed_v2" / "train.jsonl",
        "sft_v2_1_processed_train": RUNS / "sft_v2_1" / "processed" / "train.jsonl",
        "sft_v2_2_processed_train": RUNS / "sft_v2_2" / "processed" / "train.jsonl",
    }
    comp = {}
    for name, path in datasets.items():
        recs = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
        by_lang = defaultdict(list)
        for r in recs:
            by_lang[r["language"]].append(r)
        lang_summary = {}
        for lang in ("en", "hi", "te", "ta"):
            lrecs = by_lang[lang]
            sup_toks = [int(r.get("supervised_tokens", 0)) for r in lrecs]
            eos_toks = [int(r.get("eos_targets", r.get("eos_tokens", 1))) for r in lrecs]
            mt = sum(1 for r in lrecs if sum(1 for t in r["turns"] if t["role"] == "assistant") >= 2)
            translated = sum(1 for r in lrecs if r.get("is_translated", False))
            synthetic = sum(1 for r in lrecs if r.get("is_synthetic", False))
            # Check content <= 7 tokens via raw assistant text tokenization on first assistant turn if response_tokens absent
            short_lt7 = 0
            for r in lrecs:
                assts = [t["content"] for t in r["turns"] if t["role"] == "assistant"]
                content_len = sum(
                    len(tok.encode(" " + a, add_bos=False, add_eos=False, parse_special_tokens=False))
                    for a in assts
                )
                if content_len < 7:
                    short_lt7 += 1
            lang_summary[lang] = {
                "count": len(lrecs),
                "multiturn_conv_count": mt,
                "multiturn_pct": round(100.0 * mt / len(lrecs), 2),
                "translated_count": translated,
                "translated_pct": round(100.0 * translated / len(lrecs), 2),
                "synthetic_count": synthetic,
                "synthetic_pct": round(100.0 * synthetic / len(lrecs), 2),
                "sup_tokens_mean": round(statistics.mean(sup_toks), 2),
                "sup_tokens_p50": percentile(sup_toks, 0.50),
                "eos_loss_share_pct": round(100.0 * sum(eos_toks) / max(1, sum(sup_toks)), 2),
                "short_asst_lt7_tok": short_lt7,
                "short_asst_lt7_pct": round(100.0 * short_lt7 / len(lrecs), 2),
            }
        comp[name] = {
            "total_records": len(recs),
            "by_language": lang_summary,
        }
    return comp


def audit_filter_attrition() -> dict[str, Any]:
    fa = json.loads((RUNS / "sft_v2_2" / "filtered" / "filter_audit.json").read_text(encoding="utf-8"))
    rej_by_reason: dict[str, int] = Counter()
    rej_by_source: dict[str, int] = Counter()
    for k, v in fa.get("rejected_counts", {}).items():
        if ":" in k:
            src, reason = k.split(":", 1)
        else:
            src, reason = "unknown", k
        rej_by_reason[reason] += int(v)
        rej_by_source[src] += int(v)
    return {
        "accepted_by_source_before_dedup_total": sum(fa.get("accepted_by_source_before_dedup", {}).values()),
        "accepted_by_source_before_dedup": fa.get("accepted_by_source_before_dedup", {}),
        "total_rejected": sum(rej_by_reason.values()),
        "rejected_by_reason": dict(rej_by_reason.most_common()),
        "rejected_by_source": dict(rej_by_source.most_common()),
    }


def consolidate_cross_phase_failures() -> dict[str, Any]:
    p39_tax = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "reports" / "phase39_failure_taxonomy.json").read_text(encoding="utf-8"))
    p39_acc = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "reports" / "phase39_task_accuracy.json").read_text(encoding="utf-8"))
    p39_hist = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "reports" / "phase39_historical_benchmark_comparison.json").read_text(encoding="utf-8"))
    p39_mt_greedy = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "reports" / "phase39_multiturn_and_greedy_analysis.json").read_text(encoding="utf-8"))
    p26 = json.loads((RUNS / "pretraining_v2" / "reports" / "phase26" / "phase26_metrics.json").read_text(encoding="utf-8"))
    p27 = json.loads((RUNS / "pretraining_v2" / "reports" / "phase27" / "phase27_v0_2_baseline_eval.json").read_text(encoding="utf-8"))
    p35_acc = json.loads((RUNS / "sft_v2_1" / "phase35_evaluation" / "reports" / "phase35_task_accuracy.json").read_text(encoding="utf-8"))

    # Scan synthetic arithmetic bleed across ALL 368 C5 chat runs (p27:48 + p35:160 + p39:160)
    bleed_markers = ["Subtracting ", "Adding ", "తీసివేస్తే", "కూడితే", "கழித்தால்", "கூட்டினால்", "घटाने पर", "जोड़ने पर"]
    bleed_scan = {}
    for model_key in ("pretrained_v0_2_best", "sft_v1_best", "sft_v2_1_best", "sft_v2_2_best"):
        bleed_scan[model_key] = {"total_hits": 0, "non_arith_hits": 0, "by_suite": {}}
        for suite, fn in [
            ("p27_c5", "phase39_p27_c5_outputs.json"),
            ("p35_c5", "phase39_p35_c5_outputs.json"),
            ("p39_c5", "phase39_new160_c5_outputs.json"),
        ]:
            data = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "generation_outputs" / fn).read_text(encoding="utf-8"))
            items = data["models"][model_key]
            hits = []
            for it in items:
                txt = it.get("generated_text", "").strip()
                matched = [m for m in bleed_markers if txt.startswith(m) or m in txt[:60]]
                if matched:
                    is_arith = "arith" in it.get("category", "").lower() or "arith" in it.get("id", "").lower()
                    hits.append({"id": it["id"], "category": it.get("category"), "is_arith": is_arith, "matched": matched, "preview": txt[:90]})
                    bleed_scan[model_key]["total_hits"] += 1
                    if not is_arith:
                        bleed_scan[model_key]["non_arith_hits"] += 1
            bleed_scan[model_key]["by_suite"][suite] = {"count": len(hits), "examples": hits[:6]}

    # Historical Phase 26 summary (pre-P2/P3 decoding baselines on pretrained v0.1/v0.2)
    p26_hist_summary = {
        m: {
            cfg: {
                "loop_pct": stats.get("repetitive_loop_pct"),
                "eos_pct": stats.get("eos_termination_pct"),
                "distinct_1": stats.get("mean_distinct_1"),
                "rep_chars_total": stats.get("replacement_chars_interior_sum", 0) + stats.get("replacement_chars_trailing_sum", 0),
                "lang_consistent_pct": stats.get("language_consistent_pct"),
            }
            for cfg, stats in cfgs.items()
        }
        for m, cfgs in p26.get("by_model_and_config", {}).items()
    }

    return {
        "phase39_failure_taxonomy": p39_tax,
        "phase39_task_accuracy": p39_acc,
        "phase39_greedy_summary": p39_mt_greedy.get("greedy_p39_summary", p39_mt_greedy.get("summary")),
        "phase39_p26_c5": p39_hist.get("phase39_benchmarks", {}).get("p26_c5"),
        "phase26_historical": p26_hist_summary,
        "phase27_historical_baseline": p27.get("overall"),
        "phase35_historical_accuracy_keys": list(p35_acc.keys()),
        "synthetic_arith_bleed_368_prompts": bleed_scan,
    }


def main() -> None:
    OUT_DS.mkdir(parents=True, exist_ok=True)
    OUT_FAIL.mkdir(parents=True, exist_ok=True)

    tok = ORBITTokenizer.load(REPO_ROOT / "checkpoints" / "tokenizer_production_v1")
    ds_audit = audit_tokenizer_fertility_and_sft_v2_2(tok)
    hist_comp = audit_historical_sft_comparison(tok)
    filter_attr = audit_filter_attrition()
    failures = consolidate_cross_phase_failures()

    ds_payload = {
        "sft_v2_2_splits": ds_audit,
        "sft_version_evolution_train": hist_comp,
        "sft_v2_2_filter_attrition": filter_attr,
    }
    (OUT_DS / "phase40_dataset_diagnostics.json").write_text(json.dumps(ds_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_FAIL / "phase40_failure_consolidation.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")

    compact = {
        "sft_v2_2_train_fertility": {
            lang: ds_audit["train"]["by_language"][lang]["tokenizer_fertility_on_responses"]
            for lang in ("en", "hi", "te", "ta")
        },
        "sft_v2_2_train_synth_arith_hits": {
            lang: ds_audit["train"]["by_language"][lang]["synthetic_arith_opening_hits"]
            for lang in ("en", "hi", "te", "ta")
        },
        "filter_rejected_top5": dict(list(filter_attr["rejected_by_reason"].items())[:5]),
        "bleed_368_summary": {
            m: {"total": d["total_hits"], "non_arith": d["non_arith_hits"]}
            for m, d in failures["synthetic_arith_bleed_368_prompts"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
