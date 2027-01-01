import json
import math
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
OUT_DIR = RUNS / "sft_v2_2" / "phase41a_inference_investigation"
RAW_DIR = OUT_DIR / "raw_outputs"
CFG_PATH = OUT_DIR / "phase41a_experiment_configurations.json"


def ngrams(seq: list[int], n: int) -> list[tuple[int, ...]]:
    if len(seq) < n:
        return []
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def max_contiguous_repeat(ids: list[int]) -> tuple[int, int]:
    """Return (max_repeated_seq_tokens, max_contiguous_block_repeats)."""
    n = len(ids)
    max_seq = 0
    max_reps = 1
    for block_len in range(1, min(24, n // 2 + 1)):
        i = 0
        while i + 2 * block_len <= n:
            pat = ids[i : i + block_len]
            reps = 1
            j = i + block_len
            while j + block_len <= n and ids[j : j + block_len] == pat:
                reps += 1
                j += block_len
            if reps >= 2:
                max_seq = max(max_seq, reps * block_len)
                max_reps = max(max_reps, reps)
                i = j
            else:
                i += 1
    return max_seq, max_reps


def detect_scripts(text: str) -> dict[str, int]:
    counts = {"latin": 0, "devanagari": 0, "telugu": 0, "tamil": 0, "other_indic": 0, "other_alpha": 0}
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
            if 0x0980 <= cp <= 0x0DFF:
                counts["other_indic"] += 1
            else:
                counts["other_alpha"] += 1
    return counts


def evaluate_record_metrics(rec: dict[str, Any], tok: ORBITTokenizer) -> dict[str, Any]:
    ids = rec["generated_ids"]
    txt = rec["generated_text"]
    raw_txt = rec.get("raw_decoded_with_special", txt)
    lang = rec["language"]
    n_tok = len(ids)

    u1 = ngrams(ids, 1)
    u2 = ngrams(ids, 2)
    u3 = ngrams(ids, 3)
    d1 = len(set(u1)) / len(u1) if u1 else 1.0
    d2 = len(set(u2)) / len(u2) if u2 else 1.0
    d3 = len(set(u3)) / len(u3) if u3 else 1.0

    c3 = Counter(u3)
    trigram_3plus = any(v >= 3 for v in c3.values())
    max_rep_seq, max_blk_reps = max_contiguous_repeat(ids)
    # Consistent loop definition: any trigram repeated >=3 times OR contiguous block repeating >=3 times spanning >=6 tokens
    repetitive_loop = bool(trigram_3plus or (max_blk_reps >= 3 and max_rep_seq >= 6))

    stopped_eos = bool(rec["stopped_on_eos"])
    premature_eos_lt8 = bool(stopped_eos and n_tok < 8)
    short_lt12 = bool(stopped_eos and n_tok < 12)
    max_tokens_cap = bool((not stopped_eos) and n_tok == 96)
    empty_output = len(txt.strip()) == 0

    # UTF-8 validation: check literal replacement char plus raw decoded round-trip
    rep_chars_total = txt.count("\ufffd")
    stripped_trail = txt[:-1] if txt.endswith("\ufffd") else txt
    rep_chars_interior = stripped_trail.count("\ufffd")
    invalid_utf8 = rep_chars_total > 0
    try:
        txt.encode("utf-8").decode("utf-8", errors="strict")
    except UnicodeError:
        invalid_utf8 = True

    # Special token & role marker leakage (excluding trailing <|eos|> token stripped cleanly from generated_text)
    ids_without_final_eos = ids[:-1] if (ids and ids[-1] == tok.eos_token_id) else ids
    decoded_inner = tok.decode(ids_without_final_eos, skip_special_tokens=False)
    special_leak = any(sp in decoded_inner for sp in ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"))
    role_leak = ("\nU:" in txt) or ("\nA:" in txt) or txt.startswith("U:") or txt.startswith("A:")

    sc = detect_scripts(txt)
    total_alpha = sum(sc.values())
    target_key = {"en": "latin", "hi": "devanagari", "te": "telugu", "ta": "tamil"}[lang]
    target_chars = sc[target_key]
    target_script_pct = (100.0 * target_chars / total_alpha) if total_alpha > 0 else 100.0
    script_ge_95 = (total_alpha > 0 and (target_chars / total_alpha) >= 0.95)

    # Cross-script contamination: any foreign Indic script or non-Latin non-target alpha in EN, or other Indic in HI/TE/TA
    if lang == "en":
        foreign_indic = sc["devanagari"] + sc["telugu"] + sc["tamil"] + sc["other_indic"]
        cross_script = (foreign_indic > 0) or (sc["other_alpha"] > 0)
        cross_lang = cross_script
    else:
        foreign_indic = sum(sc[k] for k in ("devanagari", "telugu", "tamil", "other_indic") if k != target_key)
        cross_script = (foreign_indic > 0) or (sc["other_alpha"] > 0)
        # Cross-language mixing includes foreign Indic OR non-trivial Latin (>= 3 ASCII letters) in Indic response
        cross_lang = cross_script or (sc["latin"] >= 3)

    bleed_markers = ["Subtracting ", "Adding ", "తీసివేస్తే", "కూడితే", "கழித்தால்", "கூட்டினால்", "घटाने पर", "जोड़ने पर"]
    matched_bleed = [m for m in bleed_markers if txt.strip().startswith(m) or m in txt[:70]]
    is_arith = "arith" in rec["id"].lower() or "arith" in rec["category"].lower()

    return {
        "distinct_1": d1,
        "distinct_2": d2,
        "distinct_3": d3,
        "rep_trigram": 1.0 - d3,
        "trigram_3plus": trigram_3plus,
        "max_rep_seq_len": max_rep_seq,
        "repetitive_loop": repetitive_loop,
        "stopped_on_eos": stopped_eos,
        "premature_eos_lt8": premature_eos_lt8,
        "short_lt12": short_lt12,
        "max_tokens_cap": max_tokens_cap,
        "empty_output": empty_output,
        "rep_chars_total": rep_chars_total,
        "rep_chars_interior": rep_chars_interior,
        "invalid_utf8": invalid_utf8,
        "special_leak": special_leak,
        "role_leak": role_leak,
        "total_alpha": total_alpha,
        "target_script_pct": target_script_pct,
        "script_ge_95": script_ge_95,
        "cross_script": cross_script,
        "cross_lang": cross_lang,
        "lang_consistent": not cross_lang and (total_alpha > 0),
        "latin_chars": sc["latin"],
        "foreign_indic_chars": foreign_indic,
        "bleed_hit": len(matched_bleed) > 0,
        "non_arith_bleed_hit": (len(matched_bleed) > 0 and not is_arith),
        "matched_bleed": matched_bleed,
    }


def aggregate_metrics(items: list[dict[str, Any]], evals: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "eos_termination_pct": round(100.0 * sum(e["stopped_on_eos"] for e in evals) / n, 2),
        "eos_termination_count": sum(e["stopped_on_eos"] for e in evals),
        "premature_eos_lt8_pct": round(100.0 * sum(e["premature_eos_lt8"] for e in evals) / n, 2),
        "premature_eos_lt8_count": sum(e["premature_eos_lt8"] for e in evals),
        "short_lt12_pct": round(100.0 * sum(e["short_lt12"] for e in evals) / n, 2),
        "max_tokens_cap_pct": round(100.0 * sum(e["max_tokens_cap"] for e in evals) / n, 2),
        "mean_tokens": round(statistics.mean(r["tokens_generated"] for r in items), 2),
        "median_tokens": round(statistics.median(r["tokens_generated"] for r in items), 1),
        "repetition_loop_pct": round(100.0 * sum(e["repetitive_loop"] for e in evals) / n, 2),
        "repetition_loop_count": sum(e["repetitive_loop"] for e in evals),
        "trigram_3plus_count": sum(e["trigram_3plus"] for e in evals),
        "max_repeated_seq_len_overall": max(e["max_rep_seq_len"] for e in evals),
        "mean_distinct_1": round(statistics.mean(e["distinct_1"] for e in evals), 4),
        "mean_distinct_2": round(statistics.mean(e["distinct_2"] for e in evals), 4),
        "mean_distinct_3": round(statistics.mean(e["distinct_3"] for e in evals), 4),
        "mean_trigram_rep_rate": round(statistics.mean(e["rep_trigram"] for e in evals), 4),
        "invalid_utf8_count": sum(e["invalid_utf8"] for e in evals),
        "replacement_char_total": sum(e["rep_chars_total"] for e in evals),
        "empty_output_count": sum(e["empty_output"] for e in evals),
        "special_token_leak_count": sum(e["special_leak"] for e in evals),
        "role_marker_leak_count": sum(e["role_leak"] for e in evals),
        "cross_script_contamination_count": sum(e["cross_script"] for e in evals),
        "cross_script_contamination_pct": round(100.0 * sum(e["cross_script"] for e in evals) / n, 2),
        "cross_lang_contamination_count": sum(e["cross_lang"] for e in evals),
        "cross_lang_contamination_pct": round(100.0 * sum(e["cross_lang"] for e in evals) / n, 2),
        "script_ge_95_pct": round(100.0 * sum(e["script_ge_95"] for e in evals) / n, 2),
        "lang_consistent_pct": round(100.0 * sum(e["lang_consistent"] for e in evals) / n, 2),
        "alpha_zero_count": sum(1 for e in evals if e["total_alpha"] == 0),
        "mean_target_script_pct": round(statistics.mean(e["target_script_pct"] for e in evals), 2),
        "synthetic_arith_bleed_total": sum(e["bleed_hit"] for e in evals),
        "synthetic_arith_non_arith_bleed": sum(e["non_arith_bleed_hit"] for e in evals),
        "mean_latency_s": round(statistics.mean(r["elapsed_seconds"] for r in items), 4),
        "mean_tokens_per_second": round(statistics.mean(r["tokens_per_second"] for r in items), 2),
        "flagged_cross_lang_ids": [
            {
                "suite": r["suite"],
                "id": r["id"],
                "lang": r["language"],
                "cross_script": e["cross_script"],
                "latin": e["latin_chars"],
                "foreign_indic": e["foreign_indic_chars"],
                "text": r["generated_text"],
            }
            for r, e in zip(items, evals)
            if e["cross_lang"]
        ],
    }


def mcnemar_exact_p(n01: int, n10: int) -> float:
    k = n01 + n10
    if k == 0:
        return 1.0
    lo = min(n01, n10)
    tail = sum(math.comb(k, i) for i in range(0, lo + 1)) / (2 ** k)
    return min(1.0, round(2.0 * tail, 6))


def paired_continuous_stats(base_vals: list[float], cand_vals: list[float]) -> dict[str, Any]:
    diffs = [c - b for b, c in zip(base_vals, cand_vals)]
    n = len(diffs)
    mean_b = statistics.mean(base_vals)
    mean_c = statistics.mean(cand_vals)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0
    ci95 = 1.96 * se_d
    # Approximate two-sided p-value via normal approx when k>=30 (conservative note reported when non-normal)
    z = (mean_d / se_d) if se_d > 0 else 0.0
    p_norm = math.erfc(abs(z) / math.sqrt(2.0)) if se_d > 0 else 1.0
    rel_pct = (100.0 * mean_d / mean_b) if mean_b != 0 else 0.0
    return {
        "n": n,
        "baseline_mean": round(mean_b, 4),
        "candidate_mean": round(mean_c, 4),
        "abs_diff_mean": round(mean_d, 4),
        "rel_diff_pct": round(rel_pct, 2),
        "ci95_halfwidth": round(ci95, 4),
        "non_zero_pairs": sum(1 for d in diffs if abs(d) > 1e-12),
        "p_value_approx": round(p_norm, 6),
    }


def main() -> None:
    tok = ORBITTokenizer.load(REPO_ROOT / "checkpoints" / "tokenizer_production_v1")
    exp_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    man_p39 = json.loads((RUNS / "sft_v2_2" / "phase39_evaluation" / "logs" / "manual_judgments_phase39.json").read_text(encoding="utf-8"))

    # Load benchmark metadata (criteria & expected_answers) for divergent manual inspection
    meta_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for suite, path, key in [
        ("phase26", RUNS / "pretraining_v2" / "reports" / "phase26" / "evaluation_config.json", "prompts"),
        ("phase27", RUNS / "pretraining_v2" / "reports" / "phase27" / "sft_eval_benchmark.json", "items"),
        ("phase35", RUNS / "sft_v2_1" / "phase35_evaluation" / "benchmarks" / "phase35_new_benchmark_160.json", "items"),
        ("phase39", RUNS / "sft_v2_2" / "phase39_evaluation" / "benchmarks" / "phase39_new_benchmark_160.json", "items"),
    ]:
        data = json.loads(path.read_text(encoding="utf-8"))
        for it in data[key]:
            meta_lookup[(suite, it["id"])] = it

    config_ids = [c["config_id"] for c in exp_cfg["configurations"]]
    raw_by_cfg: dict[str, dict[str, Any]] = {}
    evals_by_cfg: dict[str, list[dict[str, Any]]] = {}

    for cid in config_ids:
        p = RAW_DIR / f"{cid}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing raw output for {cid}: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_by_cfg[cid] = data
        evals_by_cfg[cid] = [evaluate_record_metrics(r, tok) for r in data["outputs"]]

    # Benchmark & per-suite summary
    bench_metrics: dict[str, Any] = {"by_config": {}, "paired_vs_c5": {}}
    per_lang_metrics: dict[str, Any] = {"by_config": {}}

    for cid in config_ids:
        data = raw_by_cfg[cid]
        items = data["outputs"]
        evals = evals_by_cfg[cid]
        suites = sorted({r["suite"] for r in items})
        by_suite = {}
        for s in suites:
            s_idx = [i for i, r in enumerate(items) if r["suite"] == s]
            by_suite[s] = aggregate_metrics([items[i] for i in s_idx], [evals[i] for i in s_idx])
        chat_idx = [i for i, r in enumerate(items) if r["suite"] != "phase26"]
        bench_metrics["by_config"][cid] = {
            "role": data["config"]["role"],
            "ngram_soft_guard_threshold": data["config"]["ngram_soft_guard_threshold"],
            "ngram_soft_penalty": data["config"]["ngram_soft_penalty"],
            "elapsed_seconds_total": data["elapsed_seconds_total"],
            "peak_gpu_allocated_mb": data["peak_gpu_allocated_mb"],
            "peak_gpu_reserved_mb": data["peak_gpu_reserved_mb"],
            "process_rss_mb": data["process_rss_mb"],
            "system_ram_available_gb": data["system_ram_available_gb"],
            "phase39_c5_parity_mismatches": data.get("phase39_c5_parity_mismatches"),
            "differs_from_c5_count": data["differs_from_c5_count"],
            "overall_448": aggregate_metrics(items, evals),
            "chat_368": aggregate_metrics([items[i] for i in chat_idx], [evals[i] for i in chat_idx]),
            "by_suite": by_suite,
        }

        lang_dict = {}
        for lang in ("en", "hi", "te", "ta"):
            l_all = [i for i, r in enumerate(items) if r["language"] == lang]
            l_p26 = [i for i in l_all if items[i]["suite"] == "phase26"]
            l_chat = [i for i in l_all if items[i]["suite"] != "phase26"]
            lang_dict[lang] = {
                "overall_112": aggregate_metrics([items[i] for i in l_all], [evals[i] for i in l_all]),
                "phase26_20": aggregate_metrics([items[i] for i in l_p26], [evals[i] for i in l_p26]),
                "chat_92": aggregate_metrics([items[i] for i in l_chat], [evals[i] for i in l_chat]),
            }
        per_lang_metrics["by_config"][cid] = lang_dict

    # Paired statistical comparisons vs C5
    base_items = raw_by_cfg["C5"]["outputs"]
    base_evals = evals_by_cfg["C5"]
    binary_keys = [
        "repetitive_loop",
        "premature_eos_lt8",
        "stopped_on_eos",
        "cross_script",
        "cross_lang",
        "invalid_utf8",
        "non_arith_bleed_hit",
    ]
    for cid in config_ids:
        if cid == "C5":
            continue
        c_items = raw_by_cfg[cid]["outputs"]
        c_evals = evals_by_cfg[cid]
        changed_ids = [
            f"{b['suite']}:{b['id']}"
            for b, c in zip(base_items, c_items)
            if b["generated_text"] != c["generated_text"]
        ]
        bin_cmp = {}
        for k in binary_keys:
            n11 = sum(1 for be, ce in zip(base_evals, c_evals) if be[k] and ce[k])
            n10 = sum(1 for be, ce in zip(base_evals, c_evals) if be[k] and not ce[k])
            n01 = sum(1 for be, ce in zip(base_evals, c_evals) if (not be[k]) and ce[k])
            n00 = sum(1 for be, ce in zip(base_evals, c_evals) if (not be[k]) and (not ce[k]))
            base_rate = 100.0 * (n11 + n10) / len(base_items)
            cand_rate = 100.0 * (n11 + n01) / len(base_items)
            bin_cmp[k] = {
                "c5_count": n11 + n10,
                "cand_count": n11 + n01,
                "abs_diff_pp": round(cand_rate - base_rate, 3),
                "discordant_improved_or_removed_n10": n10,
                "discordant_added_n01": n01,
                "mcnemar_exact_p": mcnemar_exact_p(n01, n10),
            }
        cont_cmp = {
            "latency_s": paired_continuous_stats([r["elapsed_seconds"] for r in base_items], [r["elapsed_seconds"] for r in c_items]),
            "tokens_per_second": paired_continuous_stats([r["tokens_per_second"] for r in base_items], [r["tokens_per_second"] for r in c_items]),
            "tokens_generated": paired_continuous_stats([float(r["tokens_generated"]) for r in base_items], [float(r["tokens_generated"]) for r in c_items]),
            "distinct_1": paired_continuous_stats([e["distinct_1"] for e in base_evals], [e["distinct_1"] for e in c_evals]),
        }
        bench_metrics["paired_vs_c5"][cid] = {
            "changed_prompt_count": len(changed_ids),
            "changed_prompt_ids": changed_ids,
            "binary_mcnemar": bin_cmp,
            "continuous_paired": cont_cmp,
        }

    # Build divergent manual review sheet covering EVERY prompt that changed in ANY candidate config
    all_divergent_indices = sorted({
        i
        for cid in config_ids if cid != "C5"
        for i, (b, c) in enumerate(zip(base_items, raw_by_cfg[cid]["outputs"]))
        if b["generated_text"] != c["generated_text"]
    })

    lines = [
        "# Phase 41A Divergent Outputs — Complete Manual Review Sheet",
        "",
        f"Total prompts differing from C5 baseline across ALL candidate configurations ({', '.join(c for c in config_ids if c != 'C5')}): **{len(all_divergent_indices)} / 448**",
        "",
    ]
    divergent_records = []
    suite_map_p39 = {"phase27": "p27_c5", "phase35": "p35_c5", "phase39": "p39_c5"}
    for i in all_divergent_indices:
        b = base_items[i]
        suite, pid = b["suite"], b["id"]
        meta = meta_lookup[(suite, pid)]
        p39_grade = None
        if suite in suite_map_p39:
            p39_grade = man_p39[suite_map_p39[suite]]["items"].get(pid, {}).get("judgments", {}).get("sft_v2_2_best")

        prompt_repr = meta.get("prompt") or meta.get("turns")
        lines.append(f"## `{suite}:{pid}` (`{b['language']}` / `{b['category']}`)")
        lines.append(f"- **Prompt / Turns:** `{json.dumps(prompt_repr, ensure_ascii=False)}`")
        if meta.get("expected_answers") or meta.get("expected_signals"):
            lines.append(f"- **Expected:** `{meta.get('expected_answers') or meta.get('expected_signals')}`")
        if p39_grade:
            lines.append(f"- **Phase 39 Baseline Manual Grade (`C5`):** `semantic={p39_grade.get('semantic')}`, `failures={p39_grade.get('failure_modes')}`")

        rec_out = {"suite": suite, "id": pid, "language": b["language"], "category": b["category"], "prompt": prompt_repr, "baseline_p39_grade": p39_grade, "variants": {}}
        for cid in config_ids:
            r = raw_by_cfg[cid]["outputs"][i]
            e = evals_by_cfg[cid][i]
            same_tag = " *(SAME AS C5)*" if (cid != "C5" and r["generated_text"] == b["generated_text"]) else ""
            flags = []
            if e["repetitive_loop"]:
                flags.append("LOOP")
            if e["cross_script"]:
                flags.append(f"CROSS_SCRIPT(foreign_indic={e['foreign_indic_chars']})")
            if e["cross_lang"]:
                flags.append(f"CROSS_LANG(latin={e['latin_chars']})")
            if e["invalid_utf8"]:
                flags.append("INVALID_UTF8")
            if e["premature_eos_lt8"]:
                flags.append("PREM_EOS<8")
            lines.append(f"- **`{cid}`** (`tok={r['tokens_generated']}, eos={r['stopped_on_eos']}, flags={flags}`){same_tag}: `{r['generated_text']}`")
            rec_out["variants"][cid] = {"tokens": r["tokens_generated"], "eos": r["stopped_on_eos"], "flags": flags, "text": r["generated_text"]}
        lines.append("")
        divergent_records.append(rec_out)

    (OUT_DIR / "phase41a_benchmark_metrics.json").write_text(json.dumps(bench_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "phase41a_per_language_metrics.json").write_text(json.dumps(per_lang_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (RAW_DIR / "phase41a_divergent_review.md").write_text("\n".join(lines), encoding="utf-8")
    (RAW_DIR / "phase41a_divergent_records.json").write_text(json.dumps(divergent_records, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        cid: {
            "diffs_vs_c5": d["differs_from_c5_count"],
            "c5_parity_err": d["phase39_c5_parity_mismatches"],
            "cross_script": d["overall_448"]["cross_script_contamination_count"],
            "cross_lang": d["overall_448"]["cross_lang_contamination_count"],
            "loop_pct": d["overall_448"]["repetition_loop_pct"],
            "prem_eos_lt8_pct": d["overall_448"]["premature_eos_lt8_pct"],
            "eos_pct": d["overall_448"]["eos_termination_pct"],
            "invalid_utf8": d["overall_448"]["invalid_utf8_count"],
            "mean_lat_s": d["overall_448"]["mean_latency_s"],
            "mean_tok_s": d["overall_448"]["mean_tokens_per_second"],
            "peak_vram_mb": d["peak_gpu_allocated_mb"],
        }
        for cid, d in bench_metrics["by_config"].items()
    }
    print(json.dumps({"divergent_prompts_total": len(all_divergent_indices), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
