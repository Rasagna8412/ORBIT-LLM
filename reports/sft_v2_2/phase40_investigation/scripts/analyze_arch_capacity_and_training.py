import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(r"C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit.model.orbit_model import ORBITConfig, ORBITModel

RUNS = Path(r"C:\orbit_runs")
OUT_ARCH = RUNS / "sft_v2_2" / "phase40_investigation" / "architecture_analysis"
OUT_CAP = RUNS / "sft_v2_2" / "phase40_investigation" / "model_capacity_analysis"
OUT_TRAIN = RUNS / "sft_v2_2" / "phase40_investigation" / "training_analysis"

CHECKPOINTS = {
    "pretrained_v0_1_latest": RUNS / "pretraining_v1" / "orbit_pretraining_latest.pt",
    "pretrained_v0_2_best": RUNS / "pretraining_v2" / "orbit_pretraining_best.pt",
    "sft_v1_best": RUNS / "sft_v1" / "phase29_training" / "checkpoints" / "orbit_instruction_tuning_best.pt",
    "sft_v2_1_best": RUNS / "sft_v2_1" / "phase34_training" / "checkpoints" / "orbit_sft_v2_1_best.pt",
    "sft_v2_2_best": RUNS / "sft_v2_2" / "phase38_training" / "checkpoints" / "orbit_instruction_tuning_best.pt",
    "sft_v2_2_latest": RUNS / "sft_v2_2" / "phase38_training" / "checkpoints" / "orbit_instruction_tuning_latest.pt",
}


def param_group_label(key: str) -> str:
    if key.startswith("token_embedding."):
        return "token_embedding"
    if key.startswith("positional_encoding."):
        return "positional_encoding"
    if key.startswith("final_norm."):
        return "final_norm"
    if key.startswith("lm_head."):
        return "lm_head"
    parts = key.split(".")
    if len(parts) >= 3 and parts[0] in {"blocks", "layers"}:
        layer = f"layer_{parts[1]}"
        sub = parts[2]
        return f"{layer}.{sub}"
    return "other"


def macro_group_label(key: str) -> str:
    if key.startswith("token_embedding."):
        return "token_embedding"
    if key.startswith("positional_encoding."):
        return "positional_encoding"
    if key.startswith("final_norm."):
        return "final_norm"
    if key.startswith("lm_head."):
        return "lm_head"
    if ".attention." in key or ".attn." in key:
        return "transformer_attention_all"
    if ".feedforward." in key or ".ffn." in key or ".mlp." in key:
        return "transformer_ffn_all"
    if ".norm" in key:
        return "transformer_norms_all"
    return "other"


def audit_architecture() -> dict[str, Any]:
    cfg_dict = json.loads((REPO_ROOT / "configs" / "model_config.json").read_text(encoding="utf-8"))
    cfg = ORBITConfig(**cfg_dict)
    model = ORBITModel(cfg)

    seen_ptrs: set[int] = set()
    unique_params: list[tuple[str, torch.nn.Parameter]] = []
    tied_params: list[tuple[str, str, int]] = []
    ptr_to_first_name: dict[int, str] = {}

    for name, p in model.named_parameters():
        ptr = p.data_ptr()
        if ptr in seen_ptrs:
            tied_params.append((name, ptr_to_first_name[ptr], p.numel()))
        else:
            seen_ptrs.add(ptr)
            ptr_to_first_name[ptr] = name
            unique_params.append((name, p))

    total_params = sum(p.numel() for _, p in unique_params)
    by_component: dict[str, int] = defaultdict(int)
    by_macro: dict[str, int] = defaultdict(int)
    by_tensor: list[dict[str, Any]] = []

    for name, p in unique_params:
        n = p.numel()
        by_component[param_group_label(name)] += n
        by_macro[macro_group_label(name)] += n
        by_tensor.append({"name": name, "shape": list(p.shape), "numel": n, "dtype": str(p.dtype)})

    non_emb_params = total_params - by_macro["token_embedding"] - by_macro["positional_encoding"]

    # Standard 2*P forward FLOPs/token + attention matrix multiply overhead 4*L*d*S per token in fwd
    V = cfg.vocab_size
    L = cfg.n_layers
    H = cfg.n_heads
    d = cfg.d_model
    d_ff = cfg.d_ff
    S = cfg.context_length
    head_dim = d // H

    # Exact forward MACs per sequence of length S (ignoring norms/activations linear terms):
    # Linear projections per layer: Q,K,V,Out (4*S*d^2) + FFN w1,w2 (2*S*d*d_ff)
    # Attention matmuls per layer: QK^T (H * S^2 * head_dim = S^2 * d) + Attn*V (S^2 * d)
    # LM head projection: S * d * V
    linear_flops_per_tok = 2 * (L * (4 * d * d + 2 * d * d_ff) + d * V)
    attn_flops_at_S256_per_tok = 2 * L * (2 * S * d)  # 2 * L * 2 * S * d = 4*L*S*d
    attn_flops_causal_half_S256_per_tok = attn_flops_at_S256_per_tok // 2  # causal lower triangle

    # Inference KV-cache vs current full-recompute O(L^2) comparison for generated lengths:
    recompute_table = {}
    for prompt_len in (24, 64):
        for gen_len in (32, 64, 96, 128):
            seq_steps = [min(S, prompt_len + k) for k in range(gen_len)]
            current_forward_tokens = sum(seq_steps)
            kv_cache_forward_tokens = prompt_len + (gen_len - 1)
            recompute_table[f"p{prompt_len}_g{gen_len}"] = {
                "prompt_len": prompt_len,
                "gen_len": gen_len,
                "current_no_kv_forward_token_evals": current_forward_tokens,
                "kv_cache_forward_token_evals": kv_cache_forward_tokens,
                "redundant_compute_factor": round(current_forward_tokens / kv_cache_forward_tokens, 2),
            }

    return {
        "model_config": cfg_dict,
        "head_dim": head_dim,
        "ffn_expansion_ratio": round(d_ff / d, 4),
        "aspect_ratio_d_over_l": round(d / L, 4),
        "total_unique_parameters": total_params,
        "non_embedding_parameters": non_emb_params,
        "non_embedding_pct": round(100.0 * non_emb_params / total_params, 2),
        "token_embedding_pct": round(100.0 * by_macro["token_embedding"] / total_params, 2),
        "positional_encoding_pct": round(100.0 * by_macro["positional_encoding"] / total_params, 2),
        "tied_parameters": [{"alias": a, "target": t, "numel": n} for a, t, n in tied_params],
        "macro_breakdown": dict(by_macro),
        "component_breakdown": dict(by_component),
        "per_layer_params": sum(v for k, v in by_component.items() if k.startswith("layer_0.")),
        "flops_estimate_fwd_per_token": {
            "linear_and_lm_head_flops": linear_flops_per_tok,
            "full_attn_flops_at_ctx256": attn_flops_at_S256_per_tok,
            "causal_attn_flops_at_ctx256": attn_flops_causal_half_S256_per_tok,
            "total_causal_fwd_flops_per_tok": linear_flops_per_tok + attn_flops_causal_half_S256_per_tok,
            "total_6p_training_flops_per_tok_approx": 3 * (linear_flops_per_tok + attn_flops_causal_half_S256_per_tok),
        },
        "no_kv_cache_recompute_factor": recompute_table,
        "tensors": by_tensor,
    }


def compute_theoretical_scaling() -> dict[str, Any]:
    # Strictly analytical calculations! NEVER instantiate larger models.
    configs = [
        {"label": "13.8M (Current Baseline)", "V": 8000, "S": 256, "L": 6, "H": 6, "d": 384, "d_ff": 1536, "ffn_type": "dense_gelu"},
        {"label": "30M (Standard Dense, 8K vocab, ctx=512)", "V": 8000, "S": 512, "L": 8, "H": 8, "d": 512, "d_ff": 2048, "ffn_type": "dense_gelu"},
        {"label": "50M (Standard Dense, 8K vocab, ctx=512)", "V": 8000, "S": 512, "L": 12, "H": 8, "d": 576, "d_ff": 2304, "ffn_type": "dense_gelu"},
        {"label": "100M (Standard Dense, 8K vocab, ctx=512)", "V": 8000, "S": 512, "L": 16, "H": 12, "d": 768, "d_ff": 3072, "ffn_type": "dense_gelu"},
        {"label": "100M (Modern SwiGLU+RoPE, 32K vocab, ctx=1024)", "V": 32000, "S": 1024, "L": 14, "H": 12, "d": 768, "d_ff": 2048, "ffn_type": "swiglu_rope"},
        {"label": "200M (Standard Dense, 8K vocab, ctx=1024)", "V": 8000, "S": 1024, "L": 20, "H": 16, "d": 896, "d_ff": 3584, "ffn_type": "dense_gelu"},
        {"label": "200M (Modern SwiGLU+RoPE, 32K vocab, ctx=1024)", "V": 32000, "S": 1024, "L": 20, "H": 16, "d": 896, "d_ff": 2560, "ffn_type": "swiglu_rope"},
    ]

    # Measure actual bytes per parameter from current training checkpoint structure:
    # Model weights FP32 (4B) + AdamW m (4B) + AdamW v (4B) + Grads FP32 (4B) = 16 bytes/param static state
    # Inference weights FP32 = 4B/param, BF16 = 2B/param
    rows = []
    for c in configs:
        V, S, L, d, d_ff = c["V"], c["S"], c["L"], c["d"], c["d_ff"]
        tok_emb = V * d
        if c["ffn_type"] == "dense_gelu":
            pos_emb = S * d
            per_layer = 4 * (d * d + d) + (d * d_ff + d_ff + d_ff * d + d) + 4 * d
            final_norm = 2 * d
        else:
            # RoPE has 0 learned pos emb params; RMSNorm has d params; SwiGLU has 3 matrices (no bias)
            pos_emb = 0
            per_layer = 4 * (d * d) + 3 * (d * d_ff) + 2 * d
            final_norm = d
        non_emb = L * per_layer + final_norm
        total = tok_emb + pos_emb + non_emb

        # Static training memory (FP32 model + FP32 grads + FP32 AdamW m,v = 16 B/param;
        # plus if BF16 cached weights exist add ~2B/param -> estimate 16B & 18B)
        static_train_mb_16b = total * 16 / (1024 ** 2)
        bf16_infer_mb = total * 2 / (1024 ** 2)
        fp32_ckpt_mb = total * 12 / (1024 ** 2)  # model + m + v as saved on disk

        # Chinchilla 20x compute-optimal tokens (using total and non-embedding):
        chinchilla_20x_total_m = round(20.0 * total / 1e6, 1)
        chinchilla_20x_non_emb_m = round(20.0 * non_emb / 1e6, 1)

        # RTX 3050 6GB (6144 MB, ~5.1 GB practical usable after Windows WDDM/DWM ~1GB overhead)
        rtx3050_5100mb_status = (
            "Comfortably fits (with bs>=4)" if static_train_mb_16b < 1500
            else "Tight / needs small microbatch or grad checkpointing" if static_train_mb_16b < 4200
            else "Infeasible full-AdamW FP32 states in 6GB VRAM without CPU offload / LoRA / 8-bit Adam"
        )

        # Estimated pretraining throughput vs 13.8M on RTX 3050 (measured pretraining_v2 mean: 25,817 tok/s on full ctx=256 windows).
        # Scales roughly inversely with total fwd+bwd FLOPs/tok (including quadratic attention term at sequence length S).
        base_pt_tps = 25817.19
        base_linear = 6 * (6 * (4 * 384 * 384 + 2 * 384 * 1536) + 384 * 8000) / 3  # 2 * linear
        # Use fwd FLOP ratio including causal attention S/2:
        cand_linear_fwd = 2 * (L * (4 * d * d + 2 * d * d_ff) + d * V) if c["ffn_type"] == "dense_gelu" else 2 * (L * (4 * d * d + 3 * d * d_ff) + d * V)
        cand_attn_fwd = 2 * L * S * d
        base_fwd = 27377664 + 1179648
        compute_ratio = (cand_linear_fwd + cand_attn_fwd) / base_fwd
        est_pt_tok_s = base_pt_tps / compute_ratio
        chinchilla_hours = (chinchilla_20x_total_m * 1e6 / est_pt_tok_s) / 3600.0
        cur_272m_hours = (272.037 * 1e6 / est_pt_tok_s) / 3600.0

        rows.append({
            **c,
            "tok_emb_params": tok_emb,
            "pos_emb_params": pos_emb,
            "non_emb_params": non_emb,
            "total_params": total,
            "total_params_M": round(total / 1e6, 2),
            "emb_share_pct": round(100.0 * (tok_emb + pos_emb) / total, 2),
            "bf16_infer_weights_mb": round(bf16_infer_mb, 1),
            "checkpoint_on_disk_mb": round(fp32_ckpt_mb, 1),
            "static_adamw_train_mb_16b": round(static_train_mb_16b, 1),
            "chinchilla_20x_total_tokens_M": chinchilla_20x_total_m,
            "chinchilla_20x_non_emb_tokens_M": chinchilla_20x_non_emb_m,
            "current_83M_unique_corpus_ratio": round(83_172_859 / total, 2),
            "current_272M_3epoch_ratio": round(272_036_967 / total, 2),
            "est_rtx3050_pt_tok_per_s": round(est_pt_tok_s, 0),
            "est_272m_rtx3050_hours": round(cur_272m_hours, 2),
            "est_chinchilla_rtx3050_hours": round(chinchilla_hours, 1),
            "rtx3050_6gb_viability": rtx3050_5100mb_status,
        })

    return {"analytical_scaling_comparison": rows}


def compare_state_dicts(path_a: Path, path_b: Path) -> dict[str, Any]:
    ckpt_a = torch.load(path_a, map_location="cpu", weights_only=False)
    ckpt_b = torch.load(path_b, map_location="cpu", weights_only=False)
    sd_a = ckpt_a["model_state_dict"]
    sd_b = ckpt_b["model_state_dict"]

    meta_a = {
        "step": ckpt_a.get("step"),
        "epoch": ckpt_a.get("epoch"),
        "training_stage": ckpt_a.get("training_stage"),
        "file_bytes": path_a.stat().st_size,
        "has_optimizer_state": ckpt_a.get("optimizer_state_dict") is not None,
        "has_scheduler_state": ckpt_a.get("scheduler_state_dict") is not None,
    }
    meta_b = {
        "step": ckpt_b.get("step"),
        "epoch": ckpt_b.get("epoch"),
        "training_stage": ckpt_b.get("training_stage"),
        "file_bytes": path_b.stat().st_size,
        "has_optimizer_state": ckpt_b.get("optimizer_state_dict") is not None,
        "has_scheduler_state": ckpt_b.get("scheduler_state_dict") is not None,
    }

    del ckpt_a, ckpt_b

    macro_sq_a: dict[str, float] = defaultdict(float)
    macro_sq_diff: dict[str, float] = defaultdict(float)
    macro_dot: dict[str, float] = defaultdict(float)
    macro_sq_b: dict[str, float] = defaultdict(float)
    macro_max_abs: dict[str, float] = defaultdict(float)

    layer_sq_a: dict[str, float] = defaultdict(float)
    layer_sq_b: dict[str, float] = defaultdict(float)
    layer_sq_diff: dict[str, float] = defaultdict(float)
    layer_dot: dict[str, float] = defaultdict(float)

    total_sq_a = 0.0
    total_sq_b = 0.0
    total_sq_diff = 0.0
    total_dot = 0.0
    total_max_abs = 0.0

    # Avoid double counting tied weights (lm_head.weight == token_embedding.embedding.weight)
    seen_keys = []
    for k in sd_a:
        if k == "lm_head.weight" and "token_embedding.embedding.weight" in sd_a:
            continue
        seen_keys.append(k)

    for k in seen_keys:
        ta = sd_a[k].float()
        tb = sd_b[k].float()
        diff = tb - ta
        sq_a = float(torch.sum(ta * ta).item())
        sq_b = float(torch.sum(tb * tb).item())
        sq_d = float(torch.sum(diff * diff).item())
        dot = float(torch.sum(ta * tb).item())
        m_abs = float(torch.max(torch.abs(diff)).item())

        total_sq_a += sq_a
        total_sq_b += sq_b
        total_sq_diff += sq_d
        total_dot += dot
        total_max_abs = max(total_max_abs, m_abs)

        mg = macro_group_label(k)
        macro_sq_a[mg] += sq_a
        macro_sq_b[mg] += sq_b
        macro_sq_diff[mg] += sq_d
        macro_dot[mg] += dot
        macro_max_abs[mg] = max(macro_max_abs[mg], m_abs)

        # Layer-level aggregation
        if k.startswith("blocks.") or k.startswith("layers."):
            layer_id = f"layer_{k.split('.')[1]}"
        else:
            layer_id = mg
        layer_sq_a[layer_id] += sq_a
        layer_sq_b[layer_id] += sq_b
        layer_sq_diff[layer_id] += sq_d
        layer_dot[layer_id] += dot

    def summarize(sq_a: float, sq_b: float, sq_d: float, dot: float, max_abs: float | None = None) -> dict[str, float]:
        norm_a = math.sqrt(sq_a)
        norm_b = math.sqrt(sq_b)
        norm_d = math.sqrt(sq_d)
        rel = (norm_d / norm_a * 100.0) if norm_a > 0 else 0.0
        cos = (dot / (norm_a * norm_b)) if (norm_a > 0 and norm_b > 0) else 0.0
        out = {
            "norm_a": round(norm_a, 4),
            "norm_b": round(norm_b, 4),
            "l2_diff": round(norm_d, 4),
            "relative_diff_pct": round(rel, 4),
            "cosine_similarity": round(cos, 6),
        }
        if max_abs is not None:
            out["max_abs_diff"] = round(max_abs, 6)
        return out

    macro_summary = {
        mg: summarize(macro_sq_a[mg], macro_sq_b[mg], macro_sq_diff[mg], macro_dot[mg], macro_max_abs[mg])
        for mg in sorted(macro_sq_a)
    }
    layer_summary = {
        lg: summarize(layer_sq_a[lg], layer_sq_b[lg], layer_sq_diff[lg], layer_dot[lg])
        for lg in sorted(layer_sq_a)
    }

    return {
        "from": meta_a,
        "to": meta_b,
        "overall": summarize(total_sq_a, total_sq_b, total_sq_diff, total_dot, total_max_abs),
        "by_macro_component": macro_summary,
        "by_layer": layer_summary,
    }


def extract_pretraining_curve_milestones() -> dict[str, Any]:
    out = {}
    for run_name, p in [
        ("pretraining_v1", RUNS / "pretraining_v1" / "logs" / "metrics_pretraining.jsonl"),
        ("pretraining_v2", RUNS / "pretraining_v2" / "logs" / "metrics_pretraining.jsonl"),
    ]:
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        evals = [
            {
                "step": r["step"],
                "epoch": r.get("epoch"),
                "train_loss": r.get("train_loss"),
                "val_loss": r.get("val_loss"),
                "val_perplexity": r.get("val_perplexity"),
                "lr": r.get("learning_rate"),
                "grad_norm": r.get("grad_norm"),
                "tok_s": r.get("tokens_per_second"),
            }
            for r in rows
            if r.get("val_loss") is not None
        ]
        grad_norms = [r["grad_norm"] for r in rows if r.get("grad_norm") is not None]
        tps_vals = [r["tokens_per_second"] for r in rows if r.get("tokens_per_second") is not None]
        out[run_name] = {
            "total_logged_steps": len(rows),
            "first_step": rows[0] if rows else None,
            "last_step": rows[-1] if rows else None,
            "grad_norm_min": round(min(grad_norms), 4) if grad_norms else None,
            "grad_norm_mean": round(sum(grad_norms) / len(grad_norms), 4) if grad_norms else None,
            "grad_norm_max": round(max(grad_norms), 4) if grad_norms else None,
            "tps_mean": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None,
            "eval_points": evals,
        }
    return out


def main() -> None:
    OUT_ARCH.mkdir(parents=True, exist_ok=True)
    OUT_CAP.mkdir(parents=True, exist_ok=True)
    OUT_TRAIN.mkdir(parents=True, exist_ok=True)

    arch = audit_architecture()
    cap = compute_theoretical_scaling()
    pt_curves = extract_pretraining_curve_milestones()

    pairs = [
        ("v0_1_to_v0_2", CHECKPOINTS["pretrained_v0_1_latest"], CHECKPOINTS["pretrained_v0_2_best"]),
        ("v0_2_to_sft_v1", CHECKPOINTS["pretrained_v0_2_best"], CHECKPOINTS["sft_v1_best"]),
        ("v0_2_to_sft_v2_1", CHECKPOINTS["pretrained_v0_2_best"], CHECKPOINTS["sft_v2_1_best"]),
        ("v0_2_to_sft_v2_2", CHECKPOINTS["pretrained_v0_2_best"], CHECKPOINTS["sft_v2_2_best"]),
        ("sft_v2_1_to_sft_v2_2", CHECKPOINTS["sft_v2_1_best"], CHECKPOINTS["sft_v2_2_best"]),
    ]
    drift = {}
    for label, pa, pb in pairs:
        drift[label] = compare_state_dicts(pa, pb)

    (OUT_ARCH / "phase40_arch_metrics.json").write_text(json.dumps(arch, indent=2), encoding="utf-8")
    (OUT_CAP / "phase40_scaling_metrics.json").write_text(json.dumps(cap, indent=2), encoding="utf-8")
    (OUT_TRAIN / "phase40_training_metrics.json").write_text(
        json.dumps({"pretraining_curves": pt_curves, "checkpoint_weight_drift": drift}, indent=2),
        encoding="utf-8",
    )

    summary = {
        "total_params": arch["total_unique_parameters"],
        "non_emb_params": arch["non_embedding_parameters"],
        "token_emb_pct": arch["token_embedding_pct"],
        "pos_emb_pct": arch["positional_encoding_pct"],
        "drift_overall_rel_pct": {k: v["overall"]["relative_diff_pct"] for k, v in drift.items()},
        "drift_overall_cos": {k: v["overall"]["cosine_similarity"] for k, v in drift.items()},
        "pretraining_eval_counts": {k: len(v["eval_points"]) for k, v in pt_curves.items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
