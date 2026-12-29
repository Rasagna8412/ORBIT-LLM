"""Supervised fine-tuning (SFT) dataset, format encoding, prompt masking, and splitting."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from orbit.model.orbit_model import ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training.dataloader import collate_lm_batch
from orbit.training.loss import compute_perplexity


@dataclass(frozen=True)
class SFTChatFormat:
    """Tokenizer-compatible canonical conversation template using existing 8K vocabulary tokens.

    To align Byte-Level BPE pretokenization boundaries across pretraining, SFT training, and
    inference, ``assistant_prefix`` terminates at ``"\\nA:"`` (without trailing space), while
    ``assistant_response_prefix`` (``" "``) is prepended directly to each assistant payload
    so leading spaces merge naturally onto the response's first word or number.
    """

    name: str = "compact_role"
    user_prefix: str = "U: "
    assistant_prefix: str = "\nA:"
    assistant_response_prefix: str = " "
    turn_separator: str = "\n"

    def format_prompt_for_inference(self, turns: Sequence[Dict[str, str]]) -> str:
        """Render conversation history ending cleanly at the canonical assistant cue (``\\nA:``)."""
        if not turns:
            raise ValueError("turns cannot be empty when formatting inference prompt.")
        parts: List[str] = []
        for idx, turn in enumerate(turns):
            role = str(turn.get("role", "")).strip().lower()
            content = str(turn.get("content", "")).strip()
            if role == "user":
                pref = (self.turn_separator if idx > 0 else "") + self.user_prefix
                parts.append(pref + content)
            elif role == "assistant":
                parts.append(
                    self.assistant_prefix + self.assistant_response_prefix + content + "<|eos|>"
                )
            else:
                raise ValueError(f"Unsupported turn role {role!r}; expected 'user' or 'assistant'.")
        if str(turns[-1].get("role", "")).strip().lower() != "user":
            raise ValueError("Last turn in inference prompt must have role 'user'.")
        parts.append(self.assistant_prefix)
        return "".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


COMPACT_ROLE_FORMAT = SFTChatFormat()


def normalize_sft_turns(record: Dict[str, Any]) -> List[Dict[str, str]]:
    """Extract normalized alternating user/assistant turns from a raw or formatted SFT dict."""
    raw_turns = record.get("turns")
    if isinstance(raw_turns, list) and raw_turns:
        turns: List[Dict[str, str]] = []
        for item in raw_turns:
            if not isinstance(item, dict):
                raise ValueError("Each item in 'turns' must be a dict.")
            role = str(item.get("role", "")).strip().lower()
            if role in ("prompter", "human"):
                role = "user"
            content = str(item.get("content") or item.get("text") or "").strip()
            turns.append({"role": role, "content": content})
        return turns

    user_txt = str(record.get("instruction") or record.get("user") or record.get("prompt") or "").strip()
    ctx_txt = str(record.get("context") or "").strip()
    if ctx_txt and user_txt:
        user_txt = f"{user_txt}\n\n{ctx_txt}"
    asst_txt = str(record.get("response") or record.get("assistant") or record.get("completion") or "").strip()
    if user_txt or asst_txt:
        return [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": asst_txt},
        ]
    raise ValueError("SFT record missing 'turns' or instruction/response fields.")


def _encode_user_cue_ids(
    tokenizer: ORBITTokenizer,
    u_text: str,
    turn_idx: int,
    chat_format: SFTChatFormat,
) -> List[int]:
    pref = (chat_format.turn_separator if turn_idx > 0 else "") + chat_format.user_prefix
    prompt_str = pref + u_text + chat_format.assistant_prefix
    return tokenizer.encode(prompt_str, add_bos=False, add_eos=False, parse_special_tokens=False)


def _encode_assistant_payload_ids(
    tokenizer: ORBITTokenizer,
    a_text: str,
    chat_format: SFTChatFormat,
    eos_id: Optional[int],
) -> List[int]:
    resp_str = chat_format.assistant_response_prefix + a_text
    ids = tokenizer.encode(resp_str, add_bos=False, add_eos=False, parse_special_tokens=False)
    if eos_id is not None:
        ids.append(eos_id)
    return ids


def encode_inference_turns(
    tokenizer: ORBITTokenizer,
    turns: Sequence[Dict[str, str]],
    chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
    context_length: Optional[int] = None,
    truncate_prompt: bool = True,
) -> List[int]:
    """Encode multi-turn conversation inference prompt identically to SFT training prefixes.

    Guarantees exact token-for-token alignment between Turn-1..Turn-k context in inference and
    the corresponding SFT training prefix produced by ``encode_sft_turns``.
    """
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define both bos_token_id and eos_token_id.")
    if not turns or len(turns) % 2 == 0:
        raise ValueError(
            f"Inference conversation must contain odd turn count ending with 'user', got {len(turns)}."
        )

    bos_id = int(tokenizer.bos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    segment_pairs: List[List[int]] = []
    for pair_idx in range(0, len(turns) - 1, 2):
        u_turn = turns[pair_idx]
        a_turn = turns[pair_idx + 1]
        if str(u_turn.get("role", "")).strip().lower() != "user":
            raise ValueError(f"Expected 'user' at turn {pair_idx}, got {u_turn.get('role')!r}")
        if str(a_turn.get("role", "")).strip().lower() != "assistant":
            raise ValueError(f"Expected 'assistant' at turn {pair_idx + 1}, got {a_turn.get('role')!r}")
        u_text = str(u_turn.get("content", "")).strip()
        a_text = str(a_turn.get("content", "")).strip()
        if not u_text:
            raise ValueError(f"Empty user content at turn {pair_idx}.")
        if not a_text:
            raise ValueError(f"Empty assistant content at turn {pair_idx + 1}.")
        p_ids = _encode_user_cue_ids(tokenizer, u_text, pair_idx, chat_format)
        r_ids = _encode_assistant_payload_ids(tokenizer, a_text, chat_format, eos_id)
        segment_pairs.append(p_ids + r_ids)

    final_u = turns[-1]
    if str(final_u.get("role", "")).strip().lower() != "user":
        raise ValueError(f"Last turn in inference prompt must be 'user', got {final_u.get('role')!r}.")
    final_u_text = str(final_u.get("content", "")).strip()
    if not final_u_text:
        raise ValueError("Final user turn cannot be empty.")
    final_idx = len(turns) - 1
    final_prompt_ids = _encode_user_cue_ids(tokenizer, final_u_text, final_idx, chat_format)

    ids = [bos_id]
    for seg in segment_pairs:
        ids.extend(seg)
    ids.extend(final_prompt_ids)

    if context_length is not None and len(ids) > context_length:
        if not truncate_prompt:
            raise ValueError(
                f"Encoded prompt length ({len(ids)}) exceeds context_length ({context_length})."
            )
        # First drop oldest historical pairs cleanly from Turn-0 while preserving BOS if needed
        trimmed_pairs = list(segment_pairs)
        while trimmed_pairs:
            trimmed_pairs.pop(0)
            # Re-encode oldest remaining turn header without leading turn_separator
            cand_u_idx = len(turns) - 1 - 2 * len(trimmed_pairs)
            rebuilt = [bos_id]
            for offset, pair_idx in enumerate(range(cand_u_idx, len(turns) - 1, 2)):
                ut = str(turns[pair_idx].get("content", "")).strip()
                at = str(turns[pair_idx + 1].get("content", "")).strip()
                rebuilt.extend(_encode_user_cue_ids(tokenizer, ut, 0 if offset == 0 else 2, chat_format))
                rebuilt.extend(_encode_assistant_payload_ids(tokenizer, at, chat_format, eos_id))
            f_ids = _encode_user_cue_ids(
                tokenizer, final_u_text, 0 if not trimmed_pairs else final_idx, chat_format
            )
            rebuilt.extend(f_ids)
            if len(rebuilt) <= context_length:
                return rebuilt
        ids = ([bos_id] + _encode_user_cue_ids(tokenizer, final_u_text, 0, chat_format))[-context_length:]

    return ids


def encode_sft_turns(
    tokenizer: ORBITTokenizer,
    turns: Sequence[Dict[str, str]],
    context_length: int = 256,
    chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
    ignore_index: int = -100,
    truncation_policy: str = "drop_trailing_turns",
    append_final_eos: bool = True,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Encode an SFT conversation into ``(input_ids, target_ids)`` with assistant-only loss masking.

    Layout before causal shifting (canonical split at ``assistant_prefix``):
      ``<|bos|> U: {u1}\\nA: {a1}<|eos|> [\\nU: {u2}\\nA: {a2}<|eos|> ...]``

    Prompt tokens, BOS, role headers, and turn separators map to ``ignore_index`` (-100)
    in ``target_ids``. Only assistant content tokens (including the prepended leading space from
    ``assistant_response_prefix``) and terminal ``<|eos|>`` per turn (when enabled) are
    supervised. User and assistant payloads are tokenized with ``parse_special_tokens=False``
    so embedded control-token strings cannot inject spurious EOS/BOS boundaries.
    """
    if context_length < 4:
        raise ValueError(f"context_length must be >= 4, got {context_length}")
    if truncation_policy not in {"drop_trailing_turns", "truncate_tail", "error"}:
        raise ValueError(
            f"Invalid truncation_policy {truncation_policy!r}; "
            "choose 'drop_trailing_turns', 'truncate_tail', or 'error'."
        )
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define both bos_token_id and eos_token_id for SFT.")
    if len(turns) < 2 or len(turns) % 2 != 0:
        raise ValueError(f"SFT conversation must contain >=1 complete (user, assistant) pair, got {len(turns)} turns.")

    bos_id = int(tokenizer.bos_token_id)
    eos_id = int(tokenizer.eos_token_id)
    max_full_tokens = context_length + 1
    num_pairs = len(turns) // 2

    encoded_pairs: List[Tuple[List[int], List[int]]] = []
    for pair_idx, idx in enumerate(range(0, len(turns), 2)):
        u_turn = turns[idx]
        a_turn = turns[idx + 1]
        if str(u_turn.get("role", "")).strip().lower() != "user":
            raise ValueError(f"Expected 'user' at turn {idx}, got {u_turn.get('role')!r}")
        if str(a_turn.get("role", "")).strip().lower() != "assistant":
            raise ValueError(f"Expected 'assistant' at turn {idx + 1}, got {a_turn.get('role')!r}")

        u_text = str(u_turn.get("content", "")).strip()
        a_text = str(a_turn.get("content", "")).strip()
        if not u_text:
            raise ValueError(f"Empty user instruction at turn {idx}.")
        if not a_text:
            raise ValueError(f"Empty assistant response at turn {idx + 1}.")

        prompt_ids = _encode_user_cue_ids(tokenizer, u_text, idx, chat_format)
        use_eos = eos_id if (pair_idx < num_pairs - 1 or append_final_eos) else None
        resp_ids = _encode_assistant_payload_ids(tokenizer, a_text, chat_format, use_eos)
        encoded_pairs.append((prompt_ids, resp_ids))

    full_ids: List[int] = [bos_id]
    loss_mask: List[int] = [0]
    kept_pairs = 0
    was_truncated = False

    for pair_idx, (p_ids, r_ids) in enumerate(encoded_pairs):
        needed = len(p_ids) + len(r_ids)
        if len(full_ids) + needed <= max_full_tokens:
            full_ids.extend(p_ids)
            loss_mask.extend([0] * len(p_ids))
            full_ids.extend(r_ids)
            loss_mask.extend([1] * len(r_ids))
            kept_pairs += 1
        elif truncation_policy == "error":
            raise ValueError(
                f"SFT sequence length ({len(full_ids) + needed}) exceeds max shifted budget ({max_full_tokens})."
            )
        elif truncation_policy == "truncate_tail" and pair_idx == 0:
            # Fit Turn 1 inside context_length by keeping prompt + truncated response (with EOS if enabled).
            room_total = max_full_tokens - len(full_ids)
            use_eos = (pair_idx < num_pairs - 1 or append_final_eos)
            min_tail = 2 if use_eos else 1
            if len(p_ids) + min_tail > room_total:
                return [], [], {"fits": False, "reason": "prompt_exceeds_context", "kept_turns": 0}
            if use_eos:
                resp_budget = room_total - len(p_ids) - 1
                trimmed_resp = r_ids[:-1][: max(1, resp_budget)] + [eos_id]
            else:
                resp_budget = room_total - len(p_ids)
                trimmed_resp = r_ids[: max(1, resp_budget)]
            full_ids.extend(p_ids)
            loss_mask.extend([0] * len(p_ids))
            full_ids.extend(trimmed_resp)
            loss_mask.extend([1] * len(trimmed_resp))
            kept_pairs = 1
            was_truncated = True
            break
        else:
            was_truncated = True
            break

    if kept_pairs == 0:
        return [], [], {"fits": False, "reason": "exceeds_context_length", "kept_turns": 0}

    input_ids = full_ids[:-1]
    target_ids = [tok_id if m == 1 else ignore_index for tok_id, m in zip(full_ids[1:], loss_mask[1:])]
    sup_count = sum(1 for t in target_ids if t != ignore_index)
    eos_sup_count = sum(1 for t in target_ids if t == eos_id)
    if sup_count <= 0:
        raise RuntimeError("Internal SFT masking error: zero supervised target tokens.")

    stats = {
        "fits": True,
        "kept_turns": kept_pairs,
        "total_turns": len(encoded_pairs),
        "was_truncated": was_truncated,
        "input_length": len(input_ids),
        "supervised_tokens": sup_count,
        "masked_tokens": len(target_ids) - sup_count,
        "eos_targets": eos_sup_count,
    }
    return input_ids, target_ids, stats


class SFTDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """In-memory tokenized SFT dataset preserving single-conversation isolation and prompt masking."""

    def __init__(
        self,
        records_or_path: str | Path | Sequence[Dict[str, Any]],
        tokenizer: ORBITTokenizer,
        context_length: int = 256,
        chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
        ignore_index: int = -100,
        truncation_policy: str = "drop_trailing_turns",
        drop_unfit: bool = True,
    ) -> None:
        if context_length <= 0:
            raise ValueError(f"context_length must be > 0, got {context_length}")
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.chat_format = chat_format
        self.ignore_index = ignore_index
        self.truncation_policy = truncation_policy

        raw_records: List[Dict[str, Any]]
        if isinstance(records_or_path, (str, Path)):
            p = Path(records_or_path)
            if not p.is_file():
                raise FileNotFoundError(f"SFT dataset file not found: {p}")
            raw_records = []
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        raw_records.append(json.loads(line))
        else:
            raw_records = list(records_or_path)

        self._samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.languages: List[str] = []
        self.record_ids: List[str] = []
        self.skipped_count: int = 0
        self.total_supervised_tokens: int = 0
        self.total_eos_targets: int = 0

        for idx, rec in enumerate(raw_records):
            try:
                turns = normalize_sft_turns(rec)
                inp, tgt, st = encode_sft_turns(
                    tokenizer=tokenizer,
                    turns=turns,
                    context_length=context_length,
                    chat_format=chat_format,
                    ignore_index=ignore_index,
                    truncation_policy=truncation_policy,
                    append_final_eos=bool(rec.get("append_eos", True)),
                )
            except ValueError:
                if drop_unfit:
                    self.skipped_count += 1
                    continue
                raise

            if not inp or not st.get("fits", False):
                if drop_unfit:
                    self.skipped_count += 1
                    continue
                raise ValueError(f"SFT record index {idx} did not fit context_length={context_length}")

            self._samples.append(
                (torch.tensor(inp, dtype=torch.long), torch.tensor(tgt, dtype=torch.long))
            )
            self.languages.append(str(rec.get("language") or "unknown"))
            self.record_ids.append(str(rec.get("id") or f"sft_{idx}"))
            self.total_supervised_tokens += int(st["supervised_tokens"])
            self.total_eos_targets += int(st["eos_targets"])

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._samples[index]

    def language_indices(self) -> Dict[str, List[int]]:
        """Map each language tag to item indices inside this SFTDataset."""
        grouped: Dict[str, List[int]] = defaultdict(list)
        for idx, lg in enumerate(self.languages):
            grouped[lg].append(idx)
        return dict(grouped)


def collate_sft_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length SFT ``(inputs, targets)`` and return ``(inputs, targets, attention_mask)``."""
    return collate_lm_batch(batch, pad_token_id=pad_token_id, ignore_index=ignore_index)


def create_sft_dataloader(
    dataset: Dataset[Tuple[torch.Tensor, torch.Tensor]],
    batch_size: int = 8,
    shuffle: bool = True,
    pad_token_id: int = 0,
    ignore_index: int = -100,
    drop_last: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    sampler: Optional[Sampler[int]] = None,
) -> DataLoader[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a PyTorch DataLoader for unpacked SFT conversations."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(False if sampler is not None else shuffle),
        sampler=sampler,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=lambda b: collate_sft_batch(b, pad_token_id=pad_token_id, ignore_index=ignore_index),
    )


def group_aware_sft_split(
    records: Sequence[Dict[str, Any]],
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically split SFT records into train/val/test without breaking conversation groups."""
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and (val_ratio + test_ratio) < 1.0):
        raise ValueError(f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        grp = rec.get("conversation_group_id")
        if not grp:
            raw_key = str(rec.get("id") or idx)
            grp = f"ungrouped_{hashlib.sha1(raw_key.encode('utf-8')).hexdigest()[:12]}"
        groups[str(grp)].append(rec)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    total_n = len(records)
    val_target = int(round(total_n * val_ratio))
    test_target = int(round(total_n * test_ratio))

    train_out: List[Dict[str, Any]] = []
    val_out: List[Dict[str, Any]] = []
    test_out: List[Dict[str, Any]] = []

    for gk in keys:
        g = groups[gk]
        if len(val_out) < val_target:
            val_out.extend(g)
        elif len(test_out) < test_target:
            test_out.extend(g)
        else:
            train_out.extend(g)
    return train_out, val_out, test_out


@torch.no_grad()
def evaluate_sft_by_language(
    model: ORBITModel,
    dataset: SFTDataset,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
    ignore_index: int = -100,
) -> Dict[str, Any]:
    """Compute exact masked SFT cross-entropy loss overall and independently per language."""
    dev = torch.device(device) if isinstance(device, str) else device
    pad_id = dataset.tokenizer.pad_token_id if dataset.tokenizer.pad_token_id is not None else 0
    was_training = model.training
    model.eval()

    per_lang: Dict[str, Any] = {}
    overall_weighted = 0.0
    overall_tokens = 0
    overall_examples = 0

    try:
        for lg, indices in sorted(dataset.language_indices().items()):
            subset = torch.utils.data.Subset(dataset, indices)
            loader = create_sft_dataloader(
                subset,
                batch_size=batch_size,
                shuffle=False,
                pad_token_id=pad_id,
                ignore_index=ignore_index,
                num_workers=0,
                pin_memory=False,
            )
            w_sum = 0.0
            t_sum = 0
            for inputs, targets, attn_mask in loader:
                valid_cnt = int((targets != ignore_index).sum().item())
                if valid_cnt <= 0:
                    continue
                out = model(
                    inputs.to(dev),
                    targets=targets.to(dev),
                    attention_mask=attn_mask.to(dev),
                    ignore_index=ignore_index,
                )
                assert out.loss is not None
                w_sum += float(out.loss.item()) * valid_cnt
                t_sum += valid_cnt

            mean_loss = (w_sum / t_sum) if t_sum > 0 else None
            per_lang[lg] = {
                "examples": len(indices),
                "supervised_tokens": t_sum,
                "loss": round(mean_loss, 6) if mean_loss is not None else None,
                "perplexity": round(compute_perplexity(mean_loss), 4) if mean_loss is not None else None,
            }
            overall_weighted += w_sum
            overall_tokens += t_sum
            overall_examples += len(indices)
    finally:
        if was_training:
            model.train()

    overall_loss = (overall_weighted / overall_tokens) if overall_tokens > 0 else None
    return {
        "overall": {
            "examples": overall_examples,
            "supervised_tokens": overall_tokens,
            "loss": round(overall_loss, 6) if overall_loss is not None else None,
            "perplexity": round(compute_perplexity(overall_loss), 4) if overall_loss is not None else None,
        },
        "by_language": per_lang,
    }
