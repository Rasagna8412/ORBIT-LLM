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
    """Tokenizer-compatible conversation template using existing 8K vocabulary tokens."""

    name: str = "compact_role"
    user_prefix: str = "U: "
    assistant_prefix: str = "\nA: "
    turn_separator: str = "\n"

    def format_prompt_for_inference(self, turns: Sequence[Dict[str, str]]) -> str:
        """Render conversation history ending cleanly at the assistant generation cue."""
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
                parts.append(self.assistant_prefix + content + "<|eos|>")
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


def encode_sft_turns(
    tokenizer: ORBITTokenizer,
    turns: Sequence[Dict[str, str]],
    context_length: int = 256,
    chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
    ignore_index: int = -100,
    truncation_policy: str = "drop_trailing_turns",
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Encode an SFT conversation into ``(input_ids, target_ids)`` with assistant-only loss masking.

    Layout before causal shifting:
      ``<|bos|> U: {u1}\\nA: {a1}<|eos|> [\\nU: {u2}\\nA: {a2}<|eos|> ...]``

    Prompt tokens, BOS, role headers, and turn separators map to ``ignore_index`` (-100)
    in ``target_ids``. Only assistant content tokens and terminal ``<|eos|>`` per turn are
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

    encoded_pairs: List[Tuple[List[int], List[int]]] = []
    for idx in range(0, len(turns), 2):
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

        pref = (chat_format.turn_separator if idx > 0 else "") + chat_format.user_prefix
        prompt_str = pref + u_text + chat_format.assistant_prefix
        prompt_ids = tokenizer.encode(prompt_str, add_bos=False, add_eos=False, parse_special_tokens=False)
        resp_ids = tokenizer.encode(a_text, add_bos=False, add_eos=False, parse_special_tokens=False) + [eos_id]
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
            # Fit Turn 1 inside context_length by keeping prompt + truncated response ending in EOS.
            room_total = max_full_tokens - len(full_ids)
            if len(p_ids) + 2 > room_total:
                return [], [], {"fits": False, "reason": "prompt_exceeds_context", "kept_turns": 0}
            resp_budget = room_total - len(p_ids) - 1  # reserve 1 slot for trailing EOS
            trimmed_resp = r_ids[:-1][: max(1, resp_budget)] + [eos_id]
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
