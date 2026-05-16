#!/usr/bin/env python3
"""
Compute CER for decode_qwen3_asr_chunked.py output JSONL.

Example:
  python3 compute_decoded_cer.py --input-jsonl /path/to/decoded.jsonl
"""

from __future__ import annotations

import argparse
import json
import string
import unicodedata
from pathlib import Path
from typing import Iterable, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute overall CER for decoded JSONL.")
    parser.add_argument("--input-jsonl", required=True, type=Path, help="Output JSONL from decode_qwen3_asr_chunked.py.")
    parser.add_argument("--hyp-field", default="hyp", help='Hypothesis field name. Default: "hyp".')
    parser.add_argument(
        "--keep-spaces",
        action="store_true",
        help="Keep whitespace when computing CER. By default whitespace is removed.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[Tuple[int, dict]]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_num, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_num}: {exc}") from exc


def get_gt_text(record: dict) -> str:
    supervisions = record.get("supervisions") or []
    if isinstance(supervisions, list) and supervisions:
        return "".join(str(item.get("text", "")) for item in supervisions if isinstance(item, dict))
    return str(record.get("gt", record.get("text", "")))


def normalize_for_cer(text: object, *, keep_spaces: bool = False) -> str:
    value = "" if text is None else str(text)
    value = unicodedata.normalize("NFKC", value)
    chars = []
    for ch in value:
        if unicodedata.category(ch).startswith("P") or ch in string.punctuation:
            continue
        if ch.isspace() and not keep_spaces:
            continue
        chars.append(ch)
    return "".join(chars)


def edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i] + [0] * len(right)
        for j, right_char in enumerate(right, start=1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (left_char != right_char),
            )
        previous = current
    return previous[-1]


def compute_cer(gt: str, hyp: str, *, keep_spaces: bool) -> Tuple[int, int, float]:
    norm_gt = normalize_for_cer(gt, keep_spaces=keep_spaces)
    norm_hyp = normalize_for_cer(hyp, keep_spaces=keep_spaces)
    errors = edit_distance(norm_gt, norm_hyp)
    ref_chars = len(norm_gt)
    if ref_chars == 0:
        cer = 0.0 if not norm_hyp else 1.0
    else:
        cer = errors / ref_chars
    return errors, ref_chars, cer


def main() -> None:
    args = parse_args()
    if not args.input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL does not exist: {args.input_jsonl}")

    total_errors = 0
    total_ref_chars = 0
    total_samples = 0
    missing_hyp = 0

    for _, record in read_jsonl(args.input_jsonl):
        total_samples += 1
        gt = get_gt_text(record)
        hyp = str(record.get(args.hyp_field, ""))
        if not hyp:
            missing_hyp += 1

        errors, ref_chars, _ = compute_cer(gt, hyp, keep_spaces=args.keep_spaces)
        total_errors += errors
        total_ref_chars += ref_chars

    overall_cer = total_errors / total_ref_chars if total_ref_chars else 0.0
    print(f"Samples: {total_samples}")
    print(f"Missing/empty hyp: {missing_hyp}")
    print(f"Total errors: {total_errors}")
    print(f"Total reference chars: {total_ref_chars}")
    print(f"Overall CER: {overall_cer:.6f}")


if __name__ == "__main__":
    main()
