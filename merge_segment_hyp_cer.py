#!/usr/bin/env python3
"""
Merge segment-level ASR hypotheses and compute CER against icefall JSONL groundtruth.

Example:
  python3 merge_segment_hyp_cer.py \
    --groundtruth-jsonl /path/to/groundtruth.jsonl \
    --hyp-jsonl /path/to/hyp.jsonl \
    --out-jsonl /path/to/out.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import string
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


SEGMENT_STEM_RE = re.compile(r"^(?P<base>.+)_(?P<index>\d+)$")
DEFAULT_HYP_FIELD = "hyp_by_qwen3_asr"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge VAD segment hypotheses back to original recordings and compute CER."
    )
    parser.add_argument("--groundtruth-jsonl", required=True, type=Path, help="Icefall/Lhotse groundtruth JSONL.")
    parser.add_argument("--hyp-jsonl", required=True, type=Path, help="Segment-level ASR result JSONL.")
    parser.add_argument("--out-jsonl", required=True, type=Path, help="Output merged JSONL path.")
    parser.add_argument(
        "--hyp-field",
        default=DEFAULT_HYP_FIELD,
        help=f"Field name containing segment hypothesis text. Default: {DEFAULT_HYP_FIELD}",
    )
    parser.add_argument(
        "--audio-field",
        default="audio",
        help="Field name containing segment audio path. Default: audio",
    )
    parser.add_argument(
        "--keep-spaces",
        action="store_true",
        help="Keep whitespace when computing CER. By default whitespace is removed.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_num}: {exc}") from exc


def normalize_for_cer(text: object, *, keep_spaces: bool = False) -> str:
    """Ignore punctuation and, by default, whitespace for CER."""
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
    """Levenshtein distance using O(min(m, n)) memory."""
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


def get_groundtruth_text(record: dict) -> str:
    supervisions = record.get("supervisions") or []
    if supervisions and isinstance(supervisions, list):
        return "".join(str(item.get("text", "")) for item in supervisions if isinstance(item, dict))
    return str(record.get("text", ""))


def get_groundtruth_audio_stem(record: dict) -> str:
    recording = record.get("recording") or {}
    sources = recording.get("sources") or []
    if sources and isinstance(sources, list):
        first_source = sources[0] if isinstance(sources[0], dict) else {}
        source = first_source.get("source")
        if source:
            return Path(str(source)).stem
    return str(record.get("id", ""))


def segment_base_and_index(audio_path: object) -> Tuple[str, int]:
    stem = Path(str(audio_path)).stem
    match = SEGMENT_STEM_RE.match(stem)
    if not match:
        raise ValueError(f"Cannot parse segment index from audio path: {audio_path}")
    return match.group("base"), int(match.group("index"))


def load_groundtruth(path: Path) -> Dict[str, dict]:
    groundtruth: Dict[str, dict] = {}
    for record in read_jsonl(path):
        audio_stem = get_groundtruth_audio_stem(record)
        sample_id = str(record.get("id", audio_stem))
        gt = get_groundtruth_text(record)
        item = {
            "id": sample_id,
            "audio_stem": audio_stem,
            "gt": gt,
            "source": record,
        }
        groundtruth[audio_stem] = item
        groundtruth[sample_id] = item
    return groundtruth


def load_segment_hypotheses(path: Path, *, audio_field: str, hyp_field: str) -> Dict[str, List[Tuple[int, str, str]]]:
    grouped: Dict[str, List[Tuple[int, str, str]]] = {}
    for record in read_jsonl(path):
        if audio_field not in record:
            raise KeyError(f"Missing audio field '{audio_field}' in hyp record: {record}")
        base, index = segment_base_and_index(record[audio_field])
        hyp = str(record.get(hyp_field, ""))
        grouped.setdefault(base, []).append((index, hyp, str(record[audio_field])))

    for segments in grouped.values():
        segments.sort(key=lambda item: item[0])
    return grouped


def build_output_records(
    groundtruth: Dict[str, dict],
    grouped_hyps: Dict[str, List[Tuple[int, str, str]]],
    *,
    keep_spaces: bool,
) -> Tuple[List[dict], dict]:
    records = []
    seen_items = set()
    total_errors = 0
    total_ref_chars = 0

    for base, segments in sorted(grouped_hyps.items()):
        gt_item = groundtruth.get(base)
        if gt_item is None:
            records.append(
                {
                    "id": base,
                    "audio_stem": base,
                    "gt": "",
                    "hyp": "".join(hyp for _, hyp, _ in segments),
                    "cer": None,
                    "errors": None,
                    "ref_chars": 0,
                    "num_segments": len(segments),
                    "missing_groundtruth": True,
                }
            )
            continue

        identity = id(gt_item)
        seen_items.add(identity)
        gt = gt_item["gt"]
        hyp = "".join(hyp for _, hyp, _ in segments)
        normalized_gt = normalize_for_cer(gt, keep_spaces=keep_spaces)
        normalized_hyp = normalize_for_cer(hyp, keep_spaces=keep_spaces)
        errors = edit_distance(normalized_gt, normalized_hyp)
        ref_chars = len(normalized_gt)
        cer = errors / ref_chars if ref_chars else 0.0 if not normalized_hyp else 1.0

        total_errors += errors
        total_ref_chars += ref_chars
        records.append(
            {
                "id": gt_item["id"],
                "audio_stem": gt_item["audio_stem"],
                "gt": gt,
                "hyp": hyp,
                "cer": cer,
                "errors": errors,
                "ref_chars": ref_chars,
                "num_segments": len(segments),
                "segment_indices": [index for index, _, _ in segments],
            }
        )

    for gt_item in groundtruth.values():
        identity = id(gt_item)
        if identity in seen_items:
            continue
        seen_items.add(identity)
        gt = gt_item["gt"]
        normalized_gt = normalize_for_cer(gt, keep_spaces=keep_spaces)
        errors = len(normalized_gt)
        ref_chars = len(normalized_gt)
        cer = 1.0 if ref_chars else 0.0
        total_errors += errors
        total_ref_chars += ref_chars
        records.append(
            {
                "id": gt_item["id"],
                "audio_stem": gt_item["audio_stem"],
                "gt": gt,
                "hyp": "",
                "cer": cer,
                "errors": errors,
                "ref_chars": ref_chars,
                "num_segments": 0,
                "missing_hyp": True,
            }
        )

    summary = {
        "num_samples": len(records),
        "total_errors": total_errors,
        "total_ref_chars": total_ref_chars,
        "overall_cer": total_errors / total_ref_chars if total_ref_chars else 0.0,
    }
    return records, summary


def main() -> None:
    args = parse_args()
    if not args.groundtruth_jsonl.is_file():
        raise FileNotFoundError(f"Groundtruth JSONL does not exist: {args.groundtruth_jsonl}")
    if not args.hyp_jsonl.is_file():
        raise FileNotFoundError(f"Hyp JSONL does not exist: {args.hyp_jsonl}")

    groundtruth = load_groundtruth(args.groundtruth_jsonl)
    grouped_hyps = load_segment_hypotheses(args.hyp_jsonl, audio_field=args.audio_field, hyp_field=args.hyp_field)
    records, summary = build_output_records(groundtruth, grouped_hyps, keep_spaces=args.keep_spaces)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Samples: {summary['num_samples']}")
    print(f"Total errors: {summary['total_errors']}")
    print(f"Total reference chars: {summary['total_ref_chars']}")
    print(f"Overall CER: {summary['overall_cer']:.6f}")
    print(f"Output written to: {args.out_jsonl}")


if __name__ == "__main__":
    main()
