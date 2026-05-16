#!/usr/bin/env python3
"""
ASR transcript fusion pipeline.

This module fuses multiple ASR hypotheses at character level with a small
dependency-free confusion-network style pipeline:

1. Normalize text consistently.
2. Select the most central hypothesis as the alignment backbone.
3. Align every model output to that backbone.
4. Build aligned voting columns, including insertion slots.
5. Vote with configurable model weights and tie-break order.
6. Emit fused text plus quality metrics for downstream filtering.

Expected batch input fields by default:
  id, qwen3, firered, transducer

Example:
  python3 transcribe.py single --qwen3 "我今天去北京" --firered "我今天去了北京" --transducer "我今天去北京" --debug
  python3 transcribe.py batch -i input.jsonl -o output.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


GAP = "\0"
DEFAULT_MODELS = ("qwen3", "firered", "transducer")
DEFAULT_PREFER = ("transducer", "qwen3", "firered")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class FusionConfig:
    models: Tuple[str, ...] = DEFAULT_MODELS
    prefer: Tuple[str, ...] = DEFAULT_PREFER
    weights: Tuple[float, ...] = (1.0, 1.0, 1.15)
    remove_spaces: bool = True
    normalize_width: bool = True
    keep_punctuation: bool = True
    min_chars: int = 1
    max_disagreement_rate: float = 0.35
    max_deletion_vote_rate: float = 0.55
    min_mean_vote_margin: float = 0.05


@dataclass
class FusionResult:
    text: str
    accepted: bool
    center_model: str
    alignment_length: int
    disagreement_rate: float
    deletion_vote_rate: float
    mean_vote_margin: float
    changed_from_center: bool


@dataclass
class TranscriptRecord:
    sample_id: str
    hypotheses: Dict[str, str]


def normalize_text(
    text: object,
    *,
    remove_spaces: bool = True,
    normalize_width: bool = True,
    keep_punctuation: bool = True,
) -> str:
    """Normalize ASR text before character-level alignment."""
    value = "" if text is None else str(text)
    if normalize_width:
        value = unicodedata.normalize("NFKC", value)
    value = value.strip()
    if remove_spaces:
        value = WHITESPACE_RE.sub("", value)
    if not keep_punctuation:
        value = "".join(ch for ch in value if not unicodedata.category(ch).startswith("P"))
    return value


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


def align_pair(reference: str, hypothesis: str) -> Tuple[List[str], List[str]]:
    """
    Align hypothesis to reference with standard dynamic programming.

    Tie-breaking is diagonal, deletion, insertion. This tends to keep repeated
    Chinese characters more stable than choosing insertion/deletion first.
    """
    rows, cols = len(reference), len(hypothesis)
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]

    for i in range(1, rows + 1):
        dp[i][0] = i
    for j in range(1, cols + 1):
        dp[0][j] = j

    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            dp[i][j] = min(
                dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    aligned_ref: List[str] = []
    aligned_hyp: List[str] = []
    i, j = rows, cols
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                aligned_ref.append(reference[i - 1])
                aligned_hyp.append(hypothesis[j - 1])
                i -= 1
                j -= 1
                continue

        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned_ref.append(reference[i - 1])
            aligned_hyp.append(GAP)
            i -= 1
            continue

        aligned_ref.append(GAP)
        aligned_hyp.append(hypothesis[j - 1])
        j -= 1

    aligned_ref.reverse()
    aligned_hyp.reverse()
    return aligned_ref, aligned_hyp


def select_center(hypotheses: Sequence[str]) -> int:
    """Pick the hypothesis with the smallest total distance to all others."""
    scores = []
    for index, text in enumerate(hypotheses):
        score = sum(edit_distance(text, other) for other_index, other in enumerate(hypotheses) if other_index != index)
        scores.append((score, index))
    return min(scores)[1]


def _alignment_to_slots(
    center: str,
    aligned_center: Sequence[str],
    aligned_hypothesis: Sequence[str],
) -> Tuple[List[List[str]], List[str]]:
    """
    Represent a pairwise alignment as insertion slots around center characters.

    slots[0] are insertions before center[0], slots[k] before center[k], and
    slots[len(center)] after the last center character.
    """
    slots = [[] for _ in range(len(center) + 1)]
    center_columns = [GAP for _ in center]
    center_pos = 0

    for center_char, hyp_char in zip(aligned_center, aligned_hypothesis):
        if center_char == GAP:
            slots[center_pos].append(hyp_char)
            continue

        if center_pos >= len(center) or center[center_pos] != center_char:
            raise RuntimeError("Pairwise alignment cannot be projected to center slots.")

        center_columns[center_pos] = hyp_char
        center_pos += 1

    if center_pos != len(center):
        raise RuntimeError("Pairwise alignment ended before center was fully consumed.")

    return slots, center_columns


def build_alignment(hypotheses: Sequence[str]) -> Tuple[List[List[str]], int]:
    """
    Build a center-star multi-alignment.

    This is a practical compromise for ASR fusion: much more stable than
    progressively aligning already-gapped strings, while still simple and fast.
    """
    if not hypotheses:
        raise ValueError("No ASR hypotheses were provided.")

    center_index = select_center(hypotheses)
    center = hypotheses[center_index]

    per_model_slots: List[List[List[str]]] = []
    per_model_center_columns: List[List[str]] = []
    max_slot_widths = [0] * (len(center) + 1)

    for index, text in enumerate(hypotheses):
        if index == center_index:
            slots = [[] for _ in range(len(center) + 1)]
            center_columns = list(center)
        else:
            aligned_center, aligned_hyp = align_pair(center, text)
            slots, center_columns = _alignment_to_slots(center, aligned_center, aligned_hyp)

        per_model_slots.append(slots)
        per_model_center_columns.append(center_columns)
        for slot_index, slot in enumerate(slots):
            max_slot_widths[slot_index] = max(max_slot_widths[slot_index], len(slot))

    aligned = [[] for _ in hypotheses]
    for slot_index, slot_width in enumerate(max_slot_widths):
        for model_index, slots in enumerate(per_model_slots):
            slot = slots[slot_index]
            aligned[model_index].extend(slot)
            aligned[model_index].extend([GAP] * (slot_width - len(slot)))

        if slot_index < len(center):
            for model_index, center_columns in enumerate(per_model_center_columns):
                aligned[model_index].append(center_columns[slot_index])

    if len({len(row) for row in aligned}) != 1:
        raise RuntimeError("Internal error: alignment rows have different lengths.")

    return aligned, center_index


def _tie_break_order(models: Sequence[str], prefer: Sequence[str]) -> List[int]:
    model_to_index = {model: index for index, model in enumerate(models)}
    missing = set(models) - set(prefer)
    unknown = set(prefer) - set(models)
    if missing or unknown:
        raise ValueError(f"prefer must contain exactly these models: {', '.join(models)}")
    return [model_to_index[model] for model in prefer]


def vote_alignment(
    aligned: Sequence[Sequence[str]],
    *,
    weights: Sequence[float],
    tie_order: Sequence[int],
) -> Tuple[str, float, float, float]:
    """Vote every aligned column and return text plus quality metrics."""
    if not aligned:
        return "", 1.0, 1.0, 0.0

    output: List[str] = []
    disagreement_columns = 0
    deletion_wins = 0
    margins: List[float] = []
    alignment_length = len(aligned[0])

    for column in zip(*aligned):
        scores: Dict[str, float] = {}
        non_gap = []
        for char, weight in zip(column, weights):
            scores[char] = scores.get(char, 0.0) + weight
            if char != GAP:
                non_gap.append(char)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_score = ranked[0][1]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        candidates = {char for char, score in scores.items() if score == best_score}

        chosen = None
        for model_index in tie_order:
            char = column[model_index]
            if char in candidates and char != GAP:
                chosen = char
                break
        if chosen is None:
            chosen = GAP

        if len(non_gap) >= 2 and Counter(non_gap).most_common(1)[0][1] == 1:
            disagreement_columns += 1
        if chosen == GAP:
            deletion_wins += 1
        else:
            output.append(chosen)

        total_weight = sum(weights)
        margins.append((best_score - second_score) / total_weight if total_weight else 0.0)

    disagreement_rate = disagreement_columns / max(alignment_length, 1)
    deletion_vote_rate = deletion_wins / max(alignment_length, 1)
    mean_vote_margin = sum(margins) / max(len(margins), 1)
    return "".join(output), disagreement_rate, deletion_vote_rate, mean_vote_margin


def fuse_hypotheses(hypotheses_by_model: Dict[str, str], config: FusionConfig = FusionConfig()) -> FusionResult:
    """Run the full fusion pipeline for one sample."""
    models = config.models
    if len(config.weights) != len(models):
        raise ValueError("config.weights must have the same length as config.models.")

    normalized = [
        normalize_text(
            hypotheses_by_model.get(model, ""),
            remove_spaces=config.remove_spaces,
            normalize_width=config.normalize_width,
            keep_punctuation=config.keep_punctuation,
        )
        for model in models
    ]

    aligned, center_index = build_alignment(normalized)
    tie_order = _tie_break_order(models, config.prefer)
    text, disagreement_rate, deletion_vote_rate, mean_vote_margin = vote_alignment(
        aligned,
        weights=config.weights,
        tie_order=tie_order,
    )

    accepted = (
        len(text) >= config.min_chars
        and disagreement_rate <= config.max_disagreement_rate
        and deletion_vote_rate <= config.max_deletion_vote_rate
        and mean_vote_margin >= config.min_mean_vote_margin
    )

    return FusionResult(
        text=text,
        accepted=accepted,
        center_model=models[center_index],
        alignment_length=len(aligned[0]) if aligned else 0,
        disagreement_rate=round(disagreement_rate, 6),
        deletion_vote_rate=round(deletion_vote_rate, 6),
        mean_vote_margin=round(mean_vote_margin, 6),
        changed_from_center=text != normalized[center_index],
    )


def read_table(path: Path, fmt: Optional[str] = None) -> Iterable[dict]:
    file_format = fmt or path.suffix.lstrip(".").lower()
    if file_format == "jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_number}: {exc}") from exc
        return

    if file_format not in {"csv", "tsv"}:
        raise ValueError("Input format must be jsonl, csv, or tsv.")

    delimiter = "," if file_format == "csv" else "\t"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def write_table(path: Path, rows: Sequence[dict], fieldnames: Sequence[str], fmt: Optional[str] = None) -> None:
    file_format = fmt or path.suffix.lstrip(".").lower()
    if file_format == "jsonl":
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return

    if file_format not in {"csv", "tsv"}:
        raise ValueError("Output format must be jsonl, csv, or tsv.")

    delimiter = "," if file_format == "csv" else "\t"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def parse_config(args: argparse.Namespace) -> FusionConfig:
    models = tuple(item.strip() for item in args.models.split(",") if item.strip())
    prefer = tuple(item.strip() for item in args.prefer.split(",") if item.strip())
    weights = tuple(float(item.strip()) for item in args.weights.split(",") if item.strip())
    return FusionConfig(
        models=models,
        prefer=prefer,
        weights=weights,
        remove_spaces=not args.keep_spaces,
        normalize_width=not args.no_width_normalize,
        keep_punctuation=not args.drop_punctuation,
        max_disagreement_rate=args.max_disagreement_rate,
        max_deletion_vote_rate=args.max_deletion_vote_rate,
        min_mean_vote_margin=args.min_mean_vote_margin,
    )


def run_single(args: argparse.Namespace) -> None:
    config = parse_config(args)
    hypotheses = {
        "qwen3": args.qwen3,
        "firered": args.firered,
        "transducer": args.transducer,
    }
    result = fuse_hypotheses(hypotheses, config)
    print(result.text)
    if args.debug:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


def run_batch(args: argparse.Namespace) -> None:
    config = parse_config(args)
    rows = []
    fieldnames = []
    result_fields = [
        args.output_col,
        "fusion_accepted",
        "fusion_center_model",
        "fusion_alignment_length",
        "fusion_disagreement_rate",
        "fusion_deletion_vote_rate",
        "fusion_mean_vote_margin",
        "fusion_changed_from_center",
    ]

    for row in read_table(Path(args.input), args.input_format):
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

        result = fuse_hypotheses({model: row.get(model, "") for model in config.models}, config)
        output_row = dict(row)
        output_row[args.output_col] = result.text
        output_row["fusion_accepted"] = result.accepted
        output_row["fusion_center_model"] = result.center_model
        output_row["fusion_alignment_length"] = result.alignment_length
        output_row["fusion_disagreement_rate"] = result.disagreement_rate
        output_row["fusion_deletion_vote_rate"] = result.deletion_vote_rate
        output_row["fusion_mean_vote_margin"] = result.mean_vote_margin
        output_row["fusion_changed_from_center"] = result.changed_from_center
        rows.append(output_row)

    for field in result_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    write_table(Path(args.output), rows, fieldnames, args.output_format)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", default="qwen3,firered,transducer", help="Comma-separated model field names.")
    parser.add_argument("--prefer", default="transducer,qwen3,firered", help="Tie-break order.")
    parser.add_argument("--weights", default="1,1,1.15", help="Comma-separated model weights.")
    parser.add_argument("--keep-spaces", action="store_true", help="Keep whitespace in transcripts.")
    parser.add_argument("--no-width-normalize", action="store_true", help="Disable NFKC width normalization.")
    parser.add_argument("--drop-punctuation", action="store_true", help="Drop punctuation before alignment.")
    parser.add_argument("--max-disagreement-rate", type=float, default=0.35)
    parser.add_argument("--max-deletion-vote-rate", type=float, default=0.55)
    parser.add_argument("--min-mean-vote-margin", type=float, default=0.05)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fuse ASR transcripts with character-level voting.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    single = subparsers.add_parser("single", help="Fuse one sample.")
    single.add_argument("--qwen3", required=True)
    single.add_argument("--firered", required=True)
    single.add_argument("--transducer", required=True)
    single.add_argument("--debug", action="store_true")
    add_common_args(single)
    single.set_defaults(func=run_single)

    batch = subparsers.add_parser("batch", help="Fuse jsonl/csv/tsv records.")
    batch.add_argument("-i", "--input", required=True)
    batch.add_argument("-o", "--output", required=True)
    batch.add_argument("--input-format", choices=["jsonl", "csv", "tsv"])
    batch.add_argument("--output-format", choices=["jsonl", "csv", "tsv"])
    batch.add_argument("--output-col", default="fused_text")
    add_common_args(batch)
    batch.set_defaults(func=run_batch)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
