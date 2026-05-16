#!/usr/bin/env python3
"""
Character-level ROVER for fusing three ASR hypotheses.

The implementation is dependency-free and designed for Chinese ASR text:
- choose a center hypothesis with the smallest total edit distance;
- align every hypothesis to that center;
- merge insertions around each center character into one multi-alignment;
- vote column by column to produce the final transcript.

It can be imported as a module or used from the command line.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


GAP = "<gap>"
SPACE_RE = re.compile(r"\s+")


@dataclass
class RoverResult:
    text: str
    accepted: bool
    disagreement_rate: float
    gap_rate: float
    alignment_length: int
    center_index: int
    aligned: List[List[str]]


def normalize_text(text: Optional[str], remove_spaces: bool = True) -> str:
    """Normalize an ASR transcript before character alignment."""
    if text is None:
        return ""
    text = str(text).strip()
    if remove_spaces:
        text = SPACE_RE.sub("", text)
    return text


def edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance with O(min(m, n)) memory."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ca != cb),
            )
        previous = current
    return previous[-1]


def align_pair(reference: str, hypothesis: str) -> Tuple[List[str], List[str]]:
    """
    Align two strings and return two equal-length character lists.

    GAP is used internally instead of '-' so real hyphen characters remain valid text.
    Tie-breaking prefers diagonal moves, then deletion, then insertion, which gives
    stable alignments around repeated characters.
    """
    m, n = len(reference), len(hypothesis)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        ref_char = reference[i - 1]
        for j in range(1, n + 1):
            hyp_char = hypothesis[j - 1]
            dp[i][j] = min(
                dp[i - 1][j - 1] + (ref_char != hyp_char),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    ref_aligned: List[str] = []
    hyp_aligned: List[str] = []
    i, j = m, n

    while i > 0 or j > 0:
        if i > 0 and j > 0:
            subst_cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + subst_cost:
                ref_aligned.append(reference[i - 1])
                hyp_aligned.append(hypothesis[j - 1])
                i -= 1
                j -= 1
                continue

        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ref_aligned.append(reference[i - 1])
            hyp_aligned.append(GAP)
            i -= 1
            continue

        ref_aligned.append(GAP)
        hyp_aligned.append(hypothesis[j - 1])
        j -= 1

    ref_aligned.reverse()
    hyp_aligned.reverse()
    return ref_aligned, hyp_aligned


def choose_center(hypotheses: Sequence[str]) -> int:
    """Choose the hypothesis with the smallest total distance to all others."""
    if not hypotheses:
        raise ValueError("At least one hypothesis is required.")

    scores = []
    for i, hyp in enumerate(hypotheses):
        score = 0
        for j, other in enumerate(hypotheses):
            if i != j:
                score += edit_distance(hyp, other)
        scores.append((score, i))
    return min(scores)[1]


def _split_by_reference_slots(
    center: str,
    ref_aligned: Sequence[str],
    hyp_aligned: Sequence[str],
) -> Tuple[List[List[str]], List[str]]:
    """
    Convert a pairwise alignment to insertion slots and center-character columns.

    slots[k] stores hypothesis characters inserted before center[k].
    slots[len(center)] stores characters inserted after the final center character.
    center_values[k] stores the hypothesis value aligned to center[k], or GAP.
    """
    slots = [[] for _ in range(len(center) + 1)]
    center_values = [GAP for _ in center]
    center_pos = 0

    for ref_char, hyp_char in zip(ref_aligned, hyp_aligned):
        if ref_char == GAP:
            slots[center_pos].append(hyp_char)
            continue

        if center_pos >= len(center) or ref_char != center[center_pos]:
            raise ValueError("Pairwise alignment is inconsistent with the center text.")

        center_values[center_pos] = hyp_char
        center_pos += 1

    if center_pos != len(center):
        raise ValueError("Pairwise alignment did not cover the full center text.")

    return slots, center_values


def _pad_slot_sequences(slot_sequences: Sequence[Sequence[str]]) -> List[List[str]]:
    """Fallback slot alignment: preserve each sequence order and right-pad gaps."""
    max_length = max((len(sequence) for sequence in slot_sequences), default=0)
    return [
        list(sequence) + [GAP] * (max_length - len(sequence))
        for sequence in slot_sequences
    ]


def _align_slot_sequences(slot_sequences: Sequence[Sequence[str]]) -> List[List[str]]:
    """
    Locally align the inserted text inside one center slot.

    A global center-star alignment tells us that all these characters live between
    the same two center characters. If a slot contains long insertions from more
    than one model, a second local alignment lets shared substrings vote in the
    same columns instead of being compared by raw offset.
    """
    if not slot_sequences:
        return []
    if max((len(sequence) for sequence in slot_sequences), default=0) <= 1:
        return _pad_slot_sequences(slot_sequences)

    slot_texts = ["".join(sequence) for sequence in slot_sequences]
    non_empty_count = sum(bool(text) for text in slot_texts)
    if non_empty_count <= 1:
        return _pad_slot_sequences(slot_sequences)

    center_index = choose_center(slot_texts)
    center = slot_texts[center_index]

    # If the chosen center is empty, there is no useful local backbone. This can
    # happen when most systems have no insertion in the slot.
    if not center:
        return _pad_slot_sequences(slot_sequences)

    per_hyp_slots: List[List[List[str]]] = []
    per_hyp_center_values: List[List[str]] = []
    max_slot_lengths = [0] * (len(center) + 1)

    for hyp_index, hyp in enumerate(slot_texts):
        if hyp_index == center_index:
            slots = [[] for _ in range(len(center) + 1)]
            center_values = list(center)
        else:
            ref_aligned, hyp_aligned = align_pair(center, hyp)
            slots, center_values = _split_by_reference_slots(center, ref_aligned, hyp_aligned)

        per_hyp_slots.append(slots)
        per_hyp_center_values.append(center_values)
        for nested_slot_index, nested_slot in enumerate(slots):
            max_slot_lengths[nested_slot_index] = max(
                max_slot_lengths[nested_slot_index],
                len(nested_slot),
            )

    aligned = [[] for _ in slot_sequences]
    for nested_slot_index in range(len(center) + 1):
        nested_slot_width = max_slot_lengths[nested_slot_index]
        for hyp_index in range(len(slot_sequences)):
            nested_slot = per_hyp_slots[hyp_index][nested_slot_index]
            aligned[hyp_index].extend(nested_slot)
            aligned[hyp_index].extend([GAP] * (nested_slot_width - len(nested_slot)))

        if nested_slot_index < len(center):
            for hyp_index in range(len(slot_sequences)):
                aligned[hyp_index].append(per_hyp_center_values[hyp_index][nested_slot_index])

    return aligned


def align_multiple(hypotheses: Sequence[str], center_index: Optional[int] = None) -> Tuple[List[List[str]], int]:
    """
    Align multiple hypotheses with a center-star strategy.

    Returns one equal-length aligned sequence per input hypothesis.
    """
    if len(hypotheses) < 1:
        raise ValueError("At least one hypothesis is required.")

    if center_index is None:
        center_index = choose_center(hypotheses)
    center = hypotheses[center_index]

    per_hyp_slots: List[List[List[str]]] = []
    per_hyp_center_values: List[List[str]] = []

    for hyp_index, hyp in enumerate(hypotheses):
        if hyp_index == center_index:
            slots = [[] for _ in range(len(center) + 1)]
            center_values = list(center)
        else:
            ref_aligned, hyp_aligned = align_pair(center, hyp)
            slots, center_values = _split_by_reference_slots(center, ref_aligned, hyp_aligned)

        per_hyp_slots.append(slots)
        per_hyp_center_values.append(center_values)

    aligned = [[] for _ in hypotheses]
    for slot_index in range(len(center) + 1):
        slot_alignment = _align_slot_sequences([
            per_hyp_slots[hyp_index][slot_index]
            for hyp_index in range(len(hypotheses))
        ])
        for hyp_index, aligned_slot in enumerate(slot_alignment):
            aligned[hyp_index].extend(aligned_slot)

        if slot_index < len(center):
            for hyp_index in range(len(hypotheses)):
                aligned[hyp_index].append(per_hyp_center_values[hyp_index][slot_index])

    lengths = {len(row) for row in aligned}
    if len(lengths) != 1:
        raise RuntimeError(f"Internal alignment error: unequal lengths {sorted(lengths)}")

    return aligned, center_index


def vote_column(
    column: Sequence[str],
    weights: Optional[Sequence[float]] = None,
    tie_break_order: Optional[Sequence[int]] = None,
    keep_gap_on_tie: bool = False,
) -> Tuple[str, bool]:
    """
    Vote one aligned column.

    Returns (chosen_character, all_non_gap_votes_disagree).
    """
    if weights is None:
        weights = [1.0] * len(column)
    if tie_break_order is None:
        tie_break_order = list(range(len(column)))

    scores: Dict[str, float] = {}
    non_gap_chars = []
    for char, weight in zip(column, weights):
        scores[char] = scores.get(char, 0.0) + float(weight)
        if char != GAP:
            non_gap_chars.append(char)

    best_score = max(scores.values())
    candidates = {char for char, score in scores.items() if score == best_score}

    chosen = None
    for index in tie_break_order:
        char = column[index]
        if char in candidates and (keep_gap_on_tie or char != GAP):
            chosen = char
            break

    if chosen is None:
        chosen = GAP

    disagree = len(non_gap_chars) >= 2 and Counter(non_gap_chars).most_common(1)[0][1] == 1
    return chosen, disagree


def rover(
    hypotheses: Sequence[str],
    *,
    weights: Optional[Sequence[float]] = None,
    tie_break_order: Optional[Sequence[int]] = None,
    remove_spaces: bool = True,
    max_disagreement_rate: float = 0.30,
    max_gap_rate: float = 0.60,
    min_alignment_length: int = 1,
) -> RoverResult:
    """
    Fuse ASR hypotheses into one transcript.

    max_disagreement_rate and max_gap_rate only control the accepted flag. The fused
    text is still returned so downstream users can decide whether to keep it.
    """
    normalized = [normalize_text(text, remove_spaces=remove_spaces) for text in hypotheses]
    if not normalized:
        raise ValueError("At least one ASR result is required.")
    if weights is not None and len(weights) != len(normalized):
        raise ValueError("weights must have the same length as hypotheses.")
    if tie_break_order is not None and sorted(tie_break_order) != list(range(len(normalized))):
        raise ValueError("tie_break_order must be a permutation of hypothesis indexes.")

    aligned, center_index = align_multiple(normalized)
    alignment_length = len(aligned[0]) if aligned else 0

    output_chars: List[str] = []
    disagreement_count = 0
    gap_wins = 0

    for column in zip(*aligned):
        chosen, disagree = vote_column(
            column,
            weights=weights,
            tie_break_order=tie_break_order,
        )
        if disagree:
            disagreement_count += 1
        if chosen == GAP:
            gap_wins += 1
        else:
            output_chars.append(chosen)

    denominator = max(alignment_length, 1)
    disagreement_rate = disagreement_count / denominator
    gap_rate = gap_wins / denominator
    accepted = (
        alignment_length >= min_alignment_length
        and disagreement_rate <= max_disagreement_rate
        and gap_rate <= max_gap_rate
    )

    return RoverResult(
        text="".join(output_chars),
        accepted=accepted,
        disagreement_rate=disagreement_rate,
        gap_rate=gap_rate,
        alignment_length=alignment_length,
        center_index=center_index,
        aligned=aligned,
    )


def rover_three(
    qwen3_asr: str,
    firered_asr: str,
    transducer: str,
    *,
    weights: Optional[Sequence[float]] = None,
    prefer: str = "transducer,qwen3,firered",
    **kwargs,
) -> RoverResult:
    """
    Convenience wrapper for the three models in this project.

    prefer controls tie-breaking only. Valid names: qwen3, firered, transducer.
    """
    model_order = ["qwen3", "firered", "transducer"]
    name_to_index = {name: index for index, name in enumerate(model_order)}
    tie_break_order = [name_to_index[name.strip()] for name in prefer.split(",") if name.strip()]
    if sorted(tie_break_order) != [0, 1, 2]:
        raise ValueError("prefer must contain qwen3,firered,transducer exactly once.")

    return rover(
        [qwen3_asr, firered_asr, transducer],
        weights=weights,
        tie_break_order=tie_break_order,
        **kwargs,
    )


def _read_records(path: Path, fmt: str) -> Iterable[dict]:
    if fmt == "jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
        return

    delimiter = "," if fmt == "csv" else "\t"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def _write_records(path: Path, fmt: str, records: Sequence[dict], fieldnames: Sequence[str]) -> None:
    if fmt == "jsonl":
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return

    delimiter = "," if fmt == "csv" else "\t"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(records)


def fuse_file(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_path = Path(args.output)
    input_fmt = args.input_format or input_path.suffix.lstrip(".").lower()
    output_fmt = args.output_format or output_path.suffix.lstrip(".").lower()

    if input_fmt not in {"jsonl", "csv", "tsv"}:
        raise ValueError("input format must be jsonl, csv, or tsv.")
    if output_fmt not in {"jsonl", "csv", "tsv"}:
        raise ValueError("output format must be jsonl, csv, or tsv.")

    weights = [float(value) for value in args.weights.split(",")] if args.weights else None
    output_records = []
    seen_fields = []

    for record in _read_records(input_path, input_fmt):
        for key in record:
            if key not in seen_fields:
                seen_fields.append(key)

        result = rover_three(
            record.get(args.qwen3_col, ""),
            record.get(args.firered_col, ""),
            record.get(args.transducer_col, ""),
            weights=weights,
            prefer=args.prefer,
            remove_spaces=not args.keep_spaces,
            max_disagreement_rate=args.max_disagreement_rate,
            max_gap_rate=args.max_gap_rate,
        )
        row = dict(record)
        row[args.output_col] = result.text
        row["rover_accepted"] = result.accepted
        row["rover_disagreement_rate"] = round(result.disagreement_rate, 6)
        row["rover_gap_rate"] = round(result.gap_rate, 6)
        row["rover_alignment_length"] = result.alignment_length
        row["rover_center_model"] = ["qwen3", "firered", "transducer"][result.center_index]
        output_records.append(row)

    extra_fields = [
        args.output_col,
        "rover_accepted",
        "rover_disagreement_rate",
        "rover_gap_rate",
        "rover_alignment_length",
        "rover_center_model",
    ]
    fieldnames = seen_fields + [field for field in extra_fields if field not in seen_fields]
    _write_records(output_path, output_fmt, output_records, fieldnames)


def print_alignment(result: RoverResult, labels: Sequence[str]) -> None:
    for label, aligned in zip(labels, result.aligned):
        visible = "".join("-" if char == GAP else char for char in aligned)
        print(f"{label:>10}: {visible}")
    print(f"{'ROVER':>10}: {result.text}")
    print(
        "accepted={accepted} disagreement_rate={dis:.4f} gap_rate={gap:.4f} center={center}".format(
            accepted=result.accepted,
            dis=result.disagreement_rate,
            gap=result.gap_rate,
            center=labels[result.center_index],
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fuse three ASR results with character-level ROVER.")
    subparsers = parser.add_subparsers(dest="command")

    single = subparsers.add_parser("single", help="Fuse one triplet from command-line strings.")
    single.add_argument("--qwen3", required=True, help="Qwen3-ASR transcript.")
    single.add_argument("--firered", required=True, help="FireRedASR transcript.")
    single.add_argument("--transducer", required=True, help="Transducer transcript.")
    single.add_argument("--weights", help="Comma-separated model weights, for example 1,1,1.2.")
    single.add_argument("--prefer", default="transducer,qwen3,firered", help="Tie-break order.")
    single.add_argument("--keep-spaces", action="store_true", help="Keep whitespace during alignment.")
    single.add_argument("--debug", action="store_true", help="Print aligned sequences.")

    batch = subparsers.add_parser("file", help="Fuse records in jsonl/csv/tsv.")
    batch.add_argument("-i", "--input", required=True, help="Input jsonl/csv/tsv file.")
    batch.add_argument("-o", "--output", required=True, help="Output jsonl/csv/tsv file.")
    batch.add_argument("--input-format", choices=["jsonl", "csv", "tsv"])
    batch.add_argument("--output-format", choices=["jsonl", "csv", "tsv"])
    batch.add_argument("--qwen3-col", default="qwen3", help="Column/key for Qwen3-ASR result.")
    batch.add_argument("--firered-col", default="firered", help="Column/key for FireRedASR result.")
    batch.add_argument("--transducer-col", default="transducer", help="Column/key for Transducer result.")
    batch.add_argument("--output-col", default="rover_text", help="Output column/key for fused text.")
    batch.add_argument("--weights", help="Comma-separated model weights, for example 1,1,1.2.")
    batch.add_argument("--prefer", default="transducer,qwen3,firered", help="Tie-break order.")
    batch.add_argument("--keep-spaces", action="store_true", help="Keep whitespace during alignment.")
    batch.add_argument("--max-disagreement-rate", type=float, default=0.30)
    batch.add_argument("--max-gap-rate", type=float, default=0.60)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "single":
        weights = [float(value) for value in args.weights.split(",")] if args.weights else None
        result = rover_three(
            args.qwen3,
            args.firered,
            args.transducer,
            weights=weights,
            prefer=args.prefer,
            remove_spaces=not args.keep_spaces,
        )
        if args.debug:
            print_alignment(result, ["qwen3", "firered", "transducer"])
        else:
            print(result.text)
        return

    if args.command == "file":
        fuse_file(args)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
