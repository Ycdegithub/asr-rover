#!/usr/bin/env python3
"""
Decode long icefall/Lhotse JSONL audio with FireRedASR by fixed-length chunks.

The script supports both FireRedASR-AED and FireRedASR2S backends. Each input
JSONL row is kept intact, and the concatenated recognition result is written to
the hpy field by default. After decoding, it prints the overall dataset CER.

Examples:
  python3 decode_firered_chunked.py \
    --groundtruth-jsonl /path/to/groundtruth.jsonl \
    --model-path /path/to/FireRedASR-AED-L \
    --model-family fireredasr-aed \
    --out-jsonl /path/to/out.jsonl \
    --chunk-seconds 30

  python3 decode_firered_chunked.py \
    --groundtruth-jsonl /path/to/groundtruth.jsonl \
    --model-path /path/to/FireRedASR2S-AED-L \
    --model-family fireredasr2-aed \
    --out-jsonl /path/to/out.jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
import string
import tempfile
import unicodedata
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf


MODEL_FAMILY_ALIASES = {
    "aed": "fireredasr-aed",
    "fireredasr-aed": "fireredasr-aed",
    "fireredasr_aed": "fireredasr-aed",
    "asr2s": "fireredasr2-aed",
    "fireredasr2s": "fireredasr2-aed",
    "fireredasr2-aed": "fireredasr2-aed",
    "fireredasr2_aed": "fireredasr2-aed",
    "fireredasr2-llm": "fireredasr2-llm",
    "fireredasr2_llm": "fireredasr2-llm",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunk long recordings, decode with FireRedASR, write hpy, and print overall CER."
    )
    parser.add_argument("--groundtruth-jsonl", required=True, type=Path, help="Input icefall/Lhotse JSONL.")
    parser.add_argument("--model-path", required=True, type=Path, help="FireRedASR model directory.")
    parser.add_argument(
        "--model-family",
        required=True,
        choices=sorted(MODEL_FAMILY_ALIASES),
        help="Backend to use: fireredasr-aed, fireredasr2-aed, or fireredasr2-llm.",
    )
    parser.add_argument("--out-jsonl", required=True, type=Path, help="Output JSONL path.")
    parser.add_argument("--chunk-seconds", default=30.0, type=float, help="Chunk length in seconds. Default: 30.")
    parser.add_argument("--output-field", default="hpy", help='Output hypothesis field name. Default: "hpy".')
    parser.add_argument("--keep-spaces", action="store_true", help="Keep whitespace when computing CER.")
    parser.add_argument("--use-gpu", default=1, type=int, help="FireRedASR-AED use_gpu flag. Default: 1.")
    parser.add_argument("--beam-size", default=3, type=int, help="FireRedASR beam size. Default: 3.")
    parser.add_argument("--nbest", default=1, type=int, help="Number of hypotheses to request. Default: 1.")
    parser.add_argument(
        "--decode-max-len",
        default=0,
        type=int,
        help="FireRedASR-AED decode_max_len. 0 means use backend default.",
    )
    parser.add_argument(
        "--asr2-decode-max-len",
        default=0,
        type=int,
        help="FireRedASR2S decode_max_len. 0 means use backend default.",
    )
    parser.add_argument(
        "--tmp-dir",
        default=None,
        type=Path,
        help="Optional directory for temporary chunk wavs. Defaults to system temp.",
    )
    parser.add_argument(
        "--save-segments",
        action="store_true",
        help="Also save per-chunk texts and timings in firered_asr_segments.",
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


def get_audio_path(record: dict) -> Path:
    recording = record.get("recording") or {}
    sources = recording.get("sources") or []
    if not sources:
        raise ValueError(f"Record has no recording.sources: {record.get('id', '<no-id>')}")
    source = sources[0].get("source") if isinstance(sources[0], dict) else None
    if not source:
        raise ValueError(f"Record has empty recording.sources[0].source: {record.get('id', '<no-id>')}")
    return Path(str(source))


def get_gt_text(record: dict) -> str:
    supervisions = record.get("supervisions") or []
    if isinstance(supervisions, list) and supervisions:
        return "".join(str(item.get("text", "")) for item in supervisions if isinstance(item, dict))
    return str(record.get("gt", record.get("text", "")))


def read_audio_mono(path: Path, channel: int) -> Tuple[np.ndarray, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if channel >= audio.shape[1]:
        raise ValueError(f"Requested channel {channel}, but {path} has only {audio.shape[1]} channel(s).")
    return np.ascontiguousarray(audio[:, channel]), int(sample_rate)


def apply_cut_range(audio: np.ndarray, sample_rate: int, start: float, duration: Optional[float]) -> np.ndarray:
    start_sample = max(0, int(round(start * sample_rate)))
    if duration is None:
        return np.ascontiguousarray(audio[start_sample:])
    end_sample = start_sample + max(0, int(round(duration * sample_rate)))
    return np.ascontiguousarray(audio[start_sample:end_sample])


def split_audio(audio: np.ndarray, sample_rate: int, chunk_seconds: float) -> List[np.ndarray]:
    if chunk_seconds <= 0:
        raise ValueError("--chunk-seconds must be > 0.")
    chunk_samples = int(round(chunk_seconds * sample_rate))
    if chunk_samples <= 0:
        raise ValueError("--chunk-seconds is too small for the audio sample rate.")
    return [np.ascontiguousarray(audio[start : start + chunk_samples]) for start in range(0, len(audio), chunk_samples)]


def normalize_for_cer(text: object, *, keep_spaces: bool) -> str:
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


def compute_errors(gt: str, hyp: str, *, keep_spaces: bool) -> Tuple[int, int]:
    norm_gt = normalize_for_cer(gt, keep_spaces=keep_spaces)
    norm_hyp = normalize_for_cer(hyp, keep_spaces=keep_spaces)
    return edit_distance(norm_gt, norm_hyp), len(norm_gt)


def load_fireredasr_aed(model_path: Path, args: argparse.Namespace):
    try:
        from fireredasr.models.fireredasr import FireRedAsr
    except ImportError as exc:
        raise ImportError(
            "Cannot import FireRedASR-AED. Please install the original FireRedASR package "
            "and run this script from an environment where fireredasr is importable."
        ) from exc

    return FireRedAsr.from_pretrained("aed", str(model_path))


def load_fireredasr2(model_path: Path, args: argparse.Namespace, model_type: str):
    try:
        from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
    except ImportError as exc:
        raise ImportError(
            "Cannot import FireRedASR2S. Please install FireRedASR2S and run this script "
            "from an environment where fireredasr2s is importable."
        ) from exc

    if model_type == "aed":
        config = FireRedAsr2Config(
            use_gpu=bool(args.use_gpu),
            use_half=False,
            beam_size=args.beam_size,
            nbest=args.nbest,
            decode_max_len=args.asr2_decode_max_len,
            softmax_smoothing=1.25,
            aed_length_penalty=0.6,
            eos_penalty=1.0,
            return_timestamp=False,
        )
    else:
        config = FireRedAsr2Config(
            use_gpu=bool(args.use_gpu),
            decode_min_len=0,
            repetition_penalty=3.0,
            llm_length_penalty=1.0,
            temperature=1.0,
        )
    return FireRedAsr2.from_pretrained(model_type, str(model_path), config)


def load_model(args: argparse.Namespace):
    family = MODEL_FAMILY_ALIASES[args.model_family]
    if family == "fireredasr-aed":
        return family, load_fireredasr_aed(args.model_path, args)
    if family == "fireredasr2-aed":
        return family, load_fireredasr2(args.model_path, args, "aed")
    if family == "fireredasr2-llm":
        return family, load_fireredasr2(args.model_path, args, "llm")
    raise ValueError(f"Unsupported model family: {family}")


def result_to_text(result: object) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        for key in ("text", "hyp", "hpy", "transcription"):
            if key in result:
                return str(result[key])
        return str(result)
    if isinstance(result, (list, tuple)):
        if not result:
            return ""
        if len(result) == 1:
            return result_to_text(result[0])
        return result_to_text(result[0])
    return str(result)


def decode_chunk(model, family: str, chunk_path: Path, uttid: str, args: argparse.Namespace) -> str:
    if family == "fireredasr-aed":
        result = model.transcribe(
            [uttid],
            [str(chunk_path)],
            {
                "use_gpu": args.use_gpu,
                "beam_size": args.beam_size,
                "nbest": args.nbest,
                "decode_max_len": args.decode_max_len,
                "softmax_smoothing": 1.25,
                "aed_length_penalty": 0.6,
                "eos_penalty": 1.0,
            },
        )
    else:
        result = model.transcribe([uttid], [str(chunk_path)])
    return result_to_text(result)


def write_chunk_wavs(chunks: Sequence[np.ndarray], sample_rate: int, tmp_root: Path) -> List[Path]:
    paths = []
    for index, chunk in enumerate(chunks):
        chunk_path = tmp_root / f"chunk_{index:06d}.wav"
        sf.write(str(chunk_path), chunk, sample_rate)
        paths.append(chunk_path)
    return paths


def decode_record(record: dict, model, family: str, args: argparse.Namespace, tmp_parent: Optional[Path]) -> dict:
    output = dict(record)
    audio_path = get_audio_path(record)
    channel = int(record.get("channel", 0))
    audio, sample_rate = read_audio_mono(audio_path, channel)
    cut_start = float(record.get("start", 0.0) or 0.0)
    cut_duration = record.get("duration")
    cut_duration = None if cut_duration is None else float(cut_duration)
    audio = apply_cut_range(audio, sample_rate, cut_start, cut_duration)
    chunks = split_audio(audio, sample_rate, args.chunk_seconds)

    tmp_root = Path(tempfile.mkdtemp(prefix="firered_chunks_", dir=str(tmp_parent) if tmp_parent else None))
    try:
        chunk_paths = write_chunk_wavs(chunks, sample_rate, tmp_root)
        sample_id = str(record.get("id", audio_path.stem))
        segment_texts = [
            decode_chunk(model, family, chunk_path, f"{sample_id}_{index}", args)
            for index, chunk_path in enumerate(chunk_paths)
        ]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    output[args.output_field] = "".join(segment_texts)
    if args.save_segments:
        output["firered_asr_segments"] = [
            {
                "index": index,
                "start": round(index * args.chunk_seconds, 6),
                "duration": round(len(chunk) / sample_rate, 6),
                "text": text,
            }
            for index, (chunk, text) in enumerate(zip(chunks, segment_texts))
        ]
    return output


def main() -> None:
    args = parse_args()
    if not args.groundtruth_jsonl.is_file():
        raise FileNotFoundError(f"Groundtruth JSONL does not exist: {args.groundtruth_jsonl}")
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {args.model_path}")
    if args.tmp_dir is not None:
        args.tmp_dir.mkdir(parents=True, exist_ok=True)

    family, model = load_model(args)
    records = list(read_jsonl(args.groundtruth_jsonl))
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total_errors = 0
    total_ref_chars = 0
    missing_hpy = 0

    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for index, record in enumerate(records, start=1):
            sample_id = record.get("id", f"row_{index}")
            print(f"[{index}/{len(records)}] Decoding {sample_id}", flush=True)
            decoded = decode_record(record, model, family, args, args.tmp_dir)
            hpy = str(decoded.get(args.output_field, ""))
            if not hpy:
                missing_hpy += 1
            errors, ref_chars = compute_errors(get_gt_text(record), hpy, keep_spaces=args.keep_spaces)
            total_errors += errors
            total_ref_chars += ref_chars
            f.write(json.dumps(decoded, ensure_ascii=False) + "\n")
            f.flush()

    overall_cer = total_errors / total_ref_chars if total_ref_chars else 0.0
    print(f"Decoded samples: {len(records)}")
    print(f"Missing/empty {args.output_field}: {missing_hpy}")
    print(f"Total errors: {total_errors}")
    print(f"Total reference chars: {total_ref_chars}")
    print(f"Overall CER: {overall_cer:.6f}")
    print(f"Output written to: {args.out_jsonl}")


if __name__ == "__main__":
    main()
