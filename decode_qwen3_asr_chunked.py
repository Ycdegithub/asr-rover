#!/usr/bin/env python3
"""
Decode long icefall/Lhotse JSONL audio with Qwen3-ASR by fixed-length chunks.

Each input JSONL row is kept intact and an output hypothesis field is added.

Example:
  python3 decode_qwen3_asr_chunked.py \
    --groundtruth-jsonl /path/to/groundtruth.jsonl \
    --model-path /path/to/Qwen3-ASR-1.7B \
    --out-jsonl /path/to/decoded.jsonl \
    --chunk-seconds 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunk long recordings, decode each chunk with Qwen3-ASR, and write merged hypotheses."
    )
    parser.add_argument("--groundtruth-jsonl", required=True, type=Path, help="Input icefall/Lhotse JSONL.")
    parser.add_argument("--model-path", required=True, help="Qwen3-ASR model path or Hugging Face model id.")
    parser.add_argument("--out-jsonl", required=True, type=Path, help="Output JSONL path.")
    parser.add_argument("--chunk-seconds", default=30.0, type=float, help="Chunk length in seconds. Default: 30.")
    parser.add_argument("--batch-size", default=1, type=int, help="Number of chunks to decode per model call. Default: 1.")
    parser.add_argument("--language", default="Chinese", help='ASR language, e.g. "Chinese"; use "auto" for auto detect.')
    parser.add_argument("--output-field", default="hyp", help='Output hypothesis field name. Default: "hyp".')
    parser.add_argument("--device-map", default="cuda:0", help='Qwen loader device_map. Default: "cuda:0".')
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"], help="Torch dtype.")
    parser.add_argument("--max-new-tokens", default=256, type=int, help="Max new tokens per chunk. Default: 256.")
    parser.add_argument(
        "--max-inference-batch-size",
        default=None,
        type=int,
        help="Passed to Qwen3ASRModel.from_pretrained when set.",
    )
    parser.add_argument(
        "--backend-kwargs",
        default=None,
        help='Extra JSON kwargs for Qwen3ASRModel.from_pretrained, e.g. \'{"attn_implementation":"flash_attention_2"}\'.',
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="If the output field already exists and is non-empty, keep it without decoding.",
    )
    parser.add_argument(
        "--save-segments",
        action="store_true",
        help="Also save per-chunk texts and timings in qwen3_asr_segments.",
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


def read_audio_mono(path: Path, channel: int = 0) -> Tuple[np.ndarray, int]:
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

    chunks = []
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        if len(chunk):
            chunks.append(np.ascontiguousarray(chunk))
    return chunks


def batched(items: Sequence[np.ndarray], batch_size: int) -> Iterable[Sequence[np.ndarray]]:
    if batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def torch_dtype(dtype_name: str):
    import torch

    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def load_model(args: argparse.Namespace):
    try:
        from qwen_asr import Qwen3ASRModel
    except ImportError as exc:
        raise ImportError(
            "The qwen-asr package is required. Install it in your runtime with: pip install -U qwen-asr"
        ) from exc

    kwargs = {
        "dtype": torch_dtype(args.dtype),
        "device_map": args.device_map,
        "max_new_tokens": args.max_new_tokens,
    }
    if args.max_inference_batch_size is not None:
        kwargs["max_inference_batch_size"] = args.max_inference_batch_size
    if args.backend_kwargs:
        extra_kwargs = json.loads(args.backend_kwargs)
        if not isinstance(extra_kwargs, dict):
            raise ValueError("--backend-kwargs must be a JSON object.")
        kwargs.update(extra_kwargs)

    return Qwen3ASRModel.from_pretrained(args.model_path, **kwargs)


def extract_result_text(result: object) -> str:
    if hasattr(result, "text"):
        return str(result.text)
    if isinstance(result, dict):
        return str(result.get("text", ""))
    return str(result)


def transcribe_chunks(
    model,
    chunks: Sequence[np.ndarray],
    sample_rate: int,
    *,
    batch_size: int,
    language: Optional[str],
) -> List[str]:
    segment_texts: List[str] = []
    for chunk_batch in batched(chunks, batch_size):
        audio_batch = [(chunk, sample_rate) for chunk in chunk_batch]
        language_arg = None
        if language is not None:
            language_arg = [language] * len(audio_batch) if len(audio_batch) > 1 else language

        results = model.transcribe(audio=audio_batch if len(audio_batch) > 1 else audio_batch[0], language=language_arg)
        if not isinstance(results, list):
            results = [results]
        segment_texts.extend(extract_result_text(result) for result in results)
    return segment_texts


def decode_record(record: dict, model, args: argparse.Namespace) -> dict:
    output = dict(record)
    if args.skip_existing and str(output.get(args.output_field, "")).strip():
        return output

    audio_path = get_audio_path(record)
    channel = int(record.get("channel", 0))
    audio, sample_rate = read_audio_mono(audio_path, channel=channel)
    cut_start = float(record.get("start", 0.0) or 0.0)
    cut_duration = record.get("duration")
    cut_duration = None if cut_duration is None else float(cut_duration)
    audio = apply_cut_range(audio, sample_rate, cut_start, cut_duration)
    chunks = split_audio(audio, sample_rate, args.chunk_seconds)
    language = None if args.language.lower() == "auto" else args.language

    segment_texts = transcribe_chunks(
        model,
        chunks,
        sample_rate,
        batch_size=args.batch_size,
        language=language,
    )
    output[args.output_field] = "".join(segment_texts)
    if args.save_segments:
        output["qwen3_asr_segments"] = [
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

    model = load_model(args)
    records = list(read_jsonl(args.groundtruth_jsonl))
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for index, record in enumerate(records, start=1):
            sample_id = record.get("id", f"row_{index}")
            print(f"[{index}/{len(records)}] Decoding {sample_id}", flush=True)
            decoded = decode_record(record, model, args)
            f.write(json.dumps(decoded, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Decoded samples: {len(records)}")
    print(f"Output written to: {args.out_jsonl}")


if __name__ == "__main__":
    main()
