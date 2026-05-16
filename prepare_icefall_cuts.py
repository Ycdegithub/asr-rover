#!/usr/bin/env python3
"""
Prepare 16 kHz wav files and icefall/Lhotse-style JSONL manifests.

Example:
  python3 prepare_icefall_cuts.py \
    --wav-dir /path/to/input_wavs \
    --text-path /path/to/talk_hotwords_for_recording_v2.txt \
    --out-wav-dir /path/to/output_16k_wavs \
    --jsonl-path /path/to/cuts.jsonl
"""

from __future__ import annotations

import argparse
import audioop
import json
import re
import string
import unicodedata
import wave
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


DEFAULT_INPUT_SR = 24000
DEFAULT_TARGET_SR = 16000
SAMPLE_ID_RE = re.compile(r"样本编号\s*[:：]\s*(\S+)")
ROLE_LINE_RE = re.compile(r"^[^:：]{1,30}[:：](.*)$")
WAV_SAMPLE_RE = re.compile(r"^(?P<speaker_a>.+?)_(?P<speaker_b>.+?)_(?P<sample>.+)_(?P<overall>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resample wav files to 16 kHz and create an icefall/Lhotse JSONL manifest."
    )
    parser.add_argument("--wav-dir", required=True, type=Path, help="Directory containing input wav files.")
    parser.add_argument("--text-path", required=True, type=Path, help="Path to talk_hotwords_for_recording_v2.txt.")
    parser.add_argument("--out-wav-dir", required=True, type=Path, help="Directory for converted 16 kHz wav files.")
    parser.add_argument("--jsonl-path", required=True, type=Path, help="Output JSONL manifest path.")
    parser.add_argument("--input-sr", default=DEFAULT_INPUT_SR, type=int, help="Expected source sample rate.")
    parser.add_argument("--target-sr", default=DEFAULT_TARGET_SR, type=int, help="Target sample rate.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing converted wav files.")
    parser.add_argument(
        "--allow-missing-text",
        action="store_true",
        help="Keep processing wav files whose sample id is not found in the text file; text will be empty.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    """Remove whitespace and punctuation while preserving Chinese/English/numeric content."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch
        for ch in text
        if not ch.isspace()
        and not unicodedata.category(ch).startswith("P")
        and ch not in string.punctuation
    )


def parse_dialog_texts(text_path: Path) -> Dict[str, str]:
    """
    Parse blocks like:
      样本编号：talk_0001
      ...
      对话：
      调查人员：...
      被询问人：...

    The output text is one merged dialogue per sample id, without role labels,
    punctuation, or whitespace.
    """
    sample_to_lines: Dict[str, List[str]] = {}
    current_id = ""
    in_dialogue = False

    with text_path.open("r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            sample_match = SAMPLE_ID_RE.search(line)
            if sample_match:
                current_id = sample_match.group(1)
                sample_to_lines.setdefault(current_id, [])
                in_dialogue = False
                continue

            if line.startswith("对话"):
                in_dialogue = True
                continue

            if line.startswith("="):
                in_dialogue = False
                continue

            if in_dialogue and current_id:
                role_match = ROLE_LINE_RE.match(line)
                sample_to_lines[current_id].append(role_match.group(1) if role_match else line)

    return {sample_id: normalize_text("".join(lines)) for sample_id, lines in sample_to_lines.items()}


def sample_id_from_wav(path: Path) -> str:
    """
    Extract the dialogue sample id from names like:
      speaker-77_speaker-1154_talk_0005_5.wav -> talk_0005
    """
    match = WAV_SAMPLE_RE.match(path.stem)
    if not match:
        parts = path.stem.split("_")
        if len(parts) >= 4:
            return "_".join(parts[2:-1])
        raise ValueError(f"Cannot parse sample id from wav filename: {path.name}")
    return match.group("sample")


def iter_wavs(wav_dir: Path) -> Iterable[Path]:
    yield from sorted(path for path in wav_dir.rglob("*.wav") if path.is_file())


def extract_channel(frames: bytes, sampwidth: int, nchannels: int, channel: int = 0) -> bytes:
    if nchannels == 1:
        return frames
    if channel >= nchannels:
        raise ValueError(f"Requested channel {channel}, but wav has only {nchannels} channels.")

    frame_width = sampwidth * nchannels
    start = channel * sampwidth
    mono = bytearray()
    for offset in range(0, len(frames), frame_width):
        mono.extend(frames[offset + start : offset + start + sampwidth])
    return bytes(mono)


def resample_wav_to_mono_16k(
    in_path: Path,
    out_path: Path,
    *,
    expected_sr: int,
    target_sr: int,
    overwrite: bool,
) -> Tuple[int, int, float]:
    """
    Convert a PCM wav to mono channel-0 wav at target_sr.

    Returns: sampling_rate, num_samples, duration_seconds.
    """
    if out_path.exists() and not overwrite:
        with wave.open(str(out_path), "rb") as wf:
            sample_rate = wf.getframerate()
            num_samples = wf.getnframes()
        return sample_rate, num_samples, num_samples / sample_rate

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(in_path), "rb") as wf:
        source_sr = wf.getframerate()
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if source_sr != expected_sr:
        raise ValueError(f"{in_path} sample rate is {source_sr}, expected {expected_sr}.")

    mono_frames = extract_channel(frames, sampwidth=sampwidth, nchannels=nchannels, channel=0)
    resampled_frames, _ = audioop.ratecv(mono_frames, sampwidth, 1, source_sr, target_sr, None)
    num_samples = len(resampled_frames) // sampwidth

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(target_sr)
        wf.writeframes(resampled_frames)

    return target_sr, num_samples, num_samples / target_sr


def build_cut(sample_id: str, wav_path: Path, text: str, sample_rate: int, num_samples: int, duration: float) -> dict:
    duration = round(duration, 6)
    source = str(wav_path.resolve())
    return {
        "id": sample_id,
        "start": 0,
        "duration": duration,
        "channel": 0,
        "supervisions": [
            {
                "id": sample_id,
                "recording_id": sample_id,
                "language": "Chinese",
                "start": 0,
                "duration": duration,
                "channel": 0,
                "text": text,
                "speaker": "N/A",
            }
        ],
        "recording": {
            "id": sample_id,
            "sources": [{"type": "file", "channels": [0], "source": source}],
            "sampling_rate": sample_rate,
            "num_samples": num_samples,
            "duration": duration,
            "channel_ids": [0],
        },
        "type": "MonoCut",
    }


def main() -> None:
    args = parse_args()
    if not args.wav_dir.is_dir():
        raise NotADirectoryError(f"Input wav directory does not exist: {args.wav_dir}")
    if not args.text_path.is_file():
        raise FileNotFoundError(f"Text file does not exist: {args.text_path}")

    sample_texts = parse_dialog_texts(args.text_path)
    wav_paths = list(iter_wavs(args.wav_dir))
    if not wav_paths:
        raise FileNotFoundError(f"No wav files found under: {args.wav_dir}")

    args.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    cuts = []
    missing_text_ids = []

    for wav_path in wav_paths:
        sample_id = sample_id_from_wav(wav_path)
        text = sample_texts.get(sample_id, "")
        if not text:
            missing_text_ids.append(sample_id)
            if not args.allow_missing_text:
                continue

        out_wav_path = args.out_wav_dir / wav_path.name
        sample_rate, num_samples, duration = resample_wav_to_mono_16k(
            wav_path,
            out_wav_path,
            expected_sr=args.input_sr,
            target_sr=args.target_sr,
            overwrite=args.overwrite,
        )
        cuts.append(build_cut(sample_id, out_wav_path, text, sample_rate, num_samples, duration))

    if missing_text_ids and not args.allow_missing_text:
        unique_ids = ", ".join(sorted(set(missing_text_ids))[:20])
        raise ValueError(
            f"{len(missing_text_ids)} wav file(s) have no matching text. "
            f"First missing sample ids: {unique_ids}. "
            "Use --allow-missing-text to keep them with empty text."
        )

    with args.jsonl_path.open("w", encoding="utf-8") as f:
        for cut in cuts:
            f.write(json.dumps(cut, ensure_ascii=False) + "\n")

    print(f"Converted wav files: {len(cuts)}")
    print(f"JSONL written to: {args.jsonl_path}")
    if missing_text_ids:
        print(f"Missing text sample ids: {len(missing_text_ids)}")


if __name__ == "__main__":
    main()
