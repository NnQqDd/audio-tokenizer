#!/usr/bin/env python3
"""Encode audio files to XCodec2-25TPS-24k single-codebook tokens.

Each <name>.<ext> in --input-dir becomes <name>.txt in --output-dir,
holding the token ids as whitespace-separated integers on one line.
"""
import argparse
import sys
from pathlib import Path

import librosa
import torch

# The 25TPS checkpoint ships its own modeling code; fall back to the pip package.
try:
    from xcodec2.modeling_xcodec2 import XCodec2Model
except ImportError:
    from modeling_xcodec2 import XCodec2Model

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}

# The encoder operates at 16 kHz regardless of the 24 kHz decoder output.
ENCODER_SR = 16000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model", default="Scicom-intl/xcodec2-25TPS-24k")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    files = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        sys.exit(f"no audio files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = XCodec2Model.from_pretrained(args.model).eval().to(args.device)

    for i, path in enumerate(files, 1):
        dst = args.output_dir / f"{path.stem}.txt"
        if dst.exists() and not args.overwrite:
            print(f"[{i}/{len(files)}] skip {path.name} (exists)")
            continue

        y, _ = librosa.load(path, sr=ENCODER_SR, mono=True)
        wav = torch.from_numpy(y).float().unsqueeze(0).to(args.device)
        with torch.no_grad():
            codes = model.encode_code(wav)  # [1, 1, N]

        ids = codes.flatten().cpu().tolist()
        dst.write_text(" ".join(map(str, ids)) + "\n")
        print(f"[{i}/{len(files)}] {path.name} -> {dst.name} ({len(ids)} tokens)")


if __name__ == "__main__":
    main()
