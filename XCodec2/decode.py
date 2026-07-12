#!/usr/bin/env python3
"""Decode XCodec2-25TPS-24k token files back to waveforms.

Each <name>.txt in --input-dir becomes <name>.wav in --output-dir at 24 kHz.
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch

try:
    from xcodec2.modeling_xcodec2 import XCodec2Model
except ImportError:
    from modeling_xcodec2 import XCodec2Model

# The decoder upsamples to 24 kHz even though the encoder consumed 16 kHz.
DECODER_SR = 24000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model", default="Scicom-intl/xcodec2-25TPS-24k")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    files = sorted(args.input_dir.glob("*.txt"))
    if not files:
        sys.exit(f"no .txt token files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = XCodec2Model.from_pretrained(args.model).eval().to(args.device)

    for i, path in enumerate(files, 1):
        dst = args.output_dir / f"{path.stem}.wav"
        if dst.exists() and not args.overwrite:
            print(f"[{i}/{len(files)}] skip {path.name} (exists)")
            continue

        ids = [int(t) for t in path.read_text().split()]
        if not ids:
            print(f"[{i}/{len(files)}] skip {path.name} (empty)")
            continue

        codes = torch.tensor(ids, dtype=torch.long, device=args.device).view(1, 1, -1)
        with torch.no_grad():
            wav = model.decode_code(codes).cpu()  # [1, 1, T]

        sf.write(dst, wav[0, 0].numpy(), DECODER_SR)
        print(f"[{i}/{len(files)}] {path.name} -> {dst.name} ({len(ids)} tokens)")


if __name__ == "__main__":
    main()
