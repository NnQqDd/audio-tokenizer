#!/usr/bin/env python3
"""Decode WavTokenizer token files back to waveforms.

Each <name>.txt in --input-dir becomes <name>.wav in --output-dir at 24 kHz.

Run from inside a WavTokenizer checkout (decoder/ on the path), or pass
--repo-dir. The --config yaml must match the --ckpt used to encode.
"""
import argparse
import sys
from pathlib import Path

import torch
import torchaudio

SR = 24000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True, help="WavTokenizer yaml")
    ap.add_argument("--ckpt", type=Path, required=True, help="matching .ckpt")
    ap.add_argument("--repo-dir", type=Path, help="WavTokenizer checkout root")
    ap.add_argument("--bandwidth-id", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.repo_dir:
        sys.path.insert(0, str(args.repo_dir))
    from decoder.pretrained import WavTokenizer

    files = sorted(args.input_dir.glob("*.txt"))
    if not files:
        sys.exit(f"no .txt token files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = WavTokenizer.from_pretrained0802(str(args.config), str(args.ckpt)).to(args.device)
    bandwidth_id = torch.tensor([args.bandwidth_id], device=args.device)

    for i, path in enumerate(files, 1):
        dst = args.output_dir / f"{path.stem}.wav"
        # if dst.exists() and not args.overwrite:
        #     print(f"[{i}/{len(files)}] skip {path.name} (exists)")
        #     continue

        ids = [int(t) for t in path.read_text().split()]
        if not ids:
            print(f"[{i}/{len(files)}] skip {path.name} (empty)")
            continue

        # encode_infer emits [n_q, B, N]; this codebook is single-quantizer.
        codes = torch.tensor(ids, dtype=torch.long, device=args.device).view(1, 1, -1)
        with torch.no_grad():
            feats = model.codes_to_features(codes)
            wav = model.decode(feats, bandwidth_id=bandwidth_id).cpu()  # [1, T]

        torchaudio.save(str(dst), wav, sample_rate=SR, encoding="PCM_S", bits_per_sample=16)
        print(f"[{i}/{len(files)}] {path.name} -> {dst.name} ({len(ids)} tokens)")


if __name__ == "__main__":
    main()
