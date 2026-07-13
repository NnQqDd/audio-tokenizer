#!/usr/bin/env python3
"""Encode audio files to WavTokenizer single-codebook tokens.

Each <name>.<ext> in --input-dir becomes <name>.txt in --output-dir,
holding the token ids as whitespace-separated integers on one line.

Run from inside a WavTokenizer checkout (encoder/ and decoder/ on the path),
or pass --repo-dir. The --config yaml must match the --ckpt checkpoint.
"""
import argparse
import sys
from pathlib import Path
import soundfile as sf
import torch
import torchaudio

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}

SR = 24000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--max-duration", type=float, default=30.0)
    ap.add_argument("--min-duration", type=float, default=1.0)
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
    from encoder.utils import convert_audio

    files = sorted(
        p for p in args.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not files:
        sys.exit(f"no audio files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = WavTokenizer.from_pretrained0802(str(args.config), str(args.ckpt)).to(args.device)
    bandwidth_id = torch.tensor([args.bandwidth_id], device=args.device)

    for i, path in enumerate(files, 1):
        dst = args.output_dir / f"{path.stem}.txt"
        # if dst.exists() and not args.overwrite:
        #     print(f"[{i}/{len(files)}] skip {path.name} (exists)")
        #     continue
        info = sf.info(path)
        if not (args.min_duration <= info.duration <= args.max_duration):
            print(f"[{i}/{len(files)}] Audio too long or too short ({info.duration:.2f}s).")
            continue
        wav, sr = torchaudio.load(path)
        wav = convert_audio(wav, sr, SR, 1).to(args.device)
        with torch.no_grad():
            _, codes = model.encode_infer(wav, bandwidth_id=bandwidth_id)  # [n_q, B, N]

        ids = codes.flatten().cpu().tolist()
        dst.write_text(" ".join(map(str, ids)) + "\n")
        print(f"[{i}/{len(files)}] {path.name} -> {dst.name} ({len(ids)} tokens)")


if __name__ == "__main__":
    main()
