"""Simpson inference.

One pair:
    python infer.py --reference reference.wav --audio synthesized.wav

A list of pairs (one `reference|audio` per line, relative to the list file):
    python infer.py --list pairs.txt --output scores.txt
"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from simpson import Simpson


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference")
    parser.add_argument("--audio")
    parser.add_argument("--list", help="text file with one `reference|audio` pair per line")
    parser.add_argument("--output", help="write one score per line")
    parser.add_argument("--model", default="slpr-lab/Simpson", help="Hugging Face repository or local directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        root = Path(args.list).parent
        lines = Path(args.list).read_text(encoding="utf-8").splitlines()
        pairs = [[root / path for path in line.strip().split("|")] for line in lines if line.strip()]
    elif args.reference and args.audio:
        pairs = [(args.reference, args.audio)]
    else:
        raise SystemExit("Give --reference and --audio, or --list.")

    model = Simpson.from_pretrained(args.model).to(args.device)
    scores = [model.score(reference, audio) for reference, audio in tqdm(pairs, disable=len(pairs) == 1)]
    if args.output:
        Path(args.output).write_text("".join(f"{score:.4f}\n" for score in scores), encoding="utf-8")
    print(f"{sum(scores) / len(scores):.4f}")


if __name__ == "__main__":
    main()
