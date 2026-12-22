import argparse
import json
from pathlib import Path

from .pipeline import export, normalize, report


def main():
    parser = argparse.ArgumentParser(description="Import a local F³Set split")
    parser.add_argument("file", type=Path)
    parser.add_argument("--split", required=True, choices=["train", "val", "test", "synthetic"])
    parser.add_argument("--match", help="exact video ID without frame bounds")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.file.read_text(encoding="utf8"))
        clips, shots, results = normalize(data, args.split, args.match)
        summary = report(clips, shots, results, args.split)
        export(args.out or Path("outputs") / args.split, clips, shots, summary)
        print(summary)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
