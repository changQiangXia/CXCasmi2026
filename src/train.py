"""Training entry point placeholder.

Fill in data loading, fold selection, metric computation, model training,
OOF prediction saving, and test prediction saving for this competition.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    raise NotImplementedError(f"Implement training for fold={args.fold}, model={args.model}")


if __name__ == "__main__":
    main()
