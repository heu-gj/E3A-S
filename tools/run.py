import argparse
import json
from dataclasses import asdict
from pathlib import Path

from e3a.config import load_config
from e3a.distributed import launch, rank
from e3a.runner import test, train, val


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, validate or test E3A.")
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("stage", choices=("train", "val", "test"))
    parser.add_argument(
        "--config-dir", type=Path, default=Path(__file__).resolve().parents[1] / "configs"
    )
    parser.add_argument("--checkpoint", type=Path, help="Resume training, or load for val/test.")
    parser.add_argument("--source", help="Choose a named source for val/test.")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, such as training.epochs=2")
    args = parser.parse_intermixed_args()
    if args.stage in {"val", "test"} and args.checkpoint is None:
        parser.error("val and test require --checkpoint")

    config = load_config(args.config_dir, overrides=args.overrides)
    with launch(config):
        if args.stage == "train":
            result = train(config, resume_from=args.checkpoint)
        elif args.stage == "val":
            result = val(config, checkpoint=args.checkpoint, source=args.source)
        elif rank() == 0:
            result = test(config, checkpoint=args.checkpoint, source=args.source)
        if rank() == 0:
            print(json.dumps(asdict(result), default=str, indent=2))


if __name__ == "__main__":
    main()
