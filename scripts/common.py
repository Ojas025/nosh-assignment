"""Shared CLI/logging/GPU guards for egg experiments."""

from __future__ import annotations
import argparse
import logging
import random
from pathlib import Path
import numpy as np


def cli(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda",
        help="cuda required by default; use cpu only for smoke tests",
    )
    return parser


def setup(args, run_name: str):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but unavailable; install NVIDIA driver/CUDA torch"
                )
        except ImportError as e:
            raise RuntimeError("PyTorch missing; run setup.sh") from e
    logging.info("%s | device=%s seed=%d", run_name, args.device, args.seed)
    return Path("artifacts")


def images(root: Path):
    return sorted(
        p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
