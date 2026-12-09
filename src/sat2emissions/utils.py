"""Small shared helpers: CLI bootstrap, logging, JSON output, reproducibility."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from sat2emissions.config import PATHS, Paths


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def script_args(
    description: str, extra: Callable[[argparse.ArgumentParser], None] | None = None
) -> tuple[Paths, argparse.Namespace]:
    """Parse the standard ``--force`` flag (plus any extras) and make the output folders."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    if extra:
        extra(parser)
    args = parser.parse_args()
    PATHS.ensure()
    return PATHS, args


def should_skip(outputs: Path | Iterable[Path], force: bool, log: logging.Logger) -> bool:
    """True if every output exists and ``--force`` was not given."""
    outs = [outputs] if isinstance(outputs, Path) else list(outputs)
    if not force and all(p.exists() for p in outs):
        log.info("outputs exist, skipping (use --force to recompute): %s", [p.name for p in outs])
        return True
    return False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def clean(obj):
    """Make numpy / pandas values JSON-safe; non-finite floats become None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.integer | np.bool_):
        return obj.item()
    if isinstance(obj, float | np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def write_json(obj, path: Path, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(clean(obj), separators=(",", ":"), ensure_ascii=False)
    else:
        text = json.dumps(clean(obj), indent=2, ensure_ascii=False)
    path.write_text(text + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())
