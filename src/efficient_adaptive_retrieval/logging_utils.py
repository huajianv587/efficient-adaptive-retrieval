"""Logging setup shared by the CLI and evaluation entry points."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logging once (idempotent) and return the package logger."""
    global _CONFIGURED
    numeric = getattr(logging, level.upper(), None)
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level {level!r}")
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s",
                              datefmt="%H:%M:%S")
        )
        root = logging.getLogger("efficient_adaptive_retrieval")
        root.addHandler(handler)
        root.propagate = False
        _CONFIGURED = True
    logger = logging.getLogger("efficient_adaptive_retrieval")
    logger.setLevel(numeric)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"efficient_adaptive_retrieval.{name}")
