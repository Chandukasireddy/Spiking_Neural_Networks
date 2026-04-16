"""
utils/logger.py — Simple experiment logger.

Writes timestamped log files to outputs/logs/ and optionally prints to console.
"""

import logging
import os
import json
import time
from pathlib import Path
from datetime import datetime
import config as cfg


def get_logger(name: str = "snn", log_to_file: bool = True) -> logging.Logger:
    """
    Create and return a logger that writes to both console and file.

    Parameters
    ----------
    name        : logger name (appears in log lines)
    log_to_file : also write to outputs/logs/<name>_<timestamp>.log
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger   # already configured

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                             datefmt="%H:%M:%S")

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if log_to_file:
        Path(cfg.LOG_DIR).mkdir(parents=True, exist_ok=True)
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = Path(cfg.LOG_DIR) / f"{name}_{ts}.log"
        fh = logging.FileHandler(log_path)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.info(f"Logging to {log_path}")

    return logger


def save_results_json(results: dict, filename: str):
    """
    Serialise experiment results to JSON.
    Converts numpy arrays to lists for JSON compatibility.
    """
    Path(cfg.LOG_DIR).mkdir(parents=True, exist_ok=True)
    import numpy as np

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    path = Path(cfg.LOG_DIR) / filename
    with open(path, "w") as f:
        json.dump(convert(results), f, indent=2)
    print(f"[logger] Results saved to {path}")


def load_results_json(filename: str) -> dict:
    path = Path(cfg.LOG_DIR) / filename
    with open(path) as f:
        return json.load(f)


class Timer:
    """Simple context manager / stopwatch for timing blocks of code."""

    def __init__(self, label: str = ""):
        self.label   = label
        self._start  = None
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            print(f"[timer] {self.label}: {self.elapsed*1000:.1f} ms")
