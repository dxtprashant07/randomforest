# src/utils.py
"""
Utility helpers: ensure directories, logger, saving figures, timing helpers.
"""

import os
import logging
from datetime import datetime
import matplotlib.pyplot as plt

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def get_logger(name: str = "covertype", log_dir: str = "logs"):
    ensure_dir(log_dir)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"{name}_{timestamp}.log"))
    ch = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def save_figure(plt_obj, path: str, dpi: int = 150):
    ensure_dir(os.path.dirname(path) or ".")
    plt_obj.tight_layout()
    plt_obj.savefig(path, dpi=dpi)
    plt_obj.close()
