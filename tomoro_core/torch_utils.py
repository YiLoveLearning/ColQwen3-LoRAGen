import gc
import logging

import torch

logger = logging.getLogger(__name__)


def get_torch_device(device: str = "auto") -> str:
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda:0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        logger.info("Using device: %s", device)
    return device


def tear_down_torch() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
