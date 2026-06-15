"""
GPU detection and precision mode utilities.
"""

import logging
import torch

logger = logging.getLogger(__name__)


def detect_device() -> torch.device:
    """
    Detect the best available device: CUDA GPU → CPU.

    Returns:
        torch.device for the best available hardware.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        logger.info(f"GPU Name: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA Version: {torch.version.cuda}")
    else:
        device = torch.device("cpu")
        logger.info("CUDA not available, using CPU")

    return device


def get_precision_dtype(device: torch.device) -> torch.dtype:
    """
    Determine the best mixed-precision dtype for the device.

    Priority: BF16 > FP16 > FP32

    Args:
        device: The torch device being used.

    Returns:
        The recommended torch.dtype for autocast.
    """
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            logger.info("Precision Mode: BF16 (bfloat16)")
            return torch.bfloat16
        else:
            logger.info("Precision Mode: FP16 (float16)")
            return torch.float16
    else:
        logger.info("Precision Mode: FP32 (float32) — CPU")
        return torch.float32


def print_device_info():
    """Print comprehensive GPU/device information."""
    print("\n" + "=" * 60)
    print("DEVICE INFORMATION")
    print("=" * 60)
    print(f"  PyTorch Version: {torch.__version__}")
    print(f"  CUDA Available:  {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"  GPU Name:        {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version:    {torch.version.cuda}")
        print(f"  GPU Count:       {torch.cuda.device_count()}")
        vram = torch.cuda.get_device_properties(0).total_memory // 1024**2
        print(f"  VRAM:            {vram} MB")
        print(f"  BF16 Supported:  {torch.cuda.is_bf16_supported()}")

        amp_dtype = get_precision_dtype(torch.device("cuda"))
        dtype_name = {torch.bfloat16: "BF16", torch.float16: "FP16", torch.float32: "FP32"}[amp_dtype]
        print(f"  Precision Mode:  {dtype_name}")
    else:
        print("  Precision Mode:  FP32 (CPU)")
    print("=" * 60 + "\n")
