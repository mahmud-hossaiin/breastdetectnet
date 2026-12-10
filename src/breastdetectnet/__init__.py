"""BreastDetectNet: Inception-style CNN for breast ultrasound classification (BUSI)."""

from .model import CLASS_NAMES, build_breastdetectnet

__all__ = ["CLASS_NAMES", "build_breastdetectnet"]
__version__ = "1.0.0"
