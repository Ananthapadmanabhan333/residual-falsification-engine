"""
Residual Falsification Engine (RFE)
Statistical Residual-Based Hypothesis Falsification for Adaptive AI & Mechanism Shift
"""

from .types import (
    TransitionSample,
    Hypothesis,
    ShiftType,
    FalsificationStatus,
    TestStatistic,
    FalsificationResult,
    EngineConfig,
)
from .interfaces import DynamicModel, StatisticalTest, BaseFalsifier

__version__ = "0.1.0"
__all__ = [
    "TransitionSample",
    "Hypothesis",
    "ShiftType",
    "FalsificationStatus",
    "TestStatistic",
    "FalsificationResult",
    "EngineConfig",
    "DynamicModel",
    "StatisticalTest",
    "BaseFalsifier",
]
