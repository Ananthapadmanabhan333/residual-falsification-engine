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
from .models import ModularArmDynamics
from .engine import ResidualFalsificationEngine
from .statistics import (
    distance_covariance,
    distance_correlation,
    permutation_distance_independence_test,
    hotelling_t2_zero_mean_test,
    portmanteau_whiteness_test,
)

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
    "ModularArmDynamics",
    "ResidualFalsificationEngine",
    "distance_covariance",
    "distance_correlation",
    "permutation_distance_independence_test",
    "hotelling_t2_zero_mean_test",
    "portmanteau_whiteness_test",
]
