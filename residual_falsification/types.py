from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


class FalsificationStatus(str, Enum):
    VALID = "VALID"
    FALSIFIED = "FALSIFIED"
    INCONCLUSIVE = "INCONCLUSIVE"


class ShiftType(str, Enum):
    SINGLE_PARAMETER = "SINGLE_PARAMETER"
    COMPOUND_FAULT = "COMPOUND_FAULT"
    UNMODELED_DISTURBANCE = "UNMODELED_DISTURBANCE"
    STRUCTURAL_SHIFT = "STRUCTURAL_SHIFT"


@dataclass
class TransitionSample:
    state: np.ndarray          # State vector x_t
    action: np.ndarray         # Action vector u_t
    next_state: np.ndarray     # Observed next state x_{t+1}
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Hypothesis:
    hypothesis_id: str
    description: str
    shift_type: ShiftType
    parameters: Dict[str, float] = field(default_factory=dict)
    prior_probability: float = 1.0


@dataclass
class TestStatistic:
    test_name: str
    statistic_value: float
    p_value: float
    threshold: float
    rejected: bool
    degrees_of_freedom: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FalsificationResult:
    hypothesis_id: str
    status: FalsificationStatus
    overall_p_value: float
    significance_level: float
    sample_count: int
    test_statistics: List[TestStatistic]
    residual_mean: np.ndarray
    residual_cov: np.ndarray
    action_residual_dependence_score: float
    state_residual_dependence_score: float
    recommendation: str
    execution_time_ms: float


@dataclass
class EngineConfig:
    alpha: float = 0.01                     # Significance level for rejection
    min_samples: int = 20                   # Minimum samples required before testing
    max_history: int = 1000                 # Maximum history buffer
    dependence_test: str = "distance_corr"  # distance_corr, hsic, or spectral
    bootstrap_permutations: int = 200       # Permutations for non-parametric tests
    regularization: float = 1e-6            # Covariance regularization
