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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.tolist() if isinstance(self.state, np.ndarray) else list(self.state),
            "action": self.action.tolist() if isinstance(self.action, np.ndarray) else list(self.action),
            "next_state": self.next_state.tolist() if isinstance(self.next_state, np.ndarray) else list(self.next_state),
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


@dataclass
class Hypothesis:
    hypothesis_id: str
    description: str
    shift_type: ShiftType
    parameters: Dict[str, float] = field(default_factory=dict)
    prior_probability: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "description": self.description,
            "shift_type": self.shift_type.value,
            "parameters": self.parameters,
            "prior_probability": self.prior_probability,
        }


@dataclass
class TestStatistic:
    __test__ = False  # Inform pytest this is a data model, not a test case suite
    test_name: str
    statistic_value: float
    p_value: float
    threshold: float
    rejected: bool
    degrees_of_freedom: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_name": self.test_name,
            "statistic_value": self.statistic_value,
            "p_value": self.p_value,
            "threshold": self.threshold,
            "rejected": self.rejected,
            "degrees_of_freedom": self.degrees_of_freedom,
            "details": self.details,
        }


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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "status": self.status.value,
            "overall_p_value": self.overall_p_value,
            "significance_level": self.significance_level,
            "sample_count": self.sample_count,
            "test_statistics": [t.to_dict() for t in self.test_statistics],
            "residual_mean": self.residual_mean.tolist() if isinstance(self.residual_mean, np.ndarray) else list(self.residual_mean),
            "residual_cov": self.residual_cov.tolist() if isinstance(self.residual_cov, np.ndarray) else list(self.residual_cov),
            "action_residual_dependence_score": self.action_residual_dependence_score,
            "state_residual_dependence_score": self.state_residual_dependence_score,
            "recommendation": self.recommendation,
            "execution_time_ms": self.execution_time_ms,
        }


@dataclass
class EngineConfig:
    alpha: float = 0.01                     # Significance level for rejection
    min_samples: int = 20                   # Minimum samples required before testing
    max_history: int = 1000                 # Maximum history buffer
    dependence_test: str = "distance_corr"  # distance_corr, hsic, or spectral
    bootstrap_permutations: int = 200       # Permutations for non-parametric tests
    regularization: float = 1e-6            # Covariance regularization
