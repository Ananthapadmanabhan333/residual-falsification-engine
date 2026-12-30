from abc import ABC, abstractmethod
from typing import List, Protocol, runtime_checkable
import numpy as np

from .types import TransitionSample, Hypothesis, FalsificationResult, TestStatistic


@runtime_checkable
class DynamicModel(Protocol):
    """Protocol for dynamic transition models predicting next state."""
    def predict_next_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Predict x_{t+1} given x_t and u_t."""
        ...


@runtime_checkable
class StatisticalTest(Protocol):
    """Protocol for statistical hypothesis tests on residuals."""
    def run_test(
        self,
        residuals: np.ndarray,
        actions: np.ndarray,
        states: np.ndarray,
        alpha: float
    ) -> TestStatistic:
        """Execute test and return TestStatistic."""
        ...


class BaseFalsifier(ABC):
    """Abstract base class for residual falsification engines."""
    
    @abstractmethod
    def ingest_sample(self, sample: TransitionSample) -> None:
        """Ingest a new transition sample into buffer."""
        pass

    @abstractmethod
    def evaluate_hypothesis(
        self,
        hypothesis: Hypothesis,
        model: DynamicModel
    ) -> FalsificationResult:
        """Evaluate whether the given hypothesis explains observed transitions."""
        pass
