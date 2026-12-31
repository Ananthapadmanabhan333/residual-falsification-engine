import time
import numpy as np
from typing import List, Dict, Optional, Tuple
from scipy import stats

from .types import (
    TransitionSample,
    Hypothesis,
    FalsificationResult,
    FalsificationStatus,
    EngineConfig,
    TestStatistic,
)
from .interfaces import DynamicModel, BaseFalsifier
from .statistics import (
    permutation_distance_independence_test,
    hotelling_t2_zero_mean_test,
    portmanteau_whiteness_test,
    distance_covariance,
)


class ResidualFalsificationEngine(BaseFalsifier):
    """
    Production statistical residual falsification engine.
    Given observed transitions (state, action, next_state) and a candidate dynamic model,
    it computes residuals r_t = x_{t+1} - f(x_t, u_t) and runs a rigorous battery of tests:
    1. Zero-mean test: Hotelling T^2 check if E[r_t] = 0 (unbiasedness).
    2. Action-residual independence: tests if r_t is conditionally independent of u_t.
    3. State-residual independence: tests if r_t is conditionally independent of x_t.
    4. Whiteness test: Portmanteau test for residual autocorrelation.
    """
    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self.buffer: List[TransitionSample] = []

    def ingest_sample(self, sample: TransitionSample) -> None:
        """Add sample to sliding window buffer with validation."""
        if not isinstance(sample, TransitionSample):
            raise TypeError(f"Expected TransitionSample, got {type(sample).__name__}")
        state = np.asarray(sample.state, dtype=np.float64)
        action = np.asarray(sample.action, dtype=np.float64)
        next_state = np.asarray(sample.next_state, dtype=np.float64)
        if np.isnan(state).any() or np.isnan(action).any() or np.isnan(next_state).any():
            raise ValueError("TransitionSample state, action, or next_state contains NaN values.")
        if np.isinf(state).any() or np.isinf(action).any() or np.isinf(next_state).any():
            raise ValueError("TransitionSample state, action, or next_state contains infinite values.")
        self.buffer.append(sample)
        if len(self.buffer) > self.config.max_history:
            self.buffer.pop(0)

    def ingest_batch(self, samples: List[TransitionSample]) -> None:
        """Add batch of samples with validation."""
        for s in samples:
            self.ingest_sample(s)

    def clear_buffer(self) -> None:
        """Clear sample buffer."""
        self.buffer.clear()

    @property
    def sample_count(self) -> int:
        return len(self.buffer)

    def extract_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract states, actions, next_states as matrices."""
        if not self.buffer:
            return np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0))
        states = np.array([np.asarray(s.state, dtype=np.float64) for s in self.buffer])
        actions = np.array([np.asarray(s.action, dtype=np.float64) for s in self.buffer])
        next_states = np.array([np.asarray(s.next_state, dtype=np.float64) for s in self.buffer])
        return states, actions, next_states

    def compute_residuals(self, model: DynamicModel) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute residuals r_t = x_{t+1} - model.predict(x_t, u_t)."""
        states, actions, next_states = self.extract_arrays()
        n = len(states)
        predicted = np.zeros_like(next_states)
        for i in range(n):
            predicted[i] = model.predict_next_state(states[i], actions[i])
        residuals = next_states - predicted
        return residuals, states, actions

    def evaluate_hypothesis(
        self,
        hypothesis: Hypothesis,
        model: DynamicModel
    ) -> FalsificationResult:
        """
        Evaluate candidate model hypothesis against empirical transition history.
        Returns detailed FalsificationResult with statistics and diagnosis.
        """
        start_time = time.perf_counter()
        n = len(self.buffer)

        if n < self.config.min_samples:
            elapsed = (time.perf_counter() - start_time) * 1000.0
            return FalsificationResult(
                hypothesis_id=hypothesis.hypothesis_id,
                status=FalsificationStatus.INCONCLUSIVE,
                overall_p_value=1.0,
                significance_level=self.config.alpha,
                sample_count=n,
                test_statistics=[],
                residual_mean=np.zeros(1),
                residual_cov=np.zeros((1, 1)),
                action_residual_dependence_score=0.0,
                state_residual_dependence_score=0.0,
                recommendation=f"Sample count ({n}) below minimum threshold ({self.config.min_samples}). Accumulate more transitions.",
                execution_time_ms=elapsed
            )

        residuals, states, actions = self.compute_residuals(model)
        
        # 1. Hotelling's T^2 zero-mean test
        t2_test = hotelling_t2_zero_mean_test(
            residuals,
            alpha=self.config.alpha,
            regularization=self.config.regularization
        )

        # 2. Action-residual independence test
        action_dep_test = permutation_distance_independence_test(
            actions,
            residuals,
            alpha=self.config.alpha,
            num_permutations=self.config.bootstrap_permutations
        )

        # 3. State-residual independence test
        state_dep_test = permutation_distance_independence_test(
            states,
            residuals,
            alpha=self.config.alpha,
            num_permutations=self.config.bootstrap_permutations
        )

        # 4. Portmanteau whiteness test
        whiteness_test = portmanteau_whiteness_test(
            residuals,
            max_lag=min(5, max(1, n // 10)),
            alpha=self.config.alpha
        )

        tests = [t2_test, action_dep_test, state_dep_test, whiteness_test]

        # Calculate dependence scores
        _, action_dcor, _ = distance_covariance(actions, residuals)
        _, state_dcor, _ = distance_covariance(states, residuals)

        # Aggregate p-values via Fisher's combined probability test
        p_vals = [max(1e-15, min(1.0, t.p_value)) for t in tests]
        fisher_stat = -2.0 * np.sum(np.log(p_vals))
        fisher_p = float(1.0 - stats.chi2.cdf(fisher_stat, df=2 * len(tests)))

        # Any rejected test implies falsification (Bonferroni / Union bound or Fisher rejection)
        any_rejected = any(t.rejected for t in tests)

        if any_rejected or fisher_p < self.config.alpha:
            status = FalsificationStatus.FALSIFIED
            failed_tests = [t.test_name for t in tests if t.rejected]
            
            # Diagnostic recommendation
            if action_dep_test.rejected and not t2_test.rejected:
                diag = "Action-conditioned residual shift detected: dynamics function f(x, u) has unmodeled torque/control dependency. Widen hypothesis set."
            elif state_dep_test.rejected:
                diag = "State-conditioned residual dependence detected: unmodeled state-dependent nonlinear term (e.g. compound friction or geometry deformation)."
            elif t2_test.rejected and not action_dep_test.rejected:
                diag = "Constant bias in residuals detected: constant external load or sensor offset rather than kinematic change."
            else:
                diag = f"Multiple statistical assumptions violated ({', '.join(failed_tests)}). Compound or unmodeled mechanism shift confirmed."
        else:
            status = FalsificationStatus.VALID
            diag = "Residuals are zero-mean, white, and statistically independent of actions and states. Hypothesis adequately explains empirical shift."

        elapsed = (time.perf_counter() - start_time) * 1000.0

        return FalsificationResult(
            hypothesis_id=hypothesis.hypothesis_id,
            status=status,
            overall_p_value=fisher_p,
            significance_level=self.config.alpha,
            sample_count=n,
            test_statistics=tests,
            residual_mean=np.mean(residuals, axis=0),
            residual_cov=np.cov(residuals, rowvar=False) if residuals.shape[1] > 1 else np.array([[float(np.var(residuals))]]),
            action_residual_dependence_score=float(action_dcor),
            state_residual_dependence_score=float(state_dcor),
            recommendation=diag,
            execution_time_ms=elapsed
        )

    def evaluate_hypotheses_batch(
        self,
        hypothesis_model_pairs: List[Tuple[Hypothesis, DynamicModel]]
    ) -> List[FalsificationResult]:
        """
        Evaluate multiple candidate hypotheses in batch.
        Returns results ordered as provided.
        """
        return [self.evaluate_hypothesis(hypo, model) for hypo, model in hypothesis_model_pairs]

    def rank_hypotheses(
        self,
        hypothesis_model_pairs: List[Tuple[Hypothesis, DynamicModel]]
    ) -> List[Tuple[Hypothesis, FalsificationResult]]:
        """
        Evaluate and rank hypotheses. Valid hypotheses are prioritized over falsified ones,
        and sorted by overall p-value descending (most plausible first).
        """
        evaluated = [
            (hypo, self.evaluate_hypothesis(hypo, model))
            for hypo, model in hypothesis_model_pairs
        ]
        # Sort: status==VALID (True > False), then descending overall_p_value
        evaluated.sort(
            key=lambda pair: (pair[1].status == FalsificationStatus.VALID, pair[1].overall_p_value),
            reverse=True
        )
        return evaluated
