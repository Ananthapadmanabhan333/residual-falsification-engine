import numpy as np
import pytest
from residual_falsification.engine import ResidualFalsificationEngine
from residual_falsification.models import ModularArmDynamics
from residual_falsification.types import (
    TransitionSample,
    Hypothesis,
    ShiftType,
    FalsificationStatus,
    EngineConfig,
)


def generate_trajectory(arm: ModularArmDynamics, n_steps: int = 60, seed: int = 42):
    rng = np.random.RandomState(seed)
    samples = []
    state = np.array([0.1, 0.2, 0.0, 0.0])
    for t in range(n_steps):
        # Time-varying sinusoidal torques
        action = np.array([
            2.0 * np.sin(0.1 * t) + rng.normal(0, 0.2),
            1.5 * np.cos(0.15 * t) + rng.normal(0, 0.2)
        ])
        next_state = arm.step_environment(state, action, rng=rng)
        samples.append(TransitionSample(state=state, action=action, next_state=next_state, timestamp=t * arm.dt))
        state = next_state
    return samples


def test_engine_inconclusive_when_insufficient_samples():
    config = EngineConfig(min_samples=25)
    engine = ResidualFalsificationEngine(config)
    arm = ModularArmDynamics()
    samples = generate_trajectory(arm, n_steps=10)
    engine.ingest_batch(samples)
    
    hypo = Hypothesis("h_nominal", "Nominal model", ShiftType.SINGLE_PARAMETER)
    result = engine.evaluate_hypothesis(hypo, arm)
    assert result.status == FalsificationStatus.INCONCLUSIVE
    assert "below minimum threshold" in result.recommendation


def test_engine_validates_true_hypothesis():
    arm = ModularArmDynamics(b1=0.2, b2=0.2, noise_std=0.005)
    engine = ResidualFalsificationEngine(EngineConfig(min_samples=30, bootstrap_permutations=100))
    samples = generate_trajectory(arm, n_steps=50, seed=42)
    engine.ingest_batch(samples)

    hypo = Hypothesis("h_true", "True model parameters", ShiftType.SINGLE_PARAMETER)
    result = engine.evaluate_hypothesis(hypo, arm)
    
    assert result.status == FalsificationStatus.VALID
    assert result.overall_p_value >= engine.config.alpha
    assert "adequately explains empirical shift" in result.recommendation


def test_engine_falsifies_wrong_hypothesis_on_compound_fault():
    # True environment suffers compound fault: Joint 1 mass shift AND Joint 2 heavy friction
    true_env = ModularArmDynamics(m1=2.5, b2=1.5, noise_std=0.005)
    
    # Candidate agent hypothesis incorrectly assumes ONLY a single parameter shifted (e.g. m1=1.8, b2=0.1)
    wrong_candidate_model = ModularArmDynamics(m1=1.8, b2=0.1)
    
    engine = ResidualFalsificationEngine(EngineConfig(min_samples=30, bootstrap_permutations=100))
    samples = generate_trajectory(true_env, n_steps=60, seed=99)
    engine.ingest_batch(samples)

    hypo = Hypothesis("h_single_param_misspecified", "Incorrect single parameter explanation", ShiftType.SINGLE_PARAMETER)
    result = engine.evaluate_hypothesis(hypo, wrong_candidate_model)

    assert result.status == FalsificationStatus.FALSIFIED
    assert len(result.test_statistics) == 4
    # Distance correlation or Hotelling T2 rejects
    assert any(t.rejected for t in result.test_statistics)
