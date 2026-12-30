import numpy as np
import pytest
from residual_falsification.models import ModularArmDynamics
from residual_falsification.types import Hypothesis, ShiftType


def test_arm_dynamics_prediction_shape():
    arm = ModularArmDynamics()
    state = np.array([0.1, -0.2, 0.0, 0.0])  # [theta1, theta2, omega1, omega2]
    action = np.array([1.0, -0.5])           # [tau1, tau2]
    
    next_state = arm.predict_next_state(state, action)
    assert next_state.shape == (4,)
    assert not np.isnan(next_state).any()
    assert not np.isinf(next_state).any()


def test_arm_dynamics_step_environment():
    arm = ModularArmDynamics(noise_std=0.005)
    state = np.array([0.0, 0.0, 0.0, 0.0])
    action = np.array([0.5, 0.5])
    
    rng = np.random.RandomState(42)
    next_state = arm.step_environment(state, action, rng=rng)
    assert next_state.shape == (4,)


def test_arm_dynamics_from_hypothesis():
    base_arm = ModularArmDynamics(b1=0.1, b2=0.1)
    hypo = Hypothesis(
        hypothesis_id="h_friction_j1",
        description="Increased Joint 1 friction fault",
        shift_type=ShiftType.SINGLE_PARAMETER,
        parameters={"b1": 0.8}
    )
    adapted_arm = ModularArmDynamics.from_hypothesis(hypo, base_arm)
    assert adapted_arm.b1 == 0.8
    assert adapted_arm.b2 == 0.1
