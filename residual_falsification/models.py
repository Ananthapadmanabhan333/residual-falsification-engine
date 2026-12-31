import numpy as np
from typing import Dict, Any, Optional

from .interfaces import DynamicModel
from .types import Hypothesis, ShiftType


class ModularArmDynamics(DynamicModel):
    """
    Non-linear dynamic model of a 2-link planar modular robot arm.
    State x = [theta_1, theta_2, omega_1, omega_2] (positions and angular velocities).
    Action u = [tau_1, tau_2] (applied motor torques).
    Includes link masses, friction coefficients, and dt integration step.
    """
    def __init__(
        self,
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        b1: float = 0.1,    # Joint 1 damping/friction
        b2: float = 0.1,    # Joint 2 damping/friction
        dt: float = 0.05,
        noise_std: float = 0.01
    ):
        if m1 <= 0 or m2 <= 0:
            raise ValueError(f"Link masses must be positive: m1={m1}, m2={m2}")
        if l1 <= 0 or l2 <= 0:
            raise ValueError(f"Link lengths must be positive: l1={l1}, l2={l2}")
        if dt <= 0:
            raise ValueError(f"Integration time step dt must be positive: dt={dt}")
        if b1 < 0 or b2 < 0:
            raise ValueError(f"Friction/damping coefficients cannot be negative: b1={b1}, b2={b2}")
        if noise_std < 0:
            raise ValueError(f"Process noise standard deviation cannot be negative: noise_std={noise_std}")

        self.m1 = float(m1)
        self.m2 = float(m2)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.dt = float(dt)
        self.noise_std = float(noise_std)
        self.g = 9.81

    def compute_accelerations(
        self,
        theta: np.ndarray,
        omega: np.ndarray,
        tau: np.ndarray
    ) -> np.ndarray:
        """Compute angular accelerations using manipulator inertia & Coriolis matrices."""
        q1, q2 = theta[0], theta[1]
        dq1, dq2 = omega[0], omega[1]
        
        # Inertia matrix M(q)
        m11 = self.m1 * (self.l1 ** 2) + self.m2 * (self.l1 ** 2 + self.l2 ** 2 + 2 * self.l1 * self.l2 * np.cos(q2))
        m12 = self.m2 * (self.l2 ** 2 + self.l1 * self.l2 * np.cos(q2))
        m21 = m12
        m22 = self.m2 * (self.l2 ** 2)
        M = np.array([[m11, m12], [m21, m22]])

        # Coriolis and centrifugal vector C(q, dq)
        h = -self.m2 * self.l1 * self.l2 * np.sin(q2)
        c1 = h * (2 * dq1 * dq2 + dq2 ** 2)
        c2 = -h * (dq1 ** 2)
        C = np.array([c1, c2])

        # Gravity vector G(q)
        g1 = (self.m1 + self.m2) * self.g * self.l1 * np.cos(q1) + self.m2 * self.g * self.l2 * np.cos(q1 + q2)
        g2 = self.m2 * self.g * self.l2 * np.cos(q1 + q2)
        G = np.array([g1, g2])

        # Friction
        F = np.array([self.b1 * dq1, self.b2 * dq2])

        # Net torque = tau - C - G - F
        tau_net = tau - C - G - F
        
        # Solve M * ddq = tau_net
        ddq = np.linalg.solve(M + np.eye(2) * 1e-5, tau_net)
        return ddq

    def predict_next_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Predict x_{t+1} given x_t and u_t via Euler integration."""
        theta = state[:2]
        omega = state[2:]
        ddq = self.compute_accelerations(theta, omega, action)
        
        next_omega = omega + ddq * self.dt
        next_theta = theta + omega * self.dt + 0.5 * ddq * (self.dt ** 2)
        
        return np.concatenate([next_theta, next_omega])

    def step_environment(
        self,
        state: np.ndarray,
        action: np.ndarray,
        rng: Optional[np.random.RandomState] = None
    ) -> np.ndarray:
        """Step actual physical environment with Gaussian process noise."""
        predicted = self.predict_next_state(state, action)
        if rng is None:
            rng = np.random.RandomState()
        noise = rng.normal(0, self.noise_std, size=predicted.shape)
        return predicted + noise

    @classmethod
    def from_hypothesis(cls, hypothesis: Hypothesis, base_model: "ModularArmDynamics") -> "ModularArmDynamics":
        """Instantiate adapted model according to hypothesis parameters."""
        params = base_model.__dict__.copy()
        # Override with hypothesis parameters
        for k, v in hypothesis.parameters.items():
            if k in params:
                params[k] = v
        # Filter valid init kwargs
        valid_keys = {"m1", "m2", "l1", "l2", "b1", "b2", "dt", "noise_std"}
        filtered = {k: v for k, v in params.items() if k in valid_keys}
        return cls(**filtered)
