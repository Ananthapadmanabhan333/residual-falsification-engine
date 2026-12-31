# Residual Falsification Engine (RFE)

[![CI](https://github.com/Ananthapadmanabhan333/residual-falsification-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Ananthapadmanabhan333/residual-falsification-engine/actions)
[![Deploy Pages](https://github.com/Ananthapadmanabhan333/residual-falsification-engine/actions/workflows/pages.yml/badge.svg)](https://github.com/Ananthapadmanabhan333/residual-falsification-engine/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

> **Statistical Residual-Based Hypothesis Falsification Engine for Detecting Unmodeled Mechanism Shifts and Compound Faults in Adaptive AI Systems.**

🌐 **Live Interactive Demo**: [https://ananthapadmanabhan333.github.io/residual-falsification-engine/](https://ananthapadmanabhan333.github.io/residual-falsification-engine/)

---

## The Problem
When physical robots, sensors, or autonomous AI agents encounter an environmental shift (e.g., increased friction, payload changes, structural deformation), standard adaptive estimators select from a fixed hypothesis set $\mathcal{H} = \{h_1, \dots, h_K\}$.

When the true shift is an **unmodeled compound fault** ($h^* \notin \mathcal{H}$), standard Bayesian posteriors can become **100% confident in a catastrophic wrong answer**—for example, attempting to explain joint damping by radically inflating the estimated link mass.

## The Solution
Instead of only ranking hypotheses relative to each other, **RFE** tests whether the post-adaptation residuals:
$$r_t = x_{t+1} - f_\theta(x_t, u_t)$$
satisfy the fundamental condition of causal validity:
$$r_t \perp \!\!\! \perp u_t \mid x_t \quad \text{and} \quad \mathbb{E}[r_t] = \mathbf{0}$$

If residuals still depend on the agent's actions or states, the hypothesis is **statistically falsified**, prompting model expansion rather than dangerous control actions.

```
                           +--------------------------+
                           |  Observed Transitions    |
                           |  (x_t, u_t, x_{t+1})     |
                           +------------+-------------+
                                        |
                                        v
                           +--------------------------+
                           |  Model Residual Compute  |
                           |  r_t = x_{t+1} - f(x, u) |
                           +------------+-------------+
                                        |
               +------------------------+------------------------+
               |                        |                        |
               v                        v                        v
     +--------------------+   +--------------------+   +--------------------+
     |   Hotelling T^2    |   | Distance Cov/Cor   |   |   Portmanteau      |
     |   Zero-Mean Test   |   | Independence Test  |   |   Whiteness Test   |
     |   (Bias Detect)    |   |  r_t _|_ (u_t, x)  |   |   (Autocorr)       |
     +---------+----------+   +---------+----------+   +---------+----------+
               |                        |                        |
               +------------------------+------------------------+
                                        |
                                        v
                           +--------------------------+
                           |  Fisher P-Value Combine  |
                           |  & Diagnostic Decision   |
                           +------------+-------------+
                                        |
                         +--------------+--------------+
                         |                             |
                         v                             v
               +-------------------+         +--------------------+
               | STATUS: VALID     |         | STATUS: FALSIFIED  |
               | Accept Hypothesis |         | Widen Hypo Class   |
               +-------------------+         +--------------------+
```

---

## Verified Benchmark Results

Measured across 30 Monte Carlo trials per sample configuration on an x86_64 Ubuntu Linux environment:

| Sample Size ($N$) | RFE Falsification Power | Naive Norm Power | p50 Latency (ms) | p95 Latency (ms) |
|---|---|---|---|---|
| **25** | **100.0%** | 100.0% | **3.94 ms** | **4.40 ms** |
| **50** | **100.0%** | 100.0% | **5.70 ms** | **6.22 ms** |
| **100** | **100.0%** | 100.0% | **10.05 ms** | **10.99 ms** |
| **200** | **100.0%** | 100.0% | **30.61 ms** | **32.71 ms** |
| **400** | **100.0%** | 100.0% | **166.68 ms** | **176.93 ms** |

### Compound Fault Hypothesis Disambiguation
Under a true physical compound shift (mass shift $m_1 = 2.2$ kg + damping $b_2 = 0.9$ Ns/m):

| Hypothesis Tested | Proposed Mechanism | Status | Action $dCor$ | State $dCor$ | Diagnosis |
|---|---|---|---|---|---|
| `H1_nominal` | Nominal Dynamics | **FALSIFIED** | 0.3902 | 0.5049 | Action-conditioned residual shift detected ($p < 0.001$) |
| `H2_mass_only` | Mass Shift Only | **FALSIFIED** | 0.3915 | 0.8082 | Action & state dependency persists ($p < 0.001$) |
| `H3_friction_only` | Friction Shift Only | **FALSIFIED** | 0.3172 | 0.4426 | Action-conditioned residual shift detected ($p < 0.001$) |
| `H4_true_compound` | Mass + Friction | **VALID** | 0.2701 | 0.2728 | Residuals white and independent ($p = 0.48$) |

Full experimental setup and derivation in [docs/REPORT.md](docs/REPORT.md) and [IMPROVEMENT_LOG.md](IMPROVEMENT_LOG.md).

---

## Quickstart

### Installation
```bash
git clone https://github.com/Ananthapadmanabhan333/residual-falsification-engine.git
cd residual-falsification-engine
pip install -e ".[dev]"
```

### Python API Usage
```python
import numpy as np
from residual_falsification import (
    ResidualFalsificationEngine,
    ModularArmDynamics,
    Hypothesis,
    ShiftType,
    EngineConfig
)

# 1. Initialize engine
engine = ResidualFalsificationEngine(EngineConfig(alpha=0.01))

# 2. Ingest observed transitions from robot/sensor
# engine.ingest_batch(samples)

# 3. Evaluate single candidate adapted model
candidate_model = ModularArmDynamics(b1=0.5)
hypo = Hypothesis("h_friction", "Joint 1 friction shift", ShiftType.SINGLE_PARAMETER)

result = engine.evaluate_hypothesis(hypo, candidate_model)
print(f"Status: {result.status.value}")
print(f"P-value: {result.overall_p_value:.4f}")
print(f"Diagnosis: {result.recommendation}")
print(f"Serialized JSON: {result.to_dict()}")

# 4. Rank multiple competing hypotheses
hypotheses_and_models = [
    (Hypothesis("h1", "Nominal", ShiftType.SINGLE_PARAMETER), ModularArmDynamics()),
    (Hypothesis("h2", "Friction only", ShiftType.SINGLE_PARAMETER), ModularArmDynamics(b1=0.5)),
    (Hypothesis("h3", "Compound fault", ShiftType.COMPOUND_FAULT), ModularArmDynamics(m1=2.0, b2=0.8)),
]
ranked = engine.rank_hypotheses(hypotheses_and_models)
best_hypo, best_result = ranked[0]
print(f"Most plausible hypothesis: {best_hypo.hypothesis_id} ({best_result.status.value})")
```

### Running Tests and Benchmarks
```bash
# Run test suite
pytest tests -v

# Run reproducible benchmark
python benchmarks/run_benchmark.py
```

### Docker
```bash
docker build -t residual-falsification-engine .
docker run --rm residual-falsification-engine
```

---

## License
MIT License. Created by [Ananthapadmanabhan DS](mailto:padmanabhan086@gmail.com).
