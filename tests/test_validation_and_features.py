import json
import sys
from pathlib import Path
import numpy as np
import pytest

# Ensure repo root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from residual_falsification.types import (
    TransitionSample,
    Hypothesis,
    ShiftType,
    FalsificationStatus,
    TestStatistic,
    FalsificationResult,
    EngineConfig,
)
from residual_falsification.statistics import (
    distance_covariance,
    distance_correlation,
    compute_distance_matrix,
    double_center,
    permutation_distance_independence_test,
    hotelling_t2_zero_mean_test,
    portmanteau_whiteness_test,
)
from residual_falsification.models import ModularArmDynamics
from residual_falsification.engine import ResidualFalsificationEngine
from benchmarks.run_benchmark import run_comprehensive_benchmark


class TestSerialization:
    def test_transition_sample_to_dict(self):
        sample = TransitionSample(
            state=np.array([0.1, 0.2]),
            action=np.array([1.0]),
            next_state=np.array([0.15, 0.25]),
            timestamp=0.05,
            metadata={"source": "sim"}
        )
        d = sample.to_dict()
        assert d["state"] == [0.1, 0.2]
        assert d["action"] == [1.0]
        assert d["next_state"] == [0.15, 0.25]
        assert d["timestamp"] == 0.05
        assert d["metadata"] == {"source": "sim"}
        # Must be JSON serializable
        encoded = json.dumps(d)
        assert "0.15" in encoded

    def test_hypothesis_to_dict(self):
        hypo = Hypothesis(
            hypothesis_id="h1",
            description="Mass increase",
            shift_type=ShiftType.SINGLE_PARAMETER,
            parameters={"m1": 2.0},
            prior_probability=0.8
        )
        d = hypo.to_dict()
        assert d["hypothesis_id"] == "h1"
        assert d["shift_type"] == "SINGLE_PARAMETER"
        assert d["parameters"]["m1"] == 2.0
        assert json.dumps(d)

    def test_falsification_result_to_dict(self):
        test_stat = TestStatistic(
            test_name="dummy_test",
            statistic_value=1.5,
            p_value=0.2,
            threshold=0.01,
            rejected=False,
            degrees_of_freedom=2,
            details={"notes": "sample test"}
        )
        res = FalsificationResult(
            hypothesis_id="h1",
            status=FalsificationStatus.VALID,
            overall_p_value=0.25,
            significance_level=0.01,
            sample_count=50,
            test_statistics=[test_stat],
            residual_mean=np.array([0.01, -0.02]),
            residual_cov=np.eye(2) * 0.001,
            action_residual_dependence_score=0.12,
            state_residual_dependence_score=0.14,
            recommendation="Hypothesis is consistent with observed transitions.",
            execution_time_ms=8.5
        )
        d = res.to_dict()
        assert d["status"] == "VALID"
        assert len(d["test_statistics"]) == 1
        assert isinstance(d["residual_mean"], list)
        assert isinstance(d["residual_cov"], list)
        encoded = json.dumps(d)
        assert "Hypothesis is consistent" in encoded


class TestStatisticsValidation:
    def test_distance_correlation_helper(self):
        rng = np.random.RandomState(42)
        x = rng.randn(40, 2)
        y = rng.randn(40, 2)
        dcor = distance_correlation(x, y)
        assert 0.0 <= dcor <= 1.0

    def test_distance_covariance_1d_input(self):
        rng = np.random.RandomState(42)
        x = rng.randn(30)
        y = rng.randn(30)
        dcov, dcor, dvar_x = distance_covariance(x, y)
        assert dcov >= 0.0
        assert 0.0 <= dcor <= 1.0

    def test_mismatched_sample_sizes_raises_error(self):
        x = np.random.randn(20, 2)
        y = np.random.randn(25, 2)
        with pytest.raises(ValueError, match="Sample count mismatch"):
            distance_covariance(x, y)

    def test_nan_inf_inputs_raise_error(self):
        x = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
        y = np.random.randn(4, 2)
        with pytest.raises(ValueError, match="contain NaN or Inf"):
            distance_covariance(x, y)

        x_inf = np.array([[1.0, np.inf], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
        with pytest.raises(ValueError, match="contain NaN or Inf"):
            distance_covariance(x_inf, y)

    def test_hotelling_t2_1d_input_and_nan(self):
        res_1d = np.random.randn(40)
        test_res = hotelling_t2_zero_mean_test(res_1d)
        assert not test_res.rejected

        with pytest.raises(ValueError, match="NaN or Inf"):
            hotelling_t2_zero_mean_test(np.array([1.0, np.nan, 2.0, 3.0]))

    def test_portmanteau_1d_input_and_nan(self):
        res_1d = np.random.randn(50)
        test_res = portmanteau_whiteness_test(res_1d, max_lag=2)
        assert not test_res.rejected

        with pytest.raises(ValueError, match="NaN or Inf"):
            portmanteau_whiteness_test(np.array([1.0, np.nan, 2.0, 3.0]))


class TestModelValidation:
    def test_positive_masses_enforced(self):
        with pytest.raises(ValueError, match="Link masses must be positive"):
            ModularArmDynamics(m1=0.0)
        with pytest.raises(ValueError, match="Link masses must be positive"):
            ModularArmDynamics(m2=-0.5)

    def test_positive_lengths_enforced(self):
        with pytest.raises(ValueError, match="Link lengths must be positive"):
            ModularArmDynamics(l1=0.0)
        with pytest.raises(ValueError, match="Link lengths must be positive"):
            ModularArmDynamics(l2=-1.0)

    def test_positive_dt_enforced(self):
        with pytest.raises(ValueError, match="time step dt must be positive"):
            ModularArmDynamics(dt=-0.01)

    def test_non_negative_friction_and_noise(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            ModularArmDynamics(b1=-0.1)
        with pytest.raises(ValueError, match="cannot be negative"):
            ModularArmDynamics(noise_std=-0.05)


class TestEngineBatchAndRanking:
    def test_invalid_sample_ingestion(self):
        engine = ResidualFalsificationEngine()
        with pytest.raises(TypeError, match="Expected TransitionSample"):
            engine.ingest_sample({"state": [0, 0]})

        with pytest.raises(ValueError, match="NaN"):
            bad_sample = TransitionSample(
                state=np.array([np.nan, 0]),
                action=np.array([0, 0]),
                next_state=np.array([0, 0])
            )
            engine.ingest_sample(bad_sample)

    def test_empty_buffer_extraction(self):
        engine = ResidualFalsificationEngine()
        s, a, ns = engine.extract_arrays()
        assert s.shape == (0, 0)
        assert a.shape == (0, 0)
        assert ns.shape == (0, 0)

    def test_clear_buffer(self):
        engine = ResidualFalsificationEngine()
        sample = TransitionSample(
            state=np.array([0.0, 0.0]),
            action=np.array([0.0]),
            next_state=np.array([0.0, 0.0])
        )
        engine.ingest_sample(sample)
        assert engine.sample_count == 1
        engine.clear_buffer()
        assert engine.sample_count == 0

    def test_batch_evaluation_and_ranking(self):
        true_arm = ModularArmDynamics(m1=2.0, b2=0.5, noise_std=0.005)
        engine = ResidualFalsificationEngine(EngineConfig(min_samples=25, bootstrap_permutations=80))

        # Generate trajectory
        state = np.array([0.0, 0.0, 0.0, 0.0])
        rng = np.random.RandomState(42)
        for t in range(40):
            action = np.array([np.sin(0.1 * t), np.cos(0.1 * t)])
            next_state = true_arm.step_environment(state, action, rng=rng)
            engine.ingest_sample(TransitionSample(state, action, next_state))
            state = next_state

        correct_model = ModularArmDynamics(m1=2.0, b2=0.5)
        wrong_model_1 = ModularArmDynamics(m1=1.0, b2=0.1)
        wrong_model_2 = ModularArmDynamics(m1=3.5, b2=1.5)

        pairs = [
            (Hypothesis("h_wrong1", "Nominal", ShiftType.SINGLE_PARAMETER), wrong_model_1),
            (Hypothesis("h_correct", "True compound", ShiftType.COMPOUND_FAULT), correct_model),
            (Hypothesis("h_wrong2", "Overestimated", ShiftType.COMPOUND_FAULT), wrong_model_2),
        ]

        batch_results = engine.evaluate_hypotheses_batch(pairs)
        assert len(batch_results) == 3

        ranked = engine.rank_hypotheses(pairs)
        assert len(ranked) == 3
        # Top ranked hypothesis must be h_correct
        top_hypo, top_result = ranked[0]
        assert top_hypo.hypothesis_id == "h_correct"
        assert top_result.status == FalsificationStatus.VALID


class TestBenchmarkCLI:
    def test_run_comprehensive_benchmark_smoke(self, tmp_path):
        results = run_comprehensive_benchmark(
            sample_sizes=[25],
            num_trials=2,
            output_dir=str(tmp_path)
        )
        assert "timestamp" in results
        assert len(results["sample_size_eval"]) == 1
        assert (tmp_path / "results.json").exists()
        assert (tmp_path / "BENCHMARK_REPORT.md").exists()
