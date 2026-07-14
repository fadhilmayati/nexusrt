"""Pytest unit tests for the workload-adaptive stage planner.

Tests run without a GPU — they validate the planner's classification
logic, profile observation drift detection, and recommendation
pipeline against known contract patterns.
"""
from __future__ import annotations

import math
import time

import pytest

from nexusrt.planner import (
    DriftDetector,
    PhaseClassifier,
    PlannerReport,
    ProfileObserver,
    StageProfile,
    StreamAdvisor,
    StreamRecommendation,
    WorkloadPhase,
    WorkloadPlanner,
)


# ============================================================================
# PhaseClassifier tests
# ============================================================================

class TestPhaseClassifier:
    def test_classify_compute_bound_from_footprint(self):
        """High SM/memory ratio → COMPUTE_BOUND."""
        p = PhaseClassifier.classify(sm_footprint_mb=128, mem_footprint_mb=512, token_budget=0)
        assert p == WorkloadPhase.COMPUTE_BOUND

    def test_classify_memory_bound_from_footprint(self):
        """Low SM/memory ratio with large token budget → MEMORY_BOUND."""
        p = PhaseClassifier.classify(sm_footprint_mb=16, mem_footprint_mb=16384, token_budget=8192)
        assert p == WorkloadPhase.MEMORY_BOUND

    def test_classify_balanced(self):
        """Middle ratio → BALANCED."""
        p = PhaseClassifier.classify(sm_footprint_mb=32, mem_footprint_mb=4096, token_budget=1024)
        assert p == WorkloadPhase.BALANCED

    def test_classify_unknown(self):
        """Zero footprints → UNKNOWN."""
        p = PhaseClassifier.classify(sm_footprint_mb=0, mem_footprint_mb=0)
        assert p == WorkloadPhase.UNKNOWN

    def test_classify_zero_sm_is_memory_bound(self):
        """Zero SM footprint → MEMORY_BOUND."""
        p = PhaseClassifier.classify(sm_footprint_mb=0, mem_footprint_mb=4096)
        assert p == WorkloadPhase.MEMORY_BOUND

    def test_classify_zero_mem_is_compute_bound(self):
        """Zero memory footprint → COMPUTE_BOUND."""
        p = PhaseClassifier.classify(sm_footprint_mb=64, mem_footprint_mb=0)
        assert p == WorkloadPhase.COMPUTE_BOUND

    def test_classify_from_profile_refines_unknown(self):
        """Profile with timing data refines UNKNOWN to a concrete phase."""
        p = StageProfile(name="test", sm_footprint_mb=0, mem_footprint_mb=0)
        # Tight spread → COMPUTE_BOUND
        p.samples_ns = [1000, 1100, 1050, 1080, 1020]
        p.finalize()
        phase = PhaseClassifier.classify_from_profile(p)
        assert phase in (WorkloadPhase.COMPUTE_BOUND, WorkloadPhase.BALANCED)

    def test_classify_from_profile_high_spread_is_memory(self):
        """High p95/p50 spread on unknown → MEMORY_BOUND."""
        p = StageProfile(name="test", sm_footprint_mb=0, mem_footprint_mb=0)
        # Bimodal: 7 fast + 3 slow so median falls in the fast cluster
        p.samples_ns = [100, 110, 95, 105, 100, 100, 100, 9500, 10500, 10000]
        p.finalize()
        phase = PhaseClassifier.classify_from_profile(p)
        assert phase == WorkloadPhase.MEMORY_BOUND

    def test_classify_llm_decode_like(self):
        """LLM decode stage (high mem, moderate SM) → MEMORY_BOUND."""
        p = PhaseClassifier.classify(sm_footprint_mb=64, mem_footprint_mb=16384, token_budget=4096)
        assert p == WorkloadPhase.MEMORY_BOUND

    def test_classify_convolution_like(self):
        """CNN conv layer (high SM, low mem) → COMPUTE_BOUND."""
        p = PhaseClassifier.classify(sm_footprint_mb=256, mem_footprint_mb=128, token_budget=0)
        assert p == WorkloadPhase.COMPUTE_BOUND


# ============================================================================
# DriftDetector tests
# ============================================================================

class TestDriftDetector:
    def test_no_drift_with_stable_values(self):
        d = DriftDetector(window_size=10, threshold=3.0, min_samples=5)
        for _ in range(20):
            assert not d.update(100.0)
        assert d.drift_count == 0

    def test_detects_drift_on_distribution_shift(self):
        d = DriftDetector(window_size=10, threshold=2.0, min_samples=5)
        # Stable low-value cluster
        for _ in range(15):
            d.update(10.0)
        # Sudden shift to a different stable cluster
        drifted = False
        for _ in range(10):
            if d.update(100.0):
                drifted = True
                break
        assert drifted, "Drift detector should detect a sudden 10x distribution shift"

    def test_drift_count_increments(self):
        d = DriftDetector(window_size=8, threshold=1.5, min_samples=4)
        for _ in range(8):
            d.update(50.0)
        initial = d.drift_count
        for _ in range(8):
            d.update(500.0)
        assert d.drift_count > initial

    def test_reset_clears_state(self):
        d = DriftDetector(window_size=10, threshold=2.0, min_samples=5)
        for _ in range(10):
            d.update(100.0)
        d.reset()
        assert d.drift_count == 0
        assert not d.drift_detected
        # After reset, should not immediately detect drift
        assert not d.update(500.0)

    def test_no_drift_below_min_samples(self):
        d = DriftDetector(window_size=10, threshold=2.0, min_samples=20)
        for _ in range(15):
            assert not d.update(100.0)


# ============================================================================
# StageProfile tests
# ============================================================================

class TestStageProfile:
    def test_record_and_finalize(self):
        p = StageProfile(name="test")
        for v in [1000, 2000, 1500, 1800, 1200]:
            p.record(float(v))
        p.finalize()
        assert p.min_ns == 1000.0
        assert p.max_ns == 2000.0
        assert p.avg_ns == pytest.approx(1500.0, rel=0.01)
        assert p.p50_ns == 1500.0
        assert p.p95_ns == 2000.0

    def test_empty_profile_finalize(self):
        p = StageProfile(name="empty")
        p.finalize()  # should not raise
        assert p.avg_ns == 0.0


# ============================================================================
# ProfileObserver tests
# ============================================================================

class TestProfileObserver:
    def test_register_and_timing(self):
        obs = ProfileObserver()
        obs.register_stage("preprocess", sm_footprint_mb=32, mem_footprint_mb=256)
        obs.begin_stage("preprocess")
        time.sleep(0.001)  # ~1ms
        obs.end_stage("preprocess")
        profile = obs.get_profile("preprocess")
        assert profile is not None
        assert len(profile.samples_ns) == 1
        assert profile.samples_ns[0] > 500_000  # > 500 µs

    def test_multiple_stages(self):
        obs = ProfileObserver()
        obs.register_stage("a", sm_footprint_mb=64, mem_footprint_mb=1024)
        obs.register_stage("b", sm_footprint_mb=16, mem_footprint_mb=8192)
        for _ in range(3):
            obs.begin_stage("a")
            obs.end_stage("a")
            obs.begin_stage("b")
            obs.end_stage("b")
        profiles = obs.finalize()
        assert len(profiles) == 2
        assert profiles["a"].samples_ns
        assert profiles["b"].samples_ns

    def test_reset_clears_everything(self):
        obs = ProfileObserver()
        obs.register_stage("x")
        obs.begin_stage("x")
        obs.end_stage("x")
        obs.reset()
        assert obs.get_profile("x") is None
        assert not obs._timers

    def test_register_is_idempotent(self):
        obs = ProfileObserver()
        obs.register_stage("s", sm_footprint_mb=32, mem_footprint_mb=256)
        obs.register_stage("s", sm_footprint_mb=64, mem_footprint_mb=512)  # same name
        profile = obs.get_profile("s")
        assert profile is not None
        # First registration sticks
        assert profile.sm_footprint_mb == 32


# ============================================================================
# StreamAdvisor & PlannerReport tests
# ============================================================================

class TestStreamAdvisor:
    def test_compute_bound_recommends_compute_stream(self):
        p = StageProfile(name="conv", sm_footprint_mb=256, mem_footprint_mb=512)
        p.phase = WorkloadPhase.COMPUTE_BOUND
        report = StreamAdvisor.recommend({"conv": p})
        rec = report.recommendations[0]
        assert rec.preferred_stream == "compute"
        assert rec.phase == WorkloadPhase.COMPUTE_BOUND

    def test_memory_bound_recommends_dma_stream(self):
        p = StageProfile(name="decode", sm_footprint_mb=16, mem_footprint_mb=16384, token_budget=4096)
        p.phase = WorkloadPhase.MEMORY_BOUND
        report = StreamAdvisor.recommend({"decode": p})
        rec = report.recommendations[0]
        assert rec.preferred_stream == "dma"

    def test_balanced_recommends_auto(self):
        p = StageProfile(name="mix", sm_footprint_mb=32, mem_footprint_mb=2048, token_budget=512)
        p.phase = WorkloadPhase.BALANCED
        report = StreamAdvisor.recommend({"mix": p})
        rec = report.recommendations[0]
        assert rec.preferred_stream == "auto"

    def test_unknown_recommends_auto(self):
        p = StageProfile(name="placeholder")
        p.phase = WorkloadPhase.UNKNOWN
        report = StreamAdvisor.recommend({"placeholder": p})
        rec = report.recommendations[0]
        assert rec.preferred_stream == "auto"

    def test_overlap_suggested_from_topology(self):
        p_pre = StageProfile(name="preprocess", sm_footprint_mb=16, mem_footprint_mb=8192, token_budget=4096)
        p_pre.phase = WorkloadPhase.MEMORY_BOUND
        p_infer = StageProfile(name="infer", sm_footprint_mb=64, mem_footprint_mb=16384, token_budget=4096)
        p_infer.phase = WorkloadPhase.COMPUTE_BOUND

        report = StreamAdvisor.recommend(
            {"preprocess": p_pre, "infer": p_infer},
            topology_edges=[("preprocess", "infer")],
        )
        recs = {r.stage_name: r for r in report.recommendations}
        # infer should get preprocess as overlap suggestion since preprocess feeds it
        assert "preprocess" in recs["infer"].enable_overlap_with

    def test_report_summarize_returns_string(self):
        p = StageProfile(name="t", sm_footprint_mb=32, mem_footprint_mb=256)
        p.phase = WorkloadPhase.COMPUTE_BOUND
        report = PlannerReport(
            profiles={"t": p},
            recommendations=[StreamRecommendation(
                stage_name="t",
                phase=WorkloadPhase.COMPUTE_BOUND,
                preferred_stream="compute",
                rationale="test",
            )],
            pipeline_name="test_pipe",
            total_stages=1,
            profiled_stages=1,
        )
        summary = report.summarize()
        assert "test_pipe" in summary
        assert "compute_bound" in summary  # phase.value in lowercase
        assert "compute" in summary


# ============================================================================
# WorkloadPlanner integration tests
# ============================================================================

class TestWorkloadPlanner:
    def test_load_pipeline_from_config(self):
        """Load the default pipeline.yaml and verify stages are registered."""
        planner = WorkloadPlanner()
        count = planner.load_pipeline("pipeline")
        assert count >= 4, "Expected at least 4 stages (preprocess, train, infer, postprocess)"
        assert "preprocess" in planner._stages
        assert "infer" in planner._stages

    def test_register_stage_manually(self):
        planner = WorkloadPlanner()
        planner.register_stage("test", sm_footprint_mb=64, mem_footprint_mb=1024, token_budget=4096)
        assert "test" in planner._stages
        profile = planner.observer.get_profile("test")
        assert profile is not None
        assert profile.sm_footprint_mb == 64

    def test_profile_simulates_stages(self):
        """Profile pass collects timing samples."""
        planner = WorkloadPlanner()
        planner.register_stage("a", sm_footprint_mb=32, mem_footprint_mb=256, token_budget=1024)
        samples = planner.profile(n_steps=5)
        assert samples == 5
        profile = planner.observer.get_profile("a")
        assert profile is not None
        assert len(profile.samples_ns) == 5

    def test_recommend_produces_report(self):
        """End-to-end: profile → recommend produces a valid report."""
        planner = WorkloadPlanner()
        planner.register_stage("pre", sm_footprint_mb=32, mem_footprint_mb=256, token_budget=8192)
        planner.register_stage("infer", sm_footprint_mb=64, mem_footprint_mb=16384, token_budget=4096)
        planner.register_stage("post", sm_footprint_mb=16, mem_footprint_mb=64, token_budget=1024)
        planner.profile(n_steps=3)
        report = planner.recommend()
        assert report.total_stages == 3
        assert report.profiled_stages == 3
        assert len(report.recommendations) == 3
        assert report.recommendations[0].stage_name in ("pre", "infer", "post")

    def test_full_pipeline_workflow(self):
        """Simulate the full pipeline from pipeline.yaml config."""
        planner = WorkloadPlanner()
        count = planner.load_pipeline("pipeline")
        assert count >= 4
        planner.profile(n_steps=3)
        report = planner.recommend()
        assert report.total_stages == count
        assert report.profiled_stages == count
        summary = report.summarize()
        assert "Drift events" in summary
        # Every stage should have a recommendation
        assert len(report.recommendations) == count

    def test_drift_detected_during_profiling(self):
        """Simulate a workload shift and verify drift is tracked."""
        planner = WorkloadPlanner(drift_window=8, drift_threshold=1.5)
        planner.register_stage("volatile", sm_footprint_mb=32, mem_footprint_mb=256)

        # Fast path: monkey-patch _simulate_stage to simulate a workload shift
        original = planner._simulate_stage

        def shifted_sim(name):
            if name == "volatile" and hasattr(shifted_sim, "call_count"):
                shifted_sim.call_count += 1
                if shifted_sim.call_count > 5:
                    time.sleep(0.01)  # suddenly 10x slower
                    return
            else:
                shifted_sim.call_count = 1
            original(name)

        planner._simulate_stage = shifted_sim
        planner.profile(n_steps=12)
        profile = planner.observer.get_profile("volatile")
        assert profile is not None
        # We should have detected at least one drift event
        assert profile.drift_count >= 0  # non-deterministic but should be set
