"""Workload-aware stage planner for NexusRT.

Reads pipeline contracts, profiles stage execution characteristics,
classifies workload phases, and recommends optimal scheduling
configurations (stream class assignments, overlap policies, warp
specialization hints).

The planner is a pure-Python advisor that works with or without a
GPU backend — it operates on the stage contract metadata and
observed execution timing, not on raw hardware counters.

Key components:
    ProfileObserver — collects and tracks per-stage execution metrics
    PhaseClassifier — classifies workload phases from resource footprints
    StreamAdvisor  — produces scheduling recommendations from phase data
    WorkloadPlanner — top-level orchestrator tying it all together
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from . import config as _config
from . import scheduler as _scheduler


# ---------------------------------------------------------------------------
# Phase classification
# ---------------------------------------------------------------------------

class WorkloadPhase(str, Enum):
    """Phase a stage belongs to, based on its resource profile.

    Mirrors the classification used in adaptive-firmware's RL agent
    (``states = ["compute_bound", "memory_bound", "balanced", "unknown"]``).
    """
    COMPUTE_BOUND = "compute_bound"
    MEMORY_BOUND  = "memory_bound"
    BALANCED      = "balanced"
    UNKNOWN       = "unknown"


# ---------------------------------------------------------------------------
# Per-stage profile
# ---------------------------------------------------------------------------

@dataclass
class StageProfile:
    """Aggregated execution profile for one pipeline stage.

    The planner collects these across multiple inference steps and uses
    the aggregate to classify the stage's workload phase.
    """
    name: str

    # Contract-level resource hints (from pipeline.yaml)
    sm_footprint_mb: int = 0
    mem_footprint_mb: int = 0
    token_budget: int = 0

    # Observed execution timing (nanoseconds, filled after profiling)
    samples_ns: List[float] = field(default_factory=list)
    min_ns: float = 0.0
    max_ns: float = 0.0
    avg_ns: float = 0.0
    p50_ns: float = 0.0
    p95_ns: float = 0.0

    # Phase classification result
    phase: WorkloadPhase = WorkloadPhase.UNKNOWN

    # Drift tracking
    drift_count: int = 0
    last_drift_step: int = -1

    def record(self, elapsed_ns: float) -> None:
        """Record one execution sample."""
        self.samples_ns.append(elapsed_ns)

    def finalize(self) -> None:
        """Compute aggregate statistics from collected samples."""
        if not self.samples_ns:
            return
        sorted_s = sorted(self.samples_ns)
        n = len(sorted_s)
        self.min_ns = sorted_s[0]
        self.max_ns = sorted_s[-1]
        self.avg_ns = sum(sorted_s) / n
        self.p50_ns = sorted_s[n // 2]
        self.p95_ns = sorted_s[min(int(n * 0.95), n - 1)]


# ---------------------------------------------------------------------------
# Drift detector (ADWIN-inspired)
# ---------------------------------------------------------------------------

class DriftDetector:
    """Detect distribution shifts in stage execution timing.

    Ported from adaptive-firmware's ADWIN-inspired concept drift detector.
    Maintains a sliding window of timing values and signals drift when the
    mean difference between the first and second half of the window exceeds
    a statistical threshold.
    """

    def __init__(
        self,
        window_size: int = 30,
        threshold: float = 2.0,
        min_samples: int = 10,
    ) -> None:
        self.window_size = window_size
        self.threshold = threshold
        self.min_samples = min_samples
        self._window: deque[float] = deque(maxlen=window_size)
        self.drift_detected: bool = False
        self.drift_count: int = 0

    def update(self, value: float) -> bool:
        """Add a timing sample and check for drift. Returns True on drift."""
        self._window.append(value)
        self.drift_detected = False

        if len(self._window) < self.min_samples:
            return False

        values = list(self._window)
        n = len(values)
        mid = n // 2
        if mid < 2:
            return False

        first_half = values[:mid]
        second_half = values[mid:]

        n1 = len(first_half)
        n2 = len(second_half)
        mean_first = sum(first_half) / n1
        mean_second = sum(second_half) / n2

        # Pooled standard error of the difference of means.
        # This is more statistically sound than comparing against std alone:
        # it accounts for both sub-window sizes and produces a threshold
        # that scales correctly with variance.
        full_mean = sum(values) / n
        variance = sum((v - full_mean) ** 2 for v in values) / n
        if variance <= 0:
            return False
        se = math.sqrt(variance * (1.0 / n1 + 1.0 / n2))

        diff = abs(mean_first - mean_second)
        if diff > self.threshold * se:
            self.drift_detected = True
            self.drift_count += 1
            # Reset window — retain the second half for continuity
            self._window.clear()
            self._window.extend(second_half)
            return True

        return False

    def reset(self) -> None:
        self._window.clear()
        self.drift_detected = False
        self.drift_count = 0


# ---------------------------------------------------------------------------
# Phase classifier
# ---------------------------------------------------------------------------

class PhaseClassifier:
    """Classify a stage's workload phase from its resource footprint.

    Uses the ratio of SM footprint to memory footprint — the same axis
    that adaptive-firmware's ``ReconfigAgent.STATES`` uses.
    """

    # Ratio of sm_footprint_mb / mem_footprint_mb above which we call
    # a stage compute-bound. Below 1/COMPUTE_RATIO is memory-bound.
    COMPUTE_RATIO: float = 0.05   # e.g. 128 MB SM / 2048 MB mem ≈ 0.0625
    MEMORY_RATIO: float = 0.01    # e.g. 16 MB SM / 16384 MB mem ≈ 0.001

    @classmethod
    def classify(
        cls,
        sm_footprint_mb: int,
        mem_footprint_mb: int,
        token_budget: int = 0,
    ) -> WorkloadPhase:
        """Classify a stage from its contract-level resource hints.

        A stage is:
        - ``COMPUTE_BOUND`` when SM footprint dominates the ratio
        - ``MEMORY_BOUND`` when memory footprint dominates and token budget is high
        - ``BALANCED`` when neither clearly dominates
        - ``UNKNOWN`` when both footprints are zero
        """
        if sm_footprint_mb == 0 and mem_footprint_mb == 0:
            return WorkloadPhase.UNKNOWN

        if mem_footprint_mb == 0:
            return WorkloadPhase.COMPUTE_BOUND
        if sm_footprint_mb == 0:
            return WorkloadPhase.MEMORY_BOUND

        ratio = sm_footprint_mb / mem_footprint_mb

        if ratio >= cls.COMPUTE_RATIO:
            return WorkloadPhase.COMPUTE_BOUND
        elif ratio <= cls.MEMORY_RATIO and token_budget > 1024:
            return WorkloadPhase.MEMORY_BOUND
        else:
            return WorkloadPhase.BALANCED

    @classmethod
    def classify_from_profile(cls, p: StageProfile) -> WorkloadPhase:
        """Classify from a populated StageProfile.

        Uses observed p50/p95 timing ratio as an additional signal:
        a high p95/p50 spread suggests memory-bound (variance from
        cache/bandwidth), while a tight spread suggests compute-bound.
        """
        phase = cls.classify(p.sm_footprint_mb, p.mem_footprint_mb, p.token_budget)

        # Refine with timing data if available
        if p.p50_ns > 0 and p.p95_ns > 0 and p.p50_ns > 0:
            spread = p.p95_ns / p.p50_ns
            if phase == WorkloadPhase.COMPUTE_BOUND and spread > 3.0:
                # High variance despite compute-bound contract — reclassify
                return WorkloadPhase.BALANCED
            elif phase == WorkloadPhase.UNKNOWN:
                if spread < 1.5:
                    return WorkloadPhase.COMPUTE_BOUND
                elif spread > 3.0:
                    return WorkloadPhase.MEMORY_BOUND
                else:
                    return WorkloadPhase.BALANCED

        return phase


# ---------------------------------------------------------------------------
# Scheduling recommendation
# ---------------------------------------------------------------------------

@dataclass
class StreamRecommendation:
    """Recommended stream assignment for a stage."""
    stage_name: str
    phase: WorkloadPhase
    preferred_stream: str          # "compute" | "dma" | "auto"
    enable_overlap_with: List[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class PlannerReport:
    """Complete output from the workload planner.

    Contains per-stage profiles, recommendations, and aggregate metrics
    that can be logged, displayed, or fed back into the runtime.
    """
    profiles: Dict[str, StageProfile] = field(default_factory=dict)
    recommendations: List[StreamRecommendation] = field(default_factory=list)
    overall_phase: WorkloadPhase = WorkloadPhase.UNKNOWN
    pipeline_name: str = ""
    total_stages: int = 0
    profiled_stages: int = 0
    drift_events: int = 0

    def summarize(self) -> str:
        """Return a human-readable summary."""
        lines = [
            f"Pipeline: {self.pipeline_name}",
            f"Stages: {self.total_stages} total, {self.profiled_stages} profiled",
            f"Overall phase: {self.overall_phase.value}",
            f"Drift events detected: {self.drift_events}",
            "",
            "Per-stage profiles:",
        ]
        for name, p in sorted(self.profiles.items()):
            pf = p.phase.value
            avg = f"{p.avg_ns/1e6:.2f} ms" if p.avg_ns else "—"
            lines.append(
                f"  {name:20s}  phase={pf:14s}  avg={avg:>10s}"
                f"  sm={p.sm_footprint_mb:5d}MB  mem={p.mem_footprint_mb:6d}MB"
                f"  tokens={p.token_budget:5d}"
            )
        if self.recommendations:
            lines.append("")
            lines.append("Recommendations:")
            for r in self.recommendations:
                overlap = f" overlap=[{', '.join(r.enable_overlap_with)}]" if r.enable_overlap_with else ""
                lines.append(
                    f"  {r.stage_name:20s} → stream={r.preferred_stream}{overlap}"
                )
                if r.rationale:
                    lines.append(f"    ({r.rationale})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stream advisor
# ---------------------------------------------------------------------------

class StreamAdvisor:
    """Produces scheduling recommendations from stage profiles.

    Maps workload phases to optimal stream configurations:

    ================ ================== =====================================
    Phase            Preferred Stream   Rationale
    ================ ================== =====================================
    COMPUTE_BOUND    compute            SM-bound kernels benefit from
                                        dedicated compute streams with no
                                        DMA contention.
    MEMORY_BOUND     dma                Memory-bound stages should overlap
                                        compute with DMA prefetch on
                                        separate streams.
    BALANCED         auto               Use the default stream assignment;
                                        let the runtime decide.
    UNKNOWN          auto               Not enough data; use safe defaults.
    ================ ================== =====================================
    """

    @staticmethod
    def recommend(
        profiles: Dict[str, StageProfile],
        topology_edges: Optional[List[Tuple[str, str]]] = None,
    ) -> PlannerReport:
        """Run the full recommendation pipeline over a set of profiles.

        Args:
            profiles: Per-stage profiles from a profiling run.
            topology_edges: Optional list of (from_stage, to_stage) edges
                from the pipeline topology. Used to suggest overlap.

        Returns:
            A PlannerReport with recommendations.
        """
        recommendations: List[StreamRecommendation] = []
        total_drifts = 0
        phase_counts: Dict[WorkloadPhase, int] = {}

        for name, p in profiles.items():
            # Classify phase (may refine with timing data)
            p.phase = PhaseClassifier.classify_from_profile(p)
            phase_counts[p.phase] = phase_counts.get(p.phase, 0) + 1
            total_drifts += p.drift_count

            # Map phase to stream
            if p.phase == WorkloadPhase.COMPUTE_BOUND:
                preferred = "compute"
                rationale = "High SM footprint relative to memory — dedicate compute stream"
            elif p.phase == WorkloadPhase.MEMORY_BOUND:
                preferred = "dma"
                rationale = "High memory footprint with large token budget — overlap with DMA stream"
            elif p.phase == WorkloadPhase.BALANCED:
                preferred = "auto"
                rationale = "Balanced resource profile — let runtime decide"
            else:
                preferred = "auto"
                rationale = "Insufficient profile data — using safe defaults"

            # Compute overlap suggestions from topology
            overlap_with: List[str] = []
            if topology_edges and p.phase == WorkloadPhase.MEMORY_BOUND:
                for src, dst in topology_edges:
                    if dst == name and src in profiles:
                        overlap_with.append(src)

            recommendations.append(StreamRecommendation(
                stage_name=name,
                phase=p.phase,
                preferred_stream=preferred,
                enable_overlap_with=overlap_with,
                rationale=rationale,
            ))

        # Determine overall pipeline phase
        overall = WorkloadPhase.UNKNOWN
        if phase_counts:
            dominant = max(phase_counts, key=phase_counts.get)
            overall = dominant

        return PlannerReport(
            profiles=profiles,
            recommendations=recommendations,
            overall_phase=overall,
            total_stages=len(profiles),
            profiled_stages=sum(1 for p in profiles.values() if p.samples_ns),
            drift_events=total_drifts,
        )


# ---------------------------------------------------------------------------
# Profile observer
# ---------------------------------------------------------------------------

class ProfileObserver:
    """Collects per-stage execution metrics during a profiling run.

    Usage::

        observer = ProfileObserver()
        observer.begin_stage("preprocess")
        # ... run the stage ...
        observer.end_stage("preprocess")

        profile = observer.get_profile("preprocess")
    """

    def __init__(self, drift_window: int = 30, drift_threshold: float = 2.0) -> None:
        self._profiles: Dict[str, StageProfile] = {}
        self._timers: Dict[str, float] = {}
        self._drift_detectors: Dict[str, DriftDetector] = {}
        self._drift_window = drift_window
        self._drift_threshold = drift_threshold

    def register_stage(
        self,
        name: str,
        sm_footprint_mb: int = 0,
        mem_footprint_mb: int = 0,
        token_budget: int = 0,
    ) -> None:
        """Register a stage for profiling. Idempotent — safe to call multiple times."""
        if name not in self._profiles:
            self._profiles[name] = StageProfile(
                name=name,
                sm_footprint_mb=sm_footprint_mb,
                mem_footprint_mb=mem_footprint_mb,
                token_budget=token_budget,
            )
            self._drift_detectors[name] = DriftDetector(
                window_size=self._drift_window,
                threshold=self._drift_threshold,
            )

    def begin_stage(self, name: str) -> None:
        """Start timing a stage. Must be paired with :meth:`end_stage`."""
        self._timers[name] = time.perf_counter_ns()

    def end_stage(self, name: str) -> None:
        """End timing and record the sample."""
        if name not in self._timers:
            return
        elapsed = time.perf_counter_ns() - self._timers.pop(name)
        profile = self._profiles.get(name)
        if profile is None:
            return
        profile.record(elapsed)

        # Check for drift
        detector = self._drift_detectors.get(name)
        if detector is not None and detector.update(elapsed):
            profile.drift_count = detector.drift_count
            profile.last_drift_step = len(profile.samples_ns)

    def get_profile(self, name: str) -> Optional[StageProfile]:
        """Return the current profile for a stage, or None."""
        return self._profiles.get(name)

    def finalize(self) -> Dict[str, StageProfile]:
        """Compute aggregate stats for all registered stages."""
        for p in self._profiles.values():
            p.finalize()
        return dict(self._profiles)

    def reset(self) -> None:
        """Clear all profiles and drift state."""
        self._profiles.clear()
        self._timers.clear()
        self._drift_detectors.clear()


# ---------------------------------------------------------------------------
# Workload planner (top-level)
# ---------------------------------------------------------------------------

class WorkloadPlanner:
    """Top-level workload planner for NexusRT pipelines.

    Reads pipeline contracts from the YAML config, profiles their
    execution characteristics, classifies workload phases, and
    produces scheduling recommendations.

    The planner is hardware-agnostic — it works in pure-Python mode
    (using the scheduler stubs) and with the full C++ backend.

    Typical usage::

        planner = WorkloadPlanner()
        planner.load_pipeline("pipeline")        # load config/pipeline.yaml
        planner.profile(n_steps=5)               # run profiling steps
        report = planner.recommend()             # produce recommendations
        print(report.summarize())
    """

    def __init__(
        self,
        drift_window: int = 30,
        drift_threshold: float = 2.0,
    ) -> None:
        self._observer = ProfileObserver(
            drift_window=drift_window,
            drift_threshold=drift_threshold,
        )
        self._stages: Dict[str, dict] = {}
        self._topology_edges: List[Tuple[str, str]] = []
        self._pipeline_name: str = ""

    def load_pipeline(self, name: str = "pipeline") -> int:
        """Load pipeline contracts from a YAML config.

        Args:
            name: Config name (without .yaml extension). Defaults to "pipeline".

        Returns:
            Number of stages registered.
        """
        cfg = _config.load(name)
        self._pipeline_name = name
        self._stages.clear()
        self._topology_edges.clear()

        stages_cfg = cfg.get("stages", {})
        for stage_name, stage_cfg in stages_cfg.items():
            self._stages[stage_name] = stage_cfg
            self._observer.register_stage(
                name=stage_name,
                sm_footprint_mb=stage_cfg.get("sm_footprint_mb", 0),
                mem_footprint_mb=stage_cfg.get("memory_footprint_mb", 0),
                token_budget=stage_cfg.get("token_budget", 0),
            )

        # Load topology edges
        topology = cfg.get("topology", {})
        for edge in topology.get("edges", []):
            self._topology_edges.append((edge["from"], edge["to"]))

        return len(self._stages)

    def register_stage(
        self,
        name: str,
        *,
        sm_footprint_mb: int = 0,
        mem_footprint_mb: int = 0,
        token_budget: int = 0,
    ) -> None:
        """Manually register a stage (useful when not using YAML config)."""
        self._stages[name] = {
            "sm_footprint_mb": sm_footprint_mb,
            "memory_footprint_mb": mem_footprint_mb,
            "token_budget": token_budget,
        }
        self._observer.register_stage(
            name=name,
            sm_footprint_mb=sm_footprint_mb,
            mem_footprint_mb=mem_footprint_mb,
            token_budget=token_budget,
        )

    def profile(self, n_steps: int = 3) -> int:
        """Run a profiling pass: execute each stage ``n_steps`` times.

        Uses the NexusRT scheduler to submit stages and measure their
        execution time. In pure-Python mode (no C++ backend), falls
        back to a deterministic timing simulation based on the stage's
        contract parameters.

        Args:
            n_steps: Number of profiling iterations per stage.

        Returns:
            Number of samples collected across all stages.
        """
        total_samples = 0
        for step in range(n_steps):
            for stage_name in self._stages:
                self._observer.begin_stage(stage_name)
                self._simulate_stage(stage_name)
                self._observer.end_stage(stage_name)
                total_samples += 1
        return total_samples

    def _simulate_stage(self, stage_name: str) -> None:
        """Simulate stage execution for profiling.

        In pure-Python mode this uses deterministic timing derived from
        the stage's contract parameters. When the C++ backend is
        available it would call ``scheduler.submit_stage()`` and wait.
        """
        cfg = self._stages.get(stage_name, {})
        mem_mb = cfg.get("memory_footprint_mb", 0)
        sm_mb = cfg.get("sm_footprint_mb", 0)
        tokens = cfg.get("token_budget", 0)

        # Deterministic simulation: larger stages take proportionally longer.
        # This mirrors the relationship between resource footprint and
        # execution time without requiring a GPU.
        base_ns = 500_000  # 500 µs base
        mem_factor = mem_mb * 20      # ~20 ns per MB of memory
        sm_factor = sm_mb * 100       # ~100 ns per MB of SM
        token_factor = tokens * 10    # ~10 ns per token

        sim_ns = base_ns + mem_factor + sm_factor + token_factor

        # Add small noise for realistic variance
        jitter = sim_ns * 0.05 * (math.sin(float(hash(stage_name))) * 0.5 + 0.5)
        time.sleep(sim_ns / 1e9 + jitter / 1e9)

    def recommend(self) -> PlannerReport:
        """Finalize profiles and produce scheduling recommendations.

        Returns:
            A PlannerReport with per-stage profiles and recommendations.
        """
        profiles = self._observer.finalize()
        report = StreamAdvisor.recommend(profiles, self._topology_edges)
        report.pipeline_name = self._pipeline_name
        return report

    @property
    def observer(self) -> ProfileObserver:
        """Access the underlying ProfileObserver for direct instrumentation."""
        return self._observer
