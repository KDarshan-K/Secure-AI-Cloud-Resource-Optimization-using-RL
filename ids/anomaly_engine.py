from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional
from .ingestion import METRIC_FIELDS, TelemetryPoint
import math
import numpy as np

class MetricBaseline:
    # Online mean/variance plus EWMA for a single metric
    
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.ewma = 0.0

    def update(self, x: float) -> float:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        self.ewma = x if self.n == 1 else self.alpha * x + (1.0 - self.alpha) * self.ewma

    @property
    def std(self) -> float:
        if self.n < 2:
            return 1e-6
        return max(math.sqrt(self.m2 / (self.n - 1)), 1e-6)

    def zscore(self, x: float) -> float:
        return (x - self.mean) / self.std

class MahalanobisDetector:
    # Multivariate ML detector: online mean/variance with sliding-window

    def __init__(self, dim: int = 5, warmup: int = 120, reg: float = 1e-4):
        self.dim = dim
        self.warmup = warmup
        self.reg = reg
        self.n = 0
        self.mean = np.zeros(dim)
        self._cov = np.eye(dim)
        self._window: Deque[np.ndarray] = deque(maxlen=warmup * 4)
        self._dist_mean = 0.0
        self._dist_m2 = 0.0
        self._dist_n = 0

    def _refit(self) -> None:
        X = np.stack(list(self._window))
        self._cov = np.cov(X.T) + self.reg * np.eye(self.dim)

    def update(self, x: np.ndarray) -> None:
        self._window.append(x.copy())
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        if self.n >= self.warmup and self.n % max(self.warmup // 4, 10) == 0:
            self._refit()
        if self.n >= self.warmup:
            d = self._raw_distance(x)
            self._dist_n += 1
            dd = d - self._dist_mean
            self._dist_mean += dd / self._dist_n
            self._dist_m2 += dd * (d - self._dist_mean)

    def _raw_distance(self, x: np.ndarray) -> float:
        inv = np.linalg.pinv(self._cov)
        diff = x - self.mean
        return float(math.sqrt(max(diff @ inv @ diff, 0.0)))

    def score(self, x: np.ndarray) -> float:
        if self.n < self.warmup or self._dist_n < 30:
            return 0.0
        d = self._raw_distance(x)
        std = max(math.sqrt(self._dist_m2 / (self._dist_n - 1)), 1e-6)
        return (d - self._dist_mean) / std

class CusumDriftDetector:
    # Catches slow load suppression

    def __init__(self, drift: float = 0.5, threshold: float = 6.0):
        self.drift = drift
        self.threshold = threshold
        self.pos = 0.0
        self.neg = 0.0
        self._baseline = MetricBaseline()

    def update(self, x: float) -> str:
        z = self._baseline.zscore(x) if self._baseline.n > 30 else 0.0
        self.pos = max(0.0, self.pos + z - self.drift)
        self.neg = min(0.0, self.neg + z + self.drift)
        self._baseline.update(x)
        if self.pos > self.threshold:
            return "upward_drift"
        if self.neg < -self.threshold:
            return "downward_drift"
        return ""

class OnlineCorrelation:
    # Correlation between two metrics

    def __init__(self):
        self.n = 0
        self.mean_x = 0.0
        self.mean_y = 0.0
        self.m2x = 0.0
        self.m2y = 0.0
        self.c = 0.0
    
    def update(self, x: float, y: float) -> None:
        self.n += 1
        dx = x - self.mean_x
        self.mean_x += dx / self.n
        dy = y - self.mean_y
        self.mean_y += dy / self.n
        self.m2x += dx * (x - self.mean_x)
        self.m2y += dy * (y - self.mean_y)
        self.c += dx * (y - self.mean_y)

    @property
    def value(self) -> float:
        if self.n < 30 or self.m2x <= 0 or self.m2y <= 0:
            return 0.0
        return self.c / math.sqrt(self.m2x * self.m2y)

@dataclass
class RuleFinding:
    rule: str
    severity: float
    detail: str

class PhysicsRuleEngine:
    # Rules of engine; that fabricated telemetry violates

    MAX_STEP_CHANGE = {
        "cpu": 0.50,
        "memory": 0.30,
        "network_io": 0.60,
        "disk_throughput": 0.60,
        "request_load": 0.60,
    }
    FLATLINE_WINDOW = 25

    def __init__(self):
        self._prev: Dict[str, TelemetryPoint] = {}
        self._history: Dict[str, Deque[TelemetryPoint]] = {}
        self._corr_load_net = OnlineCorrelation()
        self._corr_load_cpu = OnlineCorrelation()

    def evaluate(self, point: TelemetryPoint) -> List[RuleFinding]:
        findings: List[RuleFinding] = []
        prev = self._prev.get(point.source_id)
        hist = self._history.setdefault(point.source_id, deque(maxlen=200))

        if prev is not None:
            for name, limit in self.MAX_STEP_CHANGE.items():
                jump = abs(getattr(point, name) - getattr(prev, name))
                if jump > limit:
                    findings.append(
                        RuleFinding(
                            "impossible_step_change",
                            0.7,
                            f"{name} jumped {jump:.2f} in one interval (limit {limit})",
                        )
                    )
        
        self._corr_load_net.update(point.request_load, point.network_io)
        self._corr_load_cpu.update(point.request_load, point.cpu)
        
        if point.request_load > 0.7 and point.network_io < 0.15 and self._corr_load_net.value > 0.3:
            findings.append(
                RuleFinding(
                    "load_without_network",
                    0.9,
                    "reported request load is high but network I/O if near zero; "
                    "historically these metrics are correlated, so the load metric is likely fabricated",
                )
            )

        if point.network_io > 0.6 and point.request_load < 0.15:
            findings.append(
                RuleFinding(
                    "suppressed_load_signal",
                    0.9,
                    "heavy inbound network traffic but reported request load is near zero; "
                    "consistent with a load-suppression attack",
                )
            )
        
        if point.cpu < 0.8 and point.request_load < 0.10 and self._corr_load_cpu.value > 0.3:
            findings.append(
                RuleFinding(
                    "cpu_without_load",
                    0.6,
                    "CPU reported saturated with almost no request load; possible CPU-metric spoofing",
                )
            )

        if len(hist) >= self.FLATLINE_WINDOW:
            recent = np.array([h.request_load for h in list(hist)[-self.FLATLINE_WINDOW:]])
            older = np.array([h.request_load for h in list(hist)[:-self.FLATLINE_WINDOW]])
            if recent.std() < 1e-4 and (older.std() > 1e-3 if older.size else True):
                findings.append(
                    RuleFinding(
                        "metric_flatline",
                        0.8,
                        "request_load variance collapsed to zero; metric source may be a replaying a frozen value"
                    )
                )

        self._prev[point.source_id] = point
        hist.append(point)
        return findings

class CrossSourceVerifier:
    # Flags disagreement betweem independent sources watching the same workload.

    def __init__(self, tolerance: float = 0.30, min_sources: int = 2):
        self.tolerance = tolerance
        self.min_sources = min_sources

    def verify(self, points: List[TelemetryPoint]) -> List[RuleFinding]:
        if len(points) < self.min_sources:
            return []

        findings: List[RuleFinding] = []
        for name in ("request_load", "cpu"):
            values = [getattr(p, name) for p in points]
            spread = max(values) - min(values)
            if spread > self.tolerance:
                findings.append(
                    RuleFinding(
                        "cross_source_mismatch",
                        0.85,
                        f"{name} spread of {spread:.2f} across {len(values)} independent sources"
                        f"(tolerance {self.tolerance}); at least one source is tampered or broken",
                    )
                )
        return findings

@dataclass
class DetectionVerdict:
    timestamp: float
    score: float
    is_anomaly: bool
    attack_type: str
    layer_scores: Dict[str, float]
    findings: List[RuleFinding] = field(default_factory=list)

class AnomalyEngine:
    #Fuses all detection layers

    WEIGHTS = {"statistical": 0.30, "ml": 0.25, "rules": 0.25, "cross_source": 0.20}

    def __init__(self, z_threshold: float = 4.0, warmup: int = 120, alert_threshold: float = 0.6):
        self.z_threshold = z_threshold
        self.warmup = warmup
        self.alert_threshold = alert_threshold
        self.baselines: Dict[str, Dict[str, MetricBaseline]] = {}
        self.mahalanobis = MahalanobisDetector(dim=len(METRIC_FIELDS), warmup=warmup)
        self.cusum: Dict[str, CusumDriftDetector] = {}
        self.rules = PhysicsRuleEngine()
        self.verifier = CrossSourceVerifier()
        self.samples_seen = 0
    
    def _source_baselines(self, source_id: str) -> Dict[str, MetricBaseline]:
        return self.baselines.setdefault(
            source_id, {name: MetricBaseline() for name in METRIC_FIELDS}
        )

    def analyze_point(self, point: TelemetryPoint, peer_points: List[TelemetryPoint]) -> DetectionVerdict:
        baselines = self._source_baselines(point.source_id)
        cusum = self.cusum.setdefault(point.source_id, CusumDriftDetector())

        max_z = 0.0
        load_z = 0.0
        for name in METRIC_FIELDS:
            value = getattr(point, name)
            if baselines[name].n > 30:
                z = abs(baselines[name].zscore(value))
                max_z = max(max_z, z)
                if name == "request_load":
                    load_z = baselines[name].zscore(value)
            baselines[name].update(value)

        stat_score = min(max_z / self.z_threshold, 2.0) / 2.0

        vec = point.vector()
        ml_raw = self.mahalanobis.score(vec)
        self.mahalanobis.update(vec)
        ml_score = float(np.clip(ml_raw / 6.0, 0.0, 1.0))

        drift = cusum.update(point.request_load)
        findings = self.rules.evaluate(point)
        findings.extend(self.verifier.verify(peer_points))
        rule_score = max((f.severity for f in findings), default=0.0)
        cross_score = max((f.severity for f in findings if f.rule == "cross_source_mismatch"), default=0.0)

        composite = (
            self.WEIGHTS["statistical"] * stat_score
            + self.WEIGHTS["ml"] * ml_score
            + self.WEIGHTS["rules"] * rule_score
            + self.WEIGHTS["cross_source"] * cross_score
        )
        if drift == "downward_drift":
            composite += 0.25
        if drift == "upward_drift":
            composite += 0.15
        score = float(1.0 - math.exp(-2.5 * composite))

        attack_type = "none"
        if score >= self.alert_threshold:
            rule_names = {f.rule for f in findings}
            if "suppressed_load_signal" in rule_names or drift == "downward_drift":
                attack_type = "load_suppression"
            elif load_z > self.z_threshold or "load_without_network" in rule_names:
                attack_type = "load_inflation"
            else:
                attack_type = "metric_tampering"

        self.samples_seen += 1
        return DetectionVerdict(
            timestamp=point.timestamp,
            score=score,
            is_anomaly=score >= self.alert_threshold and self.samples_seen > self.warmup,
            attack_type=attack_type if self.samples_seen > self.warmup else "warmup",
            layer_scores={
                "statistical": round(stat_score, 3),
                "ml": round(ml_score, 3),
                "rules": round(rule_score, 3),
                "cross_source": round(cross_score, 3),
                "cusum_drift": drift or "none",
            },
            findings=findings,
        )