from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Callable, Deque, Dict, List, Optional
from .anomaly_engine import DetectionVerdict
#from .ddos_filter import DDoSReport, IPReputationDB
import enum
import json
import os
import time

class AlertLevel(enum.IntEnum):
    INFO = 1
    ELEVATED = 2
    CRITICAL = 3

@dataclass
class Alert:
    alert_id: str
    timestamp: float
    level: AlertLevel
    title: str
    detail: str
    attack_type: str
    score: float
    actions_taken: List[str] = field(default_factory=list)

class FileAlertSink:
    #Persists every alert as JSONL

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def emit(self, alert: Alert) -> None:
        record = asdict(alert)
        record["level"] = int(alert.level)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

class CallbackAlertSink:
    #Pushes alerts to an operator-provided callback

    def __init__(self, callback: Callable[[Alert], None]):
        self.callback = callback

    def emit(self, alert: Alert) -> None:
        self.callback(alert)

class AlertManager:
    #Deduplicates, escalates alerts

    def __init__(self, sinks: Optional[List] = None, dedup_window: float = 120.0):
        self.sinks = sinks or []
        self.dedup_window = dedup_window
        self._recent: Dict[str, float] = {}
        self._repeat_count: Dict[str, int] = {}
        self._counter = 0
        self._history: Deque[Alert] = deque(maxlen=5000)

    def raise_alert(self, title: str, detail: str, level: AlertLevel, attack_type: str, score: float, actions: Optional[List[str]] = None) -> Optional[Alert]:
        now = time.time()
        signature = f"{title}|{attack_type}"
        last_seen = self._recent.get(signature, 0.0)
        if now - last_seen < self.dedup_window:
            self._repeat_count[signature] = self._repeat_count.get(signature, 0) + 1
            if self._repeat_count[signature] >= 5 and level < AlertLevel.CRITICAL:
                level = AlertLevel(int(level) + 1)
                self._repeat_count[signature] = 0
            else:
                return None

        self._recent[signature] = now
        self._counter += 1
        alert = Alert(
            alert_id=f"ALR-{self._counter:05d}",
            timestamp=now,
            level=level,
            title=title,
            detail=detail,
            attack_type=attack_type,
            score=round(score, 3),
            actions_taken=actions or [],
        )
        self._history.append(alert)
        for sink in self.sinks:
            sink.emit(alert)
        return alert

class ScalingLockdown:
    #Freezes auto-scaling decisions during an active attack so spoofed signals cannot trigger over/under-provisioning

    def __init__(self, default_ttl: float = 300.0):
        self.defautl_ttl = default_ttl
        self._engaged_at: Optional[float] = None
        self._ttl = default_ttl
        self._reason = ""
        self._frozen_capacity: Optional[int] = None
        self.engagement_log: Deque[Dict] = deque(maxlen=1000)

    def engage(self, reason: str, current_capacity: int, ttl: Optional[float] = None) -> None:
        self._engaged_at = time.time()
        self._ttl = ttl or self.defautl_ttl
        self._reason = reason
        self._frozen_capacity = current_capacity
        self.engagement_log.append(
            {"event": "engaged", "timestamp": self._engaged_at, "reason": reason, "frozen_capacity": current_capacity}
        )

    def release(self) -> None:
        if self._engaged_at is not None:
            self.engagement_log.append(
                {"event": "released", "timestamp": time.time(), "reason": self._reason}
            )
        self._engaged_at = None
        self._reason = ""
        self._frozen_capacity = None

    def is_active(self) -> bool:
        if self._engaged_at is None:
            return False
        if time.time() - self._engaged_at > self._ttl:
            self.release()
            return False
        return True

    @property
    def frozen_capacity(self) -> Optional[int]:
        return self._frozen_capacity

class FallbackPolicy:
    #Deterministic proportional controller

    def __init__(self, target_utilization: float = 0.7, max_step_fraction: float = 0.1):
        self.target = target_utilization
        self.max_step = max_step_fraction

    def recommend(self, current_capacity: int, current_load: float, capacity_per_unit: float) -> int:
        if capacity_per_unit <= 0:
            return current_capacity
        needed = int(round(current_load / (self.target * capacity_per_unit)))
        delta = needed - current_capacity
        max_delta = max(1, int(current_capacity * self.max_step))
        delta = int(max(-max_delta, min(max_delta, delta)))
        return max(1, current_capacity + delta)

class ResponseOrchestrator:
    #Executes the response playbook for each confirmed detection
    
    def __init__(self, alert_manager: AlertManager, reputation, lockdown: Optional[ScalingLockdown] = None):
        self.alerts = alert_manager
        self.reputation = reputation
        self.lockdown = lockdown or ScalingLockdown()
        self.fallback = FallbackPolicy()

    def handle(self, verdict: DetectionVerdict, ddos_report, current_capacity: int) -> List[str]:
        actions: List[str] = []

        if ddos_report is not None:
            for flow_verdict in ddos_report.verdicts:
                if flow_verdict.quarantined:
                    actions.append(f"quarantined_ip:{flow_verdict.src_ip}")
        
        if not verdict.is_anomaly:
            return actions
        
        level = AlertLevel.CRITICAL if verdict.score >= 0.8 else AlertLevel.ELEVATED
        if verdict.attack_type == "load_suppression":
            level = AlertLevel.CRITICAL
        
        if not self.lockdown.is_active():
            self.lockdown.engage(
                reason=f"{verdict.attack_type} (score {verdict.score:.2f})",
                current_capacity=current_capacity,
            )
            actions.append(f"scaling_lockdown_engaged:capacity_frozen_at_{current_capacity}")

        finding_summary = "; ".join(f.detail for f in verdict.findings[:3]) or "composite anomaly"
        self.alerts.raise_alert(
            title=f"Load-spoofing detected: {verdict.attack_type}",
            detail=finding_summary,
            level=level,
            attack_type=verdict.attack_type,
            score=verdict.score,
            actions=actions,
        )
        return actions

    def maybe_release_lockdown(self, recent_verdicts: List[DetectionVerdict], clean_steps: int = 20) -> bool:
        if not self.lockdown.is_active():
            return False
        if len(recent_verdicts) >= clean_steps and all(not v.is_anomaly for v in recent_verdicts[-clean_steps:]):
            self.lockdown.release()
            self.alerts.raise_alert(
                title="Scaling lockdown released",
                detail=f"{clean_steps} consecutive clean analysis windows; RL agent re-enabled",
                level=AlertLevel.INFO,
                attack_type="recovery",
                score=0.0,
            )
            return True
        return False