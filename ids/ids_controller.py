from __future__ import annotations
from .alerting import AlertManager, CallbackAlertSink, FileAlertSink, ResponseOrchestrator, ScalingLockdown
from .anomaly_engine import AnomalyEngine, DetectionVerdict
from .ddos_filter import DDosDifferentiator, DDoSReport
from .forensics import ForensicAnalyzer, IncidentRecorder, ThreatModelUpdater
from .ingestion import AgentEvent, IngestionPipeline, SourceAuthenticator, TelemetryPoint, TrafficFlowMeta
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional
import os
import time

@dataclass
class IDSOutcome:
    timestamp: float
    verdicts: List[DetectionVerdict] = field(default_factory=list)
    ddos_report: Optional[DDoSReport] = None
    actions: List[str] = field(default_factory=list)
    scaling_allowed: bool = True
    cleaned_load_factor: float = 1.0
    incident_open: bool = False

class LoadSpoofingIDS:
    #Facade over the full IDS stack

    def __init__(self, source_secrets: Dict[str, str], state_dir: str = "ids_state", warmup: int = 120, alert_callback=None, lockdown_ttl: float = 300.0):
        self.state_dir = state_dir
        os.makedirs(state_dir, exist_ok=True)

        self.pipeline = IngestionPipeline(SourceAuthenticator(source_secrets))
        self.engine = AnomalyEngine(warmup=warmup)
        self.ddos = DDosDifferentiator()
        self.recorder = IncidentRecorder(os.path.join(state_dir, "incidents.jsonl"))
        self.analyzer = ForensicAnalyzer(self.recorder)
        self.thread_model = ThreatModelUpdater(os.path.join(state_dir, "threat_model.json"))

        sinks = [FileAlertSink(os.path.join(state_dir, "alerts.jsonl"))]
        if alert_callback is not None:
            sinks.append(CallbackAlertSink(alert_callback))
        self.alert_manager = AlertManager(sinks=sinks)
        self.lockdown = ScalingLockdown(default_ttl=lockdown_ttl)
        self.responder = ResponseOrchestrator(self.alert_manager, self.ddos.reputation, self.lockdown)

        self.ddos.reputation.import_state(self.thread_model.state["ip_reputation"])
        self.ddos.inspector.known_bad_hashes.update(self.thread_model.state["malicious_payload_hashes"])
        self._recent_verdicts: Deque[DetectionVerdict] = deque(maxlen=200)
        self._flow_accumulator: List[TrafficFlowMeta] = []
        self._incident_open = False

    def ingest_metrics(self, source_id, raw, timestamp, token) -> Optional[TelemetryPoint]:
        return self.pipeline.ingest_metrics(source_id, raw, timestamp, token)

    def ingest_flow(self, flow: TrafficFlowMeta) -> None:
        self.pipeline.ingest_flow(flow)
        self.ddos.observe(flow)
        self._flow_accumulator.append(flow)

    def ingest_agent_event(self, event: AgentEvent) -> None:
        self.pipeline.ingest_agent_event(event)

    def train_traffic_baseline(self) -> None:
        self.ddos.learn_baseline()

    def analyze(self, current_capacity: int) -> IDSOutcome:
        now = time.time()
        outcome = IDSOutcome(timestamp=now)

        points = self.pipeline.latest_per_source()
        for point in points:
            verdict = self.engine.analyze_point(point, peer_points=points)
            outcome.verdicts.append(verdict)
            self._recent_verdicts.append(verdict)

        if self._flow_accumulator:
            report = self.ddos.evaluate_flows(self._flow_accumulator, now)
            self._flow_accumulator.clear()
            outcome.ddos_report = report
            outcome.cleaned_load_factor = report.legit_traffic_ratio

        worst = max(outcome.verdicts, key=lambda v: v.score, default=None)
        if worst is not None and worst.is_anomaly:
            outcome.actions = self.responder.handle(worst, outcome.ddos_report, current_capacity)
            self.recorder.record(
                "attack_detected",
                {
                    "attack_type": worst.attack_type,
                    "score": worst.score,
                    "layer_score": worst.layer_scores,
                    "findings": [f.detail for f in worst.findings],
                    "quarantined_ips": [v.src_ip for v in (outcome.ddos_report.verdicts if outcome.ddos_report else []) if v.quarantined],
                    "actions": outcome.actions,
                },
            )
            self.thread_model.register_attack_type(worst.attack_type)
            self._incident_open = True
        elif self._incident_open and self.responder.maybe_release_lockdown(list(self._recent_verdicts)):
            self.recorder.record("incident_closed", {"reason": "sustained_clean_windows"})
            self._incident_open = False

        outcome.scaling_allowed = not self.lockdown.is_active()
        outcome.incident_open = self._incident_open
        return outcome

    def gate_scaling_action(self, proposed_action: float, current_capacity: int, current_load: float, capacity_per_unit: float) -> float:
        if not self.lockdown.is_active():
            return proposed_action
        target = self.responder.fallback.recommend(current_capacity, current_load, capacity_per_unit)
        max_change = max(1, int(current_capacity * 0.1))
        delta = max(-max_change, min(max_change, target - current_capacity))
        return float(delta) / max(max_change, 1)