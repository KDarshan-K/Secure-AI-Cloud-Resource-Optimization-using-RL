from __future__ import annotations
from .ingestion import TrafficFlowMeta
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import math
import time

def _shannon_entropy(values: List) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = len(values)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())

@dataclass
class DDoSReport:
    timestamp: float
    total_flows: int
    malicious_flows: int
    legit_traffic_ratio: float
    attack_classification: str
    verdicts: List[FlowVerdict] = field(default_factory=list)

@dataclass
class FlowVerdict:
    src_ip: str
    malicious_probability: float
    reasons: List[str]
    quarantined: bool

class IPReputationDB:
    #Behavior-scored IP reputation

    def __init__(self, decay: float = 0.98, block_threshold: float = 0.7, block_ttl: float = 600.0):
        self.decay = decay
        self.block_threshold = block_threshold
        self.block_ttl = block_ttl
        self._score: Dict[str, float] = {}
        self._blocked_until: Dict[str, float] = {}

    def score(self, ip: str) -> float:
        return self._score.get(ip, 0.0)

    def penalize(self, ip: str, amount: float) -> None:
        self._score[ip] = min(1.0, self.score(ip) + amount)

    def reward(self, ip: str, amount: float = 0.005) -> None:
        self._score[ip] = max(0.0, self.score(ip) - amount)

    def decay_all(self) -> None:
        for ip in list(self._score):
            self._score[ip] *= self.decay
            if self._score[ip] < 0.01:
                del self._score[ip]

    def quarantine(self, ip: str, now: Optional[float] = None, ttl: Optional[float] = None) -> None:
        now = now if now is not None else time.time()
        self._blocked_until[ip] = now + (ttl or self.block_ttl)
        self._score[ip] = 1.0

    def is_blocked(self, ip: str, now: Optional[float] = None) -> bool:
        now = now if now is not None else time.time()
        until = self._blocked_until.get(ip)
        if until is None:
            return False
        if now >= until:
            del self._blocked_until[ip]
            return False
        return True

    def export_state(self) -> Dict:
        return {"scores": dict(self._score), "blocked_until": dict(self._blocked_until)}

    def import_state(self, state: Dict) -> None:
        self._score.update(state.get("scores", {}))
        self._blocked_until.update(state.get("blocked_until", {}))

class PayloadInspector:
    #Metadata-level deep packet inspection

    def __init__(self, known_bad_hashes: Optional[set] = None):
        self.known_bad_hashes = set(known_bad_hashes or set())

    def inspect(self, flow: TrafficFlowMeta) -> List[str]:
        reasons: List[str] = []
        if flow.payload_hash and flow.payload_hash in self.known_bad_hashes:
            reasons.append("known_malicious_payload_signature")
        if flow.packets > 50 and flow.payload_entropy < 0.5:
            reasons.append("zero_entropy_padding_flood")
        if flow.duration > 0:
            avg_size = flow.bytes_transferred / max(flow.packets, 1)
            if flow.protocol == "TCP" and avg_size < 40 and flow.packets > 100:
                reasons.append("tiny_packet_tcp_flood")
            if flow.protocol == "UDP" and avg_size > 1200 and flow.packets <= 3:
                reasons.append("udp_amplification_pattern")

        if flow.protocol == "TCP" and flow.packets > 0:
            if flow.syn_count / flow.packets > 0.8:
                reasons.append("syn_flood_signature")

        return reasons

class TrafficFingerPrinter:
    #Window-level flow stats

    def __init__(self, window_size: int = 500):
        self._window: Deque[TrafficFlowMeta] = deque(maxlen=window_size)
        self._baseline_flow_rate = 0.0
        self._baseline_ip_entropy = 0.0
        self._n_windows = 0

    def add(self, flow: TrafficFlowMeta) -> None:
        self._window.append(flow)

    def window_features(self) -> Dict[str, float]:
        flows = list(self._window)
        if not flows:
            return {}
        span= max(flows[-1].timestamp- flows[0].timestamp, 1e-6)
        ips = [f.src_ip for f in flows]
        ports = [f.dst_port for f in flows]
        total_packets = sum(f.packets for f in flows)
        total_syns = sum(f.syn_count for f in flows)
        return {
            "flow_rate": len(flows) / span,
            "unique_ip_ratio": len(set(ips)) / len(flows),
            "ip_entropy": _shannon_entropy(ips),
            "port_entropy": _shannon_entropy(ports),
            "syn_ratio": total_syns / max(total_packets, 1),
            "avg_packets_per_flow": total_packets / len(flows),
        }

    def learn_baseline(self) -> None:
        feats = self.window_features()
        if not feats:
            return
        self._n_windows += 1
        k = self._n_windows
        self._baseline_flow_rate += (feats["flow_rate"] - self._baseline_flow_rate) / k
        self._baseline_ip_entropy += (feats["ip_entropy"] - self._baseline_ip_entropy) / k

    def classify_window(self) -> Tuple[float, str]:
        feats = self.window_features()
        if not feats or self._n_windows < 5:
            return "unknown", 0.0
        rate_ratio = feats["flow_rate"] / max(self._baseline_flow_rate, 1e-6)
        if rate_ratio < 3.0:
            return "none", 0.05
        if feats["syn_ratio"] > 0.7:
            return "syn_flood", min(0.5 + 0.1 * math.log10(rate_ratio), 1.0)
        if feats["unique_ip_ratio"] > 0.8 and feats["avg_packets_per_flow"] < 5:
            return "udp_amplification", min(0.5 + 0.1 * math.log10(rate_ratio), 1.0)
        if feats["port_entropy"] < 1.0 and feats["ip_entropy"] < self._baseline_ip_entropy + 1.0:
            return "http_flood", min(0.4 + 0.1 * math.log10(rate_ratio), 1.0)
        return "generic_flood", min(0.3 + 0.1 * math.log10(rate_ratio), 1.0)

class DDosDifferentiator:
    #Fuse DPI, reputation, and fingerprinting for the auto-scaler

    def __init__(self):
        self.reputation = IPReputationDB()
        self.inspector = PayloadInspector()
        self.fingerprinter = TrafficFingerPrinter()

    def observe(self, flow: TrafficFlowMeta) -> None:
        self.fingerprinter.add(flow)

    def learn_baseline(self) -> None:
        self.fingerprinter.learn_baseline()

    def evaluate_flows(self, flows: List[TrafficFlowMeta], now: Optional[float] = None) -> DDoSReport:
        now = now if now is not None else time.time()
        attack_class, window_prob = self.fingerprinter.classify_window()
        verdicts: List[FlowVerdict] = []
        malicious = 0

        for flow in flows:
            reasons: List[str] = []
            prob = 0.0

            if self.reputation.is_blocked(flow.src_ip, now):
                reasons.append("quarantined_source")
                prob = 1.0
            else:
                reasons.extend(self.inspector.inspect(flow))
                if reasons:
                    prob += 0.55
                prob += self.reputation.score(flow.src_ip) * 0.3
                if attack_class != "none" and attack_class != "unknown":
                    prob += window_prob * 0.4
                prob = min(prob, 1.0)

            is_malicious = prob >= 0.6
            quarantined = False
            if is_malicious:
                malicious += 1
                self.reputation.penalize(flow.src_ip, 0.25)
                if prob >= 0.85 and not self.reputation.is_blocked(flow.src_ip, now):
                    self.reputation.quarantine(flow.src_ip, now)
                    quarantined = True

            else:
                self.reputation.reward(flow.src_ip)
            
            verdicts.append(
                FlowVerdict(
                    src_ip=flow.src_ip,
                    malicious_probability=round(prob, 3),
                    reasons=reasons,
                    quarantined=quarantined,
                )
            )

        total = max(len(flows), 1)
        legit_ratio = 1.0 - (malicious / total)
        return DDoSReport(
            timestamp=now,
            total_flows=len(flows),
            malicious_flows=malicious,
            legit_traffic_ratio=round(legit_ratio, 4),
            attack_classification=attack_class,
            verdicts=verdicts,
        )

    def cleaned_request_load(self, reported_load: float, report: DDoSReport) -> float:
        return reported_load * report.legit_traffic_ratio