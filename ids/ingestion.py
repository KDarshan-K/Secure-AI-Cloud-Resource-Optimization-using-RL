from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional
import hashlib
import hmac
import time
import numpy as np

METRIC_FIELDS = ("cpu", "memory", "network_io", "disk_throughput", "request_load")

@dataclass
class TelemetryPoint:
    timestamp: float
    source_id: str
    cpu: float
    memory: float
    network_io: float
    disk_throughput: float
    request_load: float

    def vector(self) -> np.ndarray:
        return np.array(
            [self.cpu, self.memory, self.network_io, self.disk_throughput, self.request_load],
            dtype=float,
        )

@dataclass
class AgentEvent:
    timestamp: float
    action: float
    allocated_before: int
    allocated_after: int
    observation: List[float]
    source: str = "rl_agent"

@dataclass
class TrafficFlowMeta:
    timestamp: float
    src_ip: str
    dst_port: int
    protocol: str
    packets: int
    bytes_transferred: int
    duration: float
    syn_count: int = 0
    payload_entropy: float = 0.0
    payload_hash: str = ""

@dataclass
class AuthEvent:
    timestamp: float
    source_id: str
    success: bool
    reason: str = ""

@dataclass
class SourceAuthenticator:
    def __init__(self, source_secrets: Dict[str, str]):
        self._secrets = dict(source_secrets)
        self.failures: Deque[AuthEvent] = deque(maxlen=1000)

    def issue_token(self, source_id: str, timestamp: float, bucket_seconds: int = 60) -> str:
        secret = self._secrets[source_id]
        bucket = int(timestamp // bucket_seconds)
        msg = f"{source_id}:{bucket}".encode()
        return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()

    def verify(self, source_id: str, token: str, timestamp: float, bucket_seconds: int = 60) -> bool:
        secret = self._secrets.get(source_id)
        if secret is None:
            self.failures.append(AuthEvent(timestamp, source_id, False, "unknown_source"))
            return False
        bucket = int(timestamp // bucket_seconds)
        for candidate in (bucket, bucket - 1):
            expected = self.issue_token(source_id, candidate * bucket_seconds, bucket_seconds)
            if hmac.compare_digest(expected, token):
                return True

        self.failures.append(AuthEvent(timestamp, source_id, False, "bad_token"))
        return False

class TelemetryNormalizer:
    def __init__(self, ceilings: Optional[Dict[str, float]] = None):
        self.ceilings = ceilings or {
            "cpu": 100.0,
            "memory": 100.0,
            "network_io": 100.0,
            "disk_throughput": 1_000.0,
            "request_load": 10_000.0,
        }

    def normalize(self, raw: Dict[str, float]) -> Optional[Dict[str, float]]:
        clean: Dict[str, float] = {}
        for name in METRIC_FIELDS:
            value = raw.get(name)
            if value is None:
                return None
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            if not np.isfinite(value):
                return None
            ceiling = self.ceilings[name]
            clean[name] = float(np.clip(value, 0.0, ceiling) / ceiling)
        return clean

class IngestionPipeline:
    def __init__(self, authenticator: SourceAuthenticator, normalizer: Optional[TelemetryNormalizer] = None, max_clock_skew: float = 30.0, expected_interval: float = 5.0, buffer_size: int = 2048):
        self.authenticator = authenticator
        self.normalizer = normalizer or TelemetryNormalizer()
        self.max_clock_skew = max_clock_skew
        self.expected_interval = expected_interval
        self.buffers: Dict[str, Deque[TelemetryPoint]] = {}
        self.flow_buffer: Deque[TrafficFlowMeta] = deque(maxlen=buffer_size)
        self.agent_events: Deque[AgentEvent] = deque(maxlen=buffer_size)
        self.rejected: Deque[Dict] = deque(maxlen=buffer_size)
        self._buffer_size = buffer_size

    def _reject(self, source_id: str, timestamp: float, reason: str) -> None:
        self.rejected.append(
            {"timestamp": timestamp, "source_id": source_id, "reason": reason}
        )

    def ingest_metrics(self, source_id: str, raw: Dict[str, float], timestamp: float, token: str) -> Optional[TelemetryPoint]:
        now = time.time()
        if abs(now - timestamp) > self.max_clock_skew:
            self._reject(source_id, timestamp, "stale_or_future_timestamp")
            return None
        if not self.authenticator.verify(source_id, token, timestamp):
            self._reject(source_id, timestamp, "authentication_failed")
            return None
        clean = self.normalizer.normalize(raw)
        if clean is None:
            self._reject(source_id, timestamp, "malformed_metrics")
            return None
        point = TelemetryPoint(timestamp=timestamp, source_id=source_id, **clean)
        self.buffers.setdefault(source_id, deque(maxlen=self._buffer_size)).append(point)
        return point
    
    def ingest_flow(self, flow: TrafficFlowMeta) -> None:
        self.flow_buffer.append(flow)

    def ingest_agent_event(self, event: AgentEvent) -> None:
        self.agent_events.append(event)

    def latest_per_source(self) -> List[TelemetryPoint]:
        return [buf[-1] for buf in self.buffers.values() if buf]

    def detect_gaps(self, source_id: str) -> bool:
        buf = self.buffers.get(source_id)
        if not buf:
            return False
        return (time.time() - buf[-1].timestamp) > 3.0 * self.expected_interval

    def recent_rejection_count(self, window: float = 60.0) -> int:
        cutoff = time.time() - window
        return sum(1 for r in self.rejected if r["timestamp"] >= cutoff)