from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import hashlib
import json
import os
import time

class IncidentRecorder:
    #Append-only JSONL log

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._seq = 0
        self._prev_hash = "GENESIS"
        if os.path.exists(self.path):
            self._restore_chain()

    def _restore_chain(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self._seq = record["seq"]
                self._prev_hash = record["hash"]

    def record(self, event_type: str, payload: Dict) -> Dict:
        self._seq += 1
        body = {
            "seq": self._seq,
            "timestamp": time.time(),
            "type": event_type,
            "payload": payload,
            "prev_hash": self._prev_hash,
        }
        body_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        body["hash"] = body_hash
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(body) + "\n")
        self._prev_hash = body_hash
        return body

    def verify_chain(self) -> bool:
        prev = "GENESIS"
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                record = json.loads(line)
                if record["prev_hash"] != prev:
                    return False
                body = {k: v for k, v in record.items() if k != "hash"}
                if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != record["hash"]:
                    return False
                prev = record["hash"]
        return True

    def read_all(self) -> List[Dict]:
        records = []
        if not os.path.exists(self.path):
            return records
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

@dataclass
class IncidentSummary:
    incident_id: str
    start_time: float
    end_time: float
    duration_seconds: float
    attacker_type: str
    peak_score: float
    total_events: int
    quarantined_ips: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)

class ForensicAnalyzer:
    #Reconstructs attack timelines

    def __init__(self, recorder: IncidentRecorder):
        self.recorder = recorder

    def build_timeline(self, since: float = 0.0) -> List[Dict]:
        return [r for r in self.recorder.read_all() if r["timestamp"] >= since]

    def summarize_incidents(self) -> List[IncidentSummary]:
        summaries: List[IncidentSummary] = []
        current: Optional[Dict] = None
        for record in self.recorder.read_all():
            rtype = record["type"]
            payload = record["payload"]
            if rtype == "attack_detected" and current is None:
                current = {
                    "start": record["timestamp"],
                    "attack_type": payload.get("attack_type", "unknown"),
                    "peak_score": payload.get("score", 0.0),
                    "events": 1,
                    "ips": set(payload.get("quarantined_ips", [])),
                    "actions": list(payload.get("actions", [])),
                }
            elif current is not None:
                if rtype == "attack_detected":
                    current["events"] += 1
                    current["peak_score"] = max(current["peak_score"], payload.get("score", 0.0))
                    current["ips"].update(payload.get("quarantined_ips", []))
                    current["actions"].extend(payload.get("actions", []))
                elif rtype == "incident_closed":
                    end = record["timestamp"]
                    summaries.append(
                        IncidentSummary(
                            incident_id=f"INC-{len(summaries) + 1:04d}",
                            start_time=current["start"],
                            end_time=end,
                            duration_seconds=round(end - current["start"], 2),
                            attack_type=current["attack_type"],
                            peak_score=round(current["peak_score"], 3),
                            total_events=current["events"],
                            quarantined_ips=sorted(current["ips"]),
                            actions=sorted(set(current["actions"])),
                        )
                    )
                    current = None
        return summaries

    def generate_report(self, output_dir: str) -> str:
        #Writes a Markdown incident report
        os.makedirs(output_dir, exist_ok=True)
        summaries = self.summarize_incidents()
        chain_ok = self.recorder.verify_chain()
        path = os.path.join(output_dir, f"incident_report_{int(time.time())}.md")

        lines = [
            "# Load-Spoofing IDS - Forensic Incident Report",
            "",
            f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
            f"Evidence log integrity (hash chain): {'INTACT' if chain_ok else 'COMPROMISED'}",
            f"Total incidents: {len(summaries)}",
        ]

        for s in summaries:
            lines += [
                f'## {s.incident_id} - {s.attack_type}',
                "",
                f"- Start: {time.strftime('%H:%M:%S', time.gmtime(s.start_time))}",
                f"- Duration: {s.duration_seconds}s",
                f"- Peak anomaly score: {s.peak_score}",
                f"- Detection events: {s.total_events}",
                f"- Quarantined IPs ({len(s.quarantined_ips)}): {", ".join(s.quarantined_ips[:10]) or "none"}",
                f"- Response actions: {', '.join(s.actions) or 'none'}",
                "",
        ]
        with open(path, "w", encoding="utf-8") as fh:
                   fh.write("\n".join(lines))
        return path    

class ThreatModelUpdater:
    #Persists and merges evolving threat intelligence

    def __init__(self, state_path: str):
        self.state_path = state_path
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        self.state: Dict = {
            "ip_reputation": {"scores": {}, "blocked_until": {}},
            "metric_baselines": {},
            "malicious_payload_hashes": [],
            "attack_type_counts": {},
            "updated_at": None,
        }
        self.load()
    
    def load(self) -> None:
        if os.path.exists(self.state_path):
            with open(self.state_path, "r", encoding="utf-8") as fh:
                stored = json.load(fh)
            for key, value in stored.items():
                if key in self.state:
                    self.state[key] = value

    def save(self) -> None:
        self.state["updated_at"] = time.time()
        with open(self.state_path, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh, indent=2)

    def merge_reputation(self, reputation_state: Dict) -> None:
        existing = self.state["ip_reputation"]["scores"]
        for ip, score in reputation_state.get("scores", {}).items():
            existing[ip] = max(existing.get(ip, 0.0), score)
        self.state["ip_reputation"]["blocked_until"].update(reputation_state.get("blocked_until", {}))

    def merge_baselines(self, baselines: Dict[str, Dict[str, float]]) -> None:
        self.state["metric_baselines"].update(baselines)

    def add_payload_signature(self, hashes: List[str]) -> None:
        known = set(self.state["malicious_payload_hashes"])
        known.update(hashes)
        self.state["malicious_payload_hashes"] = sorted(known)

    def register_attack_type(self, attack_type: str) -> None:
        counts = self.state["attack_type_counts"]
        counts[attack_type] = counts.get(attack_type, 0) + 1