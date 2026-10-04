from ids import LoadSpoofingIDS, TrafficFlowMeta
import hashlib
import math
import os
import random
import time
import numpy as np

SECRETS = {
    "hypervisor": "hv-secret",
    "load_balancer": "lb-secret",
    "app_server": "app-secret",
}
BASE_CAPACITY = 20
CAPACITY_PER_UNIT = 100.0

def print_alert(alert):
    print(f"  [{alert.level.name:8s}] {alert.alert_id} {alert.title} (score={alert.score})")
    for action in alert.actions_taken:
        print(f"          -> {action}")

def legit_load(step):
    return 1000 + 600 * math.sin(step * 0.02) + np.random.normal(0, 40)

def make_metrics(load, compromised=False, suppress=False):
    noise = lambda s: np.random.normal(0, s)
    reported = load
    if compromised:
        reported = load * 10.0
    elif suppress:
        reported = load * 0.02
    return {
        "cpu": min(100.0, (load / (BASE_CAPACITY * CAPACITY_PER_UNIT)) * 100 + noise(2)),
        "memory": 45.0 + noise(3),
        "network_io": load * 4.0 + noise(50),
        "disk_throughput": load * 0.3 + noise(10),
        "request_load": reported + noise(20),
    }

def benign_flows(now, n=30):
    flows = []
    for _ in range(n):
        payload = os.urandom(64)
        flows.append(
            TrafficFlowMeta(
                timestamp=now,
                src_ip=f"203.0.{random.randint(0, 255)}.{random.randint(1, 254)}",
                dst_port=443,
                protocol="TCP",
                packets=random.randint(5, 40),
                bytes_transferred=random.randint(2000, 30000),
                duration=random.uniform(0.5, 5.0),
                syn_count=1,
                payload_entropy=random.uniform(5.0, 7.9),
                payload_hash=hashlib.sha256(payload).hexdigest(),
            )
        )
    return flows

def flood_flows(now, n=400):
    flows = []
    bad_payload = hashlib.sha256(b"FLOOD").hexdigest()
    for _ in range(n):
        flows.append(
            TrafficFlowMeta(
                timestamp=now,
                src_ip=f"198.51.{random.randint(0, 255)}.{random.randint(1, 254)}",
                dst_port=443,
                protocol="UDP",
                packets=2,
                bytes_transferred=2800,
                duration=0.1,
                payload_entropy=0.1,
                payload_hash=bad_payload,
            )
        )
    return flows

def main():
    ids = LoadSpoofingIDS(SECRETS, state_dir="ids_state", warmup=120, alert_callback=print_alert)
    capacity = BASE_CAPACITY
    rng_step = 0

    def submit(source, metrics, now, token=None):
        tok = token or ids.pipeline.authenticator.issue_token(source, now)
        ids.ingest_metrics(source, metrics, now, tok)

    print("=" * 70)
    print("PHASE A: normal operation (baseline learning)")
    print("=" * 70)
    for i in range(140):
        now = time.time()
        load = legit_load(rng_step)
        rng_step += 1
        for src in SECRETS:
            submit(src, make_metrics(load), now)
        for f in benign_flows(now):
            ids.ingest_flow(f)
        if i % 20 == 0:
            ids.train_traffic_baseline()
        outcome = ids.analyze(capacity)
        if i % 40 == 0:
            v = outcome.verdicts[0]
            print(f"  step {i:3d}  score={v.score:.3f}  scaling_allowed={outcome.scaling_allowed}")
        time.sleep(0.01)

    print()
    print("=" * 70)
    print("PHASE B: unauthenticated spoof attempt (rougue source)")
    print("=" * 70)
    now = time.time()
    ids.ingest_metrics("rogue_node", make_metrics(9000), now, token="forged")
    ids.ingest_metrics("hypervisor", make_metrics(9000), now, token="forged")
    outcome = ids.analyze(capacity)
    print(f"  rejected telemetry events: {ids.pipeline.recent_rejection_count(window=10)}")
    print(f"  verdict: {outcome.verdicts[0].attack_type}  scaling_allowed={outcome.scaling_allowed}")

    print()
    print("=" * 70)
    print("PHASE C: compromised app_server inflates load x10 + UPD flood")
    print("=" * 70)
    for i in range(40):
        now = time.time()
        load = legit_load(rng_step)
        rng_step += 1
        submit("hypervisor", make_metrics(load), now)
        submit("load_balancer", make_metrics(load), now)
        submit("app_server", make_metrics(load, compromised=True), now)
        for f in benign_flows(now, n=20):
            ids.ingest_flow(f)
        for f in flood_flows(now, n=300):
            ids.ingest_flow(f)
        outcome = ids.analyze(capacity)
        if outcome.verdicts and outcome.verdicts[-1].is_anomaly:
            v = max(outcome.verdicts, key=lambda x: x.score)
            if i % 10 == 0:
                print(f"  step {i:3d}  attack={v.attack_type}  score={v.score:.2f}  layers={v.layer_scores}")
                if outcome.ddos_report:
                    r = outcome.ddos_report
                    print(f"    ddos={r.attack_classification}  malicious={r.malicious_flows}/{r.total_flows}  legit_ratio={r.legit_traffic_ratio}")
        time.sleep(0.01)

    print()
    print("=" * 70)
    print("PHASE DL load suppression attack (under-provisioning attempt)")
    print("=" * 70)
    for i in range(40):
        now = time.time()
        load = legit_load(rng_step)
        rng_step += 1
        submit("hypervisor", make_metrics(load), now)
        submit("load_balancer", make_metrics(load), now)
        submit("app_server", make_metrics(load, compromised=True), now)
        for f in benign_flows(now, n=40):
            ids.ingest_flow(f)
        outcome = ids.analyze(capacity)
        if outcome.verdicts and outcome.verdicts[-1].is_anomaly:
            v = max(outcome.verdicts, key=lambda x: x.score)
            if i % 10 == 0:
                print(f"  step {i:3d}  attack={v.attack_type}  score={v.score:.2f}  lockdown={'ACTIVE' if not outcome.scaling_allowed else 'off'}")
        time.sleep(0.01)

    print()
    print("=" * 70)
    print("PHASE E: recovery + forensics")
    print("=" * 70)
    for i in range(60):
        now = time.time()
        load = legit_load(rng_step)
        rng_step += 1
        for src in SECRETS:
            submit(src, make_metrics(load), now)
        for f in benign_flows(now):
            ids.ingest_flow(f)
        ids.analyze(capacity)
        time.sleep(0.01)

    report_path = ids.analyze(capacity)
    print(f"  hash-chain integrity: {'INTACT' if ids.recorder.verify_chain() else 'COMPROMISED'}")
    print(f"  forensic report: {report_path}")
    print(f"  threat model:   {os.path.join('ids_state', 'threat_model.json')}")
    print(f"  alert log:  {os.path.join('ids_state', 'alert_log.jsonl')}")

if __name__ == "__main__":
    main()