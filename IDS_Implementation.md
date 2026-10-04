                         ┌──────────────────────────────────────────┐
  Telemetry Sources      │           LoadSpoofingIDS (engine.py)    │
  ───────────────────────┤                                          │
  • exporters (CPU/mem)  │  ┌────────────┐   ┌───────────────────┐   │
  • hypervisor counters  ├──►│ baselines  ├──►│ DetectionEngine   │   │
  • flow records (NDR)   │  │ (per wkl)  │   │  ├─ statistical   │   │
  • agent event log      │  └────────────┘   │  ├─ temporal ML    │   │
  • auth logs            │                   │  ├─ rules          │   │
                         │  ┌────────────┐   │  └─ IP reputation  │   │
                         ├──►│  ddos.py   ├──►└─────────┬─────────┘   │
                         │  │ DPI+reput. │             │ Verdict      │
                         │  └────────────┘             ▼              │
                         │                   ┌───────────────────┐    │
                         │                   │  ResponseOrch     │    │
                         │                   │  ├─ alerts        │    │
                         │                   │  ├─ quarantine     │    │
                         │                   │  └─ scaling lock  │    │
                         │                   └─────────┬─────────┘    │
                         │                             ▼              │
                         │                   ┌───────────────────┐    │
                         │                   │  forensics.py     │    │
                         │                   │  audit/IM/threat  │    │
                         │                   └───────────────────┘    │
                         └──────────────────────────────────────────┘
                                        │
  Auto-scaler (cloud_env.py) ◄── ids/integration.py :: IDSGuard
