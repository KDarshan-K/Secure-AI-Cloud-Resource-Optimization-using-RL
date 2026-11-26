import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import numpy as np


class CloudEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self):

        super().__init__()

        # ==========================================================
        # LOAD RAW CLOUD DATASETS
        # ==========================================================

        google = pd.read_csv(
            "datasets/google_cluster_trace.csv"
        )

        alibaba = pd.read_csv(
            "datasets/alibaba_cluster_trace.csv"
        )

        aws = pd.read_csv(
            "datasets/aws_cur_report.csv"
        )

        # ==========================================================
        # GOOGLE
        # ==========================================================

        google_std = pd.DataFrame({

            "cpu_req":
                google["cpu_request"],

            "mem_req":
                google["memory_request_gb"],

            "cpu_util":
                google["cpu_utilization"],

            "mem_util":
                google["memory_utilization"],

            "priority":
                google["priority"],

            "duration":
                google["duration_sec"],

            "security_risk":
                0.20
        })

        # ==========================================================
        # ALIBABA
        # ==========================================================

        # Alibaba does not have the same priority field,
        # so we use a neutral priority baseline.

        # security_tag is converted to a simple risk proxy.

        if "security_tag" in alibaba.columns:

            security_risk = (
                alibaba["security_tag"]
                .notna()
                .astype(float)
                * 0.30
            )

        else:

            security_risk = 0.20

        alibaba_std = pd.DataFrame({

            "cpu_req":
                alibaba["plan_cpu"],

            "mem_req":
                alibaba["plan_mem_gb"],

            "cpu_util":
                alibaba["cpu_avg"],

            "mem_util":
                alibaba["mem_avg"],

            "priority":
                1.0,

            "duration":
                alibaba["runtime_sec"],

            "security_risk":
                security_risk
        })

        # ==========================================================
        # AWS
        # ==========================================================

        aws_std = pd.DataFrame({

            "cpu_req":
                aws["vcpu"],

            "mem_req":
                aws["memory_gb"],

            "cpu_util":
                aws["cpu_utilization"],

            "mem_util":
                aws["memory_utilization"],

            "priority":
                1.0,

            "duration":
                aws["hours_used"],

            "security_risk":
                0.20
        })

        # ==========================================================
        # COMBINE RAW DATASETS
        # ==========================================================

        self.df = pd.concat(
            [
                google_std,
                alibaba_std,
                aws_std
            ],
            ignore_index=True
        )

        # ==========================================================
        # CLEAN DATA
        # ==========================================================

        self.df = self.df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        self.df.fillna(0, inplace=True)

        numeric_columns = [
            "cpu_req",
            "mem_req",
            "cpu_util",
            "mem_util",
            "priority",
            "duration",
            "security_risk"
        ]

        for column in numeric_columns:

            self.df[column] = pd.to_numeric(
                self.df[column],
                errors="coerce"
            ).fillna(0)

        # ==========================================================
        # UTILIZATION IS ALREADY 0-1
        # ==========================================================

        self.df["cpu_util"] = np.clip(
            self.df["cpu_util"],
            0,
            1
        )

        self.df["mem_util"] = np.clip(
            self.df["mem_util"],
            0,
            1
        )

        # ==========================================================
        # PRIORITY NORMALIZATION
        # ==========================================================

        priority_max = max(
            self.df["priority"].max(),
            1
        )

        self.df["priority"] = (
            self.df["priority"] /
            priority_max
        )

        self.df["priority"] = np.clip(
            self.df["priority"],
            0,
            1
        )

        # ==========================================================
        # SECURITY RISK
        # ==========================================================

        self.df["security_risk"] = np.clip(
            self.df["security_risk"],
            0,
            1
        )

        # ==========================================================
        # RESOURCE VALUES
        # ==========================================================

        self.df["cpu_req"] = (
            self.df["cpu_req"].clip(lower=0)
        )

        self.df["mem_req"] = (
            self.df["mem_req"].clip(lower=0)
        )

        self.df["duration"] = (
            self.df["duration"].clip(lower=0)
        )

        # ==========================================================
        # STATE NORMALIZATION VALUES
        # ==========================================================

        self.cpu_max = max(
            self.df["cpu_req"].max(),
            1
        )

        self.mem_max = max(
            self.df["mem_req"].max(),
            1
        )

        # ==========================================================
        # ENVIRONMENT
        # ==========================================================

        self.current_step = 0

        # ==========================================================
        # ACTION SPACE
        # ==========================================================

        # 0 = 60%
        # 1 = 80%
        # 2 = 100%
        # 3 = 120%
        # 4 = 150%

        self.action_space = spaces.Discrete(5)

        # ==========================================================
        # OBSERVATION SPACE
        # ==========================================================

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(5,),
            dtype=np.float32
        )

    # ==============================================================
    # RESET
    # ==============================================================

    def reset(
        self,
        seed=None,
        options=None
    ):

        super().reset(seed=seed)

        self.current_step = 0

        return (
            self.get_state(),
            {}
        )

    # ==============================================================
    # STATE
    # ==============================================================

    def get_state(self):

        row = self.df.iloc[
            self.current_step
        ]

        state = np.array([

            row["cpu_req"] /
            self.cpu_max,

            row["mem_req"] /
            self.mem_max,

            row["cpu_util"],

            row["mem_util"],

            row["priority"]

        ], dtype=np.float32)

        return np.clip(
            state,
            0,
            1
        )

    # ==============================================================
    # STEP
    # ==============================================================

    def step(self, action):

        row = self.df.iloc[
            self.current_step
        ]

        # ==========================================================
        # WORKLOAD INFORMATION
        # ==========================================================

        cpu_req = float(
            row["cpu_req"]
        )

        mem_req = float(
            row["mem_req"]
        )

        cpu_util = float(
            row["cpu_util"]
        )

        mem_util = float(
            row["mem_util"]
        )

        security_risk = float(
            row["security_risk"]
        )

        # ==========================================================
        # ALLOCATION ACTION
        # ==========================================================

        allocation_levels = {

            0: 0.60,

            1: 0.80,

            2: 1.00,

            3: 1.20,

            4: 1.50
        }

        multiplier = allocation_levels[
            int(action)
        ]

        # ==========================================================
        # ALLOCATED RESOURCES
        # ==========================================================

        allocated_cpu = (
            cpu_req *
            multiplier
        )

        allocated_memory = (
            mem_req *
            multiplier
        )

        # ==========================================================
        # ACTUAL RESOURCE USAGE
        # ==========================================================

        used_cpu = (
            cpu_req *
            cpu_util
        )

        used_memory = (
            mem_req *
            mem_util
        )

        # ==========================================================
        # CPU UTILIZATION OF ALLOCATED RESOURCE
        # ==========================================================

        if allocated_cpu > 0:

            actual_cpu_utilization = (
                used_cpu /
                allocated_cpu
            )

        else:

            actual_cpu_utilization = 0

        # ==========================================================
        # MEMORY UTILIZATION OF ALLOCATED RESOURCE
        # ==========================================================

        if allocated_memory > 0:

            actual_memory_utilization = (
                used_memory /
                allocated_memory
            )

        else:

            actual_memory_utilization = 0

        # ==========================================================
        # RESOURCE WASTAGE
        # ==========================================================

        total_allocated = (
            allocated_cpu +
            allocated_memory
        )

        total_used = (
            used_cpu +
            used_memory
        )

        if total_allocated > 0:

            resource_wastage = (
                total_allocated -
                total_used
            ) / total_allocated

        else:

            resource_wastage = 0

        resource_wastage = np.clip(
            resource_wastage,
            0,
            1
        )

        # ==========================================================
        # ALLOCATION EFFICIENCY
        # ==========================================================

        allocation_efficiency = (
            1 -
            resource_wastage
        )

        # ==========================================================
        # SLA
        # ==========================================================

        # Actual workload demand

        cpu_required = (
            cpu_req *
            cpu_util
        )

        memory_required = (
            mem_req *
            mem_util
        )

        cpu_sla_failure = (
            allocated_cpu <
            cpu_required
        )

        memory_sla_failure = (
            allocated_memory <
            memory_required
        )

        sla_violation = (
            cpu_sla_failure or
            memory_sla_failure
        )

        # ==========================================================
        # ENERGY MODEL
        # ==========================================================

        energy = (

            allocated_cpu *
            0.04

            +

            allocated_memory *
            0.02
        )

        # ==========================================================
        # COST MODEL
        # ==========================================================

        cost = (

            allocated_cpu *
            0.05

            +

            allocated_memory *
            0.02
        )

        # ==========================================================
        # SECURITY RISK
        # ==========================================================

        final_security_risk = (

            security_risk

            +

            (
                0.30
                if sla_violation
                else 0
            )
        )

        final_security_risk = np.clip(
            final_security_risk,
            0,
            1
        )

        # ==========================================================
        # REWARD
        # ==========================================================

        reward = 0.0

        # Reward efficient allocation

        reward += (
            allocation_efficiency *
            20
        )

        # Penalize wastage

        reward -= (
            resource_wastage *
            10
        )

        # Penalize energy

        reward -= (
            energy *
            0.05
        )

        # Penalize cost

        reward -= (
            cost *
            0.05
        )

        # Strong SLA penalty

        if sla_violation:

            reward -= 30

        # Security penalty

        reward -= (
            final_security_risk *
            5
        )

        # ==========================================================
        # NEXT STEP
        # ==========================================================

        self.current_step += 1

        terminated = (
            self.current_step >=
            len(self.df) - 1
        )

        truncated = False

        next_state = self.get_state()

        # ==========================================================
        # METRICS
        # ==========================================================

        info = {

            "cpu_requested":
                cpu_req,

            "memory_requested":
                mem_req,

            "cpu_used":
                used_cpu,

            "memory_used":
                used_memory,

            "cpu_allocated":
                allocated_cpu,

            "memory_allocated":
                allocated_memory,

            "cpu_utilization":
                actual_cpu_utilization,

            "memory_utilization":
                actual_memory_utilization,

            "resource_wastage":
                resource_wastage,

            "sla_violation":
                int(sla_violation),

            "energy_consumption":
                energy,

            "cost":
                cost,

            "security_risk":
                final_security_risk,

            "allocation_efficiency":
                allocation_efficiency,

            "action":
                int(action),

            "allocation_multiplier":
                multiplier
        }

        return (
            next_state,
            float(reward),
            terminated,
            truncated,
            info
        )