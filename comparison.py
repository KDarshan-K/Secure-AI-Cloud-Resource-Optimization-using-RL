import os
import pandas as pd

from environment import CloudEnv
from stable_baselines3 import DQN


MODEL_PATH = (
    "saved_models/cloud_dqn_model.zip"
)

RESULT_PATH = (
    "results/comparison_results.csv"
)

SUMMARY_PATH = (
    "results/summary.csv"
)


def run_system(
    name,
    model=None,
    baseline_action=None
):

    env = CloudEnv()

    obs, _ = env.reset()

    records = []

    done = False

    while not done:

        # ==============================================
        # ACTION
        # ==============================================

        if model is not None:

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            action = int(action)

        else:

            action = baseline_action

        # ==============================================
        # ENVIRONMENT STEP
        # ==============================================

        (
            next_obs,
            reward,
            done,
            truncated,
            info
        ) = env.step(action)

        # ==============================================
        # RECORD
        # ==============================================

        records.append({

            "system":
                name,

            "action":
                action,

            "reward":
                reward,

            "cpu_utilization":
                info["cpu_utilization"] * 100,

            "memory_utilization":
                info["memory_utilization"] * 100,

            "resource_wastage":
                info["resource_wastage"] * 100,

            "sla_violation":
                info["sla_violation"],

            "energy_consumption":
                info["energy_consumption"],

            "cost":
                info["cost"],

            "security_risk":
                info["security_risk"] * 100,

            "allocation_efficiency":
                info["allocation_efficiency"] * 100,

            "cpu_allocated":
                info["cpu_allocated"],

            "memory_allocated":
                info["memory_allocated"],

            "cpu_used":
                info["cpu_used"],

            "memory_used":
                info["memory_used"]
        })

        obs = next_obs

        if truncated:

            break

    return pd.DataFrame(records)


def main():

    os.makedirs(
        "results",
        exist_ok=True
    )

    print(
        "=" * 70
    )

    print(
        "TRADITIONAL VS DQN"
    )

    print(
        "=" * 70
    )

    # ==============================================
    # LOAD MODEL
    # ==============================================

    model = DQN.load(
        MODEL_PATH
    )

    # ==============================================
    # TRADITIONAL
    # ==============================================

    print(
        "\nRunning Traditional System..."
    )

    traditional = run_system(
        name="Traditional",
        baseline_action=2
    )

    # ==============================================
    # DQN
    # ==============================================

    print(
        "Running DQN System..."
    )

    dqn = run_system(
        name="DQN",
        model=model
    )

    # ==============================================
    # COMBINE
    # ==============================================

    results = pd.concat(
        [
            traditional,
            dqn
        ],
        ignore_index=True
    )

    # ==============================================
    # SAVE RAW RESULTS
    # ==============================================

    results.to_csv(
        RESULT_PATH,
        index=False
    )

    # ==============================================
    # SUMMARY
    # ==============================================

    summary = (
        results
        .groupby("system")
        .agg({

            "reward":
                "mean",

            "cpu_utilization":
                "mean",

            "memory_utilization":
                "mean",

            "resource_wastage":
                "mean",

            "sla_violation":
                "sum",

            "energy_consumption":
                "mean",

            "cost":
                "mean",

            "security_risk":
                "mean",

            "allocation_efficiency":
                "mean"
        })
        .reset_index()
    )

    # ==============================================
    # SAVE
    # ==============================================

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    print()
    print(
        "=" * 70
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "=" * 70
    )

    print(
        "\nSaved:"
    )

    print(
        RESULT_PATH
    )

    print(
        SUMMARY_PATH
    )


if __name__ == "__main__":

    main()