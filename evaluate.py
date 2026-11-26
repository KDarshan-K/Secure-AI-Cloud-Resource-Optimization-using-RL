import numpy as np
import pandas as pd

from environment import CloudEnv
from stable_baselines3 import DQN


MODEL_PATH = "saved_models/cloud_dqn_model.zip"


def evaluate_dqn():

    print("=" * 60)
    print("DQN CLOUD RESOURCE ALLOCATION EVALUATION")
    print("=" * 60)

    env = CloudEnv()

    model = DQN.load(MODEL_PATH)

    obs, info = env.reset()

    rewards = []
    actions = []

    cpu_values = []
    memory_values = []
    utilization_values = []

    done = False

    while not done:

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, done, truncated, info = env.step(
            action
        )

        rewards.append(float(reward))
        actions.append(int(action))

        row = env.df.iloc[
            env.current_step - 1
        ]

        cpu_values.append(
            float(row["cpu"])
        )

        memory_values.append(
            float(row["memory"])
        )

        utilization_values.append(
            float(row["utilization"])
        )

        if truncated:
            break

    results = pd.DataFrame({
        "reward": rewards,
        "action": actions,
        "cpu": cpu_values,
        "memory": memory_values,
        "utilization": utilization_values
    })

    print("\nEvaluation Results")
    print("-" * 60)

    print(
        "Total Reward:",
        results["reward"].sum()
    )

    print(
        "Average Reward:",
        results["reward"].mean()
    )

    print(
        "Average CPU:",
        results["cpu"].mean()
    )

    print(
        "Average Memory:",
        results["memory"].mean()
    )

    print(
        "Average Utilization:",
        results["utilization"].mean()
    )

    print(
        "Total Decisions:",
        len(results)
    )

    print("\nAction Distribution")
    print(
        results["action"].value_counts()
        .sort_index()
    )

    results.to_csv(
        "results/dqn_evaluation.csv",
        index=False
    )

    print(
        "\nSaved: results/dqn_evaluation.csv"
    )


if __name__ == "__main__":
    evaluate_dqn()