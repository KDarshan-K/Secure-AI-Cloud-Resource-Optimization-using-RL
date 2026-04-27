"""
Phase 3 & 4: Train a PPO Agent on the Cloud Resource Optimization Environment.

Agent: PPO (Proximal Policy Optimization) — robust for continuous control and
a recommended starting point per the project overview.

Usage:
    python train.py
"""
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback

from cloud_env import CloudResourceEnv


# ---------------------------------------------------------------------------
# Custom Callback — logs episode metrics to console during training
# ---------------------------------------------------------------------------
class TrainingMetricsCallback(BaseCallback):
    """
    Logs mean reward, mean utilization, and mean allocated resources
    at the end of every `log_freq` timesteps.
    """
    def __init__(self, log_freq=2000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_utilizations = []
        self.episode_allocations = []

    def _on_step(self) -> bool:
        # Collect per-step info from the vectorized environment
        infos = self.locals.get("infos", [])
        for info in infos:
            if "utilization" in info:
                self.episode_utilizations.append(info["utilization"])
                self.episode_allocations.append(info["allocated_resources"])

        # Print summary every `log_freq` steps
        if self.num_timesteps % self.log_freq == 0 and len(self.episode_utilizations) > 0:
            mean_util = np.mean(self.episode_utilizations[-self.log_freq:]) * 100
            mean_alloc = np.mean(self.episode_allocations[-self.log_freq:])
            print(
                f"[Step {self.num_timesteps:>7}]  "
                f"Mean Utilization: {mean_util:5.1f}%  |  "
                f"Mean Allocated: {mean_alloc:5.1f}"
            )
        return True


# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
TOTAL_TIMESTEPS = 100_000        # Total training timesteps
LEARNING_RATE   = 3e-4           # PPO learning rate
GAMMA           = 0.99           # Discount factor (values future rewards highly)
BATCH_SIZE      = 64             # Minibatch size for PPO updates
N_STEPS         = 2048           # Rollout buffer size per update
N_ENVS          = 4              # Number of parallel environments

MODEL_SAVE_PATH = os.path.join("models", "ppo_cloud_optimizer")
LOG_DIR         = os.path.join("logs", "ppo_tensorboard")


def main():
    print("=" * 60)
    print("  Phase 3: Agent — PPO (Proximal Policy Optimization)")
    print("  Phase 4: Training on CloudResourceEnv")
    print("=" * 60)

    # Create vectorized environment (runs N_ENVS copies in parallel for faster training)
    env = make_vec_env(CloudResourceEnv, n_envs=N_ENVS)

    # Instantiate the PPO agent with tuned hyperparameters
    model = PPO(
        policy="MlpPolicy",          # Multi-Layer Perceptron policy network
        env=env,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        batch_size=BATCH_SIZE,
        n_steps=N_STEPS,
        verbose=1,
        tensorboard_log=LOG_DIR,
    )

    print(f"\nTraining for {TOTAL_TIMESTEPS:,} timesteps across {N_ENVS} parallel envs...")
    print(f"Hyperparameters: lr={LEARNING_RATE}, gamma={GAMMA}, batch={BATCH_SIZE}, n_steps={N_STEPS}")
    print("-" * 60)

    # Train the agent
    callback = TrainingMetricsCallback(log_freq=2000)
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callback,
        progress_bar=True,
    )

    # Save the trained model
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"\n✓ Model saved to: {MODEL_SAVE_PATH}")

    # Quick sanity check — run one episode with the trained model
    print("\n" + "=" * 60)
    print("  Quick Sanity Check: 1 Episode with Trained Agent")
    print("=" * 60)

    test_env = CloudResourceEnv()
    obs, info = test_env.reset()
    total_reward = 0
    for step in range(test_env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        total_reward += reward
        if step % 50 == 0:
            test_env.render()
        if terminated or truncated:
            break

    print(f"Episode Total Reward: {total_reward:.2f}")
    print(f"Final Utilization:    {info['utilization']*100:.1f}%")
    print(f"Final Allocated:      {info['allocated_resources']}")
    print("\n✓ Training complete. Run evaluate.py for full evaluation & charts.")


if __name__ == "__main__":
    main()
