from stable_baselines3 import DQN
from environment import CloudEnv
import os


# ======================================================
# CREATE DIRECTORIES
# ======================================================

os.makedirs(
    "saved_models",
    exist_ok=True
)

os.makedirs(
    "logs",
    exist_ok=True
)


# ======================================================
# CREATE ENVIRONMENT
# ======================================================

env = CloudEnv()


# ======================================================
# DQN MODEL
# ======================================================

model = DQN(
    "MlpPolicy",
    env,

    learning_rate=0.001,

    buffer_size=10000,

    learning_starts=1000,

    batch_size=32,

    gamma=0.99,

    train_freq=4,

    target_update_interval=500,

    exploration_fraction=0.20,

    exploration_final_eps=0.05,

    verbose=1,

    tensorboard_log="./logs/"
)


# ======================================================
# TRAIN
# ======================================================

model.learn(
    total_timesteps=50000,
    tb_log_name="DQN_Final"
)


# ======================================================
# SAVE
# ======================================================

model.save(
    "saved_models/cloud_dqn_model"
)


print()
print("=" * 60)
print("DQN TRAINING COMPLETE")
print("=" * 60)
print(
    "Model saved to:"
)
print(
    "saved_models/cloud_dqn_model.zip"
)