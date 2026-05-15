from stable_baselines3 import DQN

from environment import CloudEnv


env = CloudEnv()


model = DQN(

    "MlpPolicy",

    env,

    learning_rate=0.001,

    verbose=1,

    tensorboard_log="./logs/"

)


model.learn(

    total_timesteps=10000,

    tb_log_name="DQN_Run"

)


model.save(

    "saved_models/cloud_dqn_model"

)