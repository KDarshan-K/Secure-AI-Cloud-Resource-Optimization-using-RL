import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import numpy as np


class CloudEnv(gym.Env):

    def __init__(self):

        super().__init__()

        # ======================
        # Load datasets
        # ======================

        google = pd.read_csv(
            "datasets/google_cluster_trace.csv"
        )

        alibaba = pd.read_csv(
            "datasets/alibaba_cluster_trace.csv"
        )

        aws = pd.read_csv(
            "datasets/aws_cur_report.csv"
        )

        rl = pd.read_csv(
            "datasets/rl_training_dataset.csv"
        )


        # ======================
        # Standardize columns
        # Rename based on actual dataset columns
        # ======================

        google = google.rename(columns={

            "cpu_request": "cpu",

            "memory_request_gb": "memory",

            "cpu_utilization": "utilization",

            "priority": "priority",

            "duration_sec": "duration"

        })


        alibaba = alibaba.rename(columns={

            "cpu_usage": "cpu",

            "mem_usage": "memory",

            "utilization": "utilization",

            "priority": "priority",

            "runtime": "duration"

        })


        aws = aws.rename(columns={

            "CPUUtilization": "cpu",

            "MemoryUtilization": "memory",

            "ResourceUtilization": "utilization",

            "Priority": "priority",

            "Duration": "duration"

        })


        rl = rl.rename(columns={

            "cpu": "cpu",

            "memory": "memory",

            "utilization": "utilization",

            "priority": "priority",

            "duration": "duration"

        })


        # ======================
        # Keep only required cols
        # ======================

        required = [

            "cpu",

            "memory",

            "utilization",

            "priority",

            "duration"

        ]


        google = google.reindex(
            columns=required
        )

        alibaba = alibaba.reindex(
            columns=required
        )

        aws = aws.reindex(
            columns=required
        )

        rl = rl.reindex(
            columns=required
        )


        # ======================
        # Merge datasets
        # ======================

        self.df = pd.concat(

            [

                google,

                alibaba,

                aws,

                rl

            ],

            ignore_index=True

        )


        # Remove missing values

        self.df.fillna(
            0,
            inplace=True
        )


        self.current_step = 0


        # ======================
        # RL action space
        # ======================

        self.action_space = spaces.Discrete(5)

        """
        0 → Increase VM
        1 → Decrease VM
        2 → Migrate VM
        3 → Allocate resource
        4 → Do nothing
        """


        # ======================
        # Observation space
        # ======================

        self.observation_space = spaces.Box(

            low=0,

            high=100,

            shape=(5,),

            dtype=np.float32

        )


    def reset(self, seed=None):

        self.current_step = 0

        state = self.get_state()

        return state,{}



    def get_state(self):

        row = self.df.iloc[

            self.current_step

        ]


        state = np.array([

            row["cpu"],

            row["memory"],

            row["utilization"],

            row["priority"],

            row["duration"]

        ])


        return state.astype(

            np.float32

        )



    def step(self, action):

        row = self.df.iloc[

            self.current_step

        ]


        reward = 0


        # ======================
        # Reward function
        # ======================

        if action == 0:

            reward += 10


        elif action == 1:

            reward -= 5


        elif action == 2:

            reward += 5


        elif action == 3:

            reward += 8


        reward += (

            row["utilization"]

            * 0.5

        )


        reward -= (

            row["memory"]

            * 0.1

        )


        self.current_step += 1


        done = (

            self.current_step >=

            len(self.df)-1

        )


        next_state = self.get_state()


        return (

            next_state,

            reward,

            done,

            False,

            {}

        )