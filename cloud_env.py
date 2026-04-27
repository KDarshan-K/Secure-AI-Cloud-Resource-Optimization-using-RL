import gymnasium as gym
from gymnasium import spaces
import numpy as np

class CloudResourceEnv(gym.Env):
    """
    Custom Environment that follows gym interface for Cloud Resource Optimization.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, max_resources=100, max_requests_per_resource=10):
        super(CloudResourceEnv, self).__init__()
        
        self.max_resources = max_resources
        self.max_requests_per_resource = max_requests_per_resource
        
        # Action Space: Continuous [-1.0, 1.0]
        # The agent outputs a custom scaling option based on load. 
        # A value of -1.0 means scale down by max allowable step, 1.0 means scale up.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # Observation Space (State):
        # 0: Utilization Rate (0.0 to 1.0)
        # 1: Allocated Resources (0 to max_resources)
        # 2: Maximum Resources (constant = max_resources)
        # 3: Request Load (0.0 to max_resources * max_requests_per_resource)
        low = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([
            1.0, 
            float(self.max_resources), 
            float(self.max_resources), 
            float(self.max_resources * self.max_requests_per_resource)
        ], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        # Initialize internal simulation state
        self.allocated_resources = 10  # Start with an initial baseline allocation
        self.request_load = 50.0       # Initial incoming request load
        self.current_step = 0
        self.max_steps = 200           # Length of an episode (e.g., hours in a week)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Reset state for a new episode
        self.allocated_resources = 10
        self.request_load = 50.0
        self.current_step = 0
        
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, info

    def step(self, action):
        self.current_step += 1
        
        # 1. Apply Action (Custom Scaling Options)
        # Action is a continuous float [-1.0, 1.0]. We map this to a resource change.
        # Max scale step per time tick is 10% of max resources.
        scaling_factor = action[0]
        max_scale_step = int(self.max_resources * 0.1) 
        scale_amount = int(scaling_factor * max_scale_step) 
        
        self.allocated_resources += scale_amount
        # Constraint: Allocated resources cannot exceed Maximum Resources available, nor fall below 1
        self.allocated_resources = max(1, min(self.allocated_resources, self.max_resources))
        
        # 2. Simulate Environment Dynamics (Update Request Load)
        # We simulate traffic with a combination of a sine wave (daily patterns) and random noise.
        time_factor = np.sin(self.current_step * np.pi / 24) # 24 steps = 1 "day" cycle
        noise = self.np_random.normal(0, 5) # Random spikes/drops
        self.request_load += (time_factor * 15) + noise
        self.request_load = max(0.0, self.request_load) # Request load cannot be negative
        
        # 3. Calculate New State
        observation = self._get_obs()
        utilization_rate = observation[0]
        
        # 4. Calculate Reward based on Phase 1 Goals
        reward = self._calculate_reward(utilization_rate)
        
        # 5. Check Termination/Truncation
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info

    def _get_obs(self):
        # Calculate Utilization Rate based on load vs capacity
        max_capacity = self.allocated_resources * self.max_requests_per_resource
        utilization_rate = self.request_load / max_capacity if max_capacity > 0 else 1.0
        
        # If load exceeds capacity, utilization is technically > 1.0, but we cap at 1.0 for the state vector
        utilization_rate = min(1.0, utilization_rate)
        
        return np.array([
            utilization_rate,
            float(self.allocated_resources),
            float(self.max_resources),
            self.request_load
        ], dtype=np.float32)

    def _get_info(self):
        # Useful metrics for tracking/logging during training
        return {
            "allocated_resources": self.allocated_resources,
            "request_load": self.request_load,
            "utilization": self._get_obs()[0]
        }

    def _calculate_reward(self, utilization_rate):
        """
        Reward Formulation mapping to Phase 1 Goals:
        - Goal: Minimize operational cost.
        - Goal: Maximize resource utilization percentage (optimal band).
        """
        # Cost Penalty: Negative reward proportional to the resources currently allocated (wasted money)
        cost_penalty = - (self.allocated_resources / self.max_resources) * 0.5 
        
        # Utilization Optimization:
        if 0.70 <= utilization_rate <= 0.85:
            # Optimal zone: High utilization, but safe from overloading. Maximum reward.
            utilization_reward = 1.0
        elif utilization_rate > 0.85 and utilization_rate < 1.0:
            # Approaching overload risk. Slight penalty.
            utilization_reward = -1.0 * (utilization_rate - 0.85)
        elif utilization_rate >= 1.0:
            # Overloaded (100% capacity). Dropping requests/Severe latency. Heavy penalty.
            utilization_reward = -5.0
        else:
            # Under-utilized. Paying for idle resources. Penalty grows as utilization drops.
            utilization_reward = -1.0 * (0.70 - utilization_rate)
            
        return cost_penalty + utilization_reward

    def render(self):
        obs = self._get_obs()
        print(f"--- Step {self.current_step} ---")
        print(f"Allocated Resources : {self.allocated_resources} / {self.max_resources}")
        print(f"Request Load        : {self.request_load:.2f}")
        print(f"Utilization         : {obs[0]*100:.2f}%")
        print(f"Reward              : {self._calculate_reward(obs[0]):.2f}\n")
