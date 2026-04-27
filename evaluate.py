"""
Phase 4: Evaluation and Stress Testing

This script evaluates the trained PPO agent against a simple heuristic baseline
and generates performance charts using matplotlib.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from cloud_env import CloudResourceEnv

MODEL_PATH = os.path.join("models", "ppo_cloud_optimizer")

def heuristic_baseline_step(env, obs):
    """
    A simple rule-based scaling heuristic.
    obs[0] is utilization rate.
    """
    utilization = obs[0]
    # Continuous action space expects a value between -1.0 and 1.0
    if utilization > 0.85:
        return np.array([0.5], dtype=np.float32)  # Scale up
    elif utilization < 0.60:
        return np.array([-0.5], dtype=np.float32) # Scale down
    else:
        return np.array([0.0], dtype=np.float32)  # Maintain

def run_evaluation(env, agent_name, is_rl_agent, model=None):
    """
    Runs one full episode with the given agent and records metrics.
    """
    obs, info = env.reset()
    
    history = {
        "utilization": [],
        "allocation": [],
        "load": [],
        "reward": []
    }
    
    total_reward = 0
    
    for _ in range(env.max_steps):
        if is_rl_agent:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = heuristic_baseline_step(env, obs)
            
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Record metrics
        history["utilization"].append(obs[0] * 100) # Convert to percentage
        history["allocation"].append(obs[1])
        history["load"].append(obs[3])
        history["reward"].append(reward)
        
        total_reward += reward
        
        if terminated or truncated:
            break
            
    print(f"{agent_name} Total Reward: {total_reward:.2f}")
    return history

def plot_comparison(rl_history, baseline_history):
    """
    Generates comparison charts between RL Agent and Baseline.
    """
    steps = range(len(rl_history["utilization"]))
    
    fig, axs = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    fig.suptitle('RL Agent vs. Heuristic Baseline - Cloud Optimization', fontsize=16)

    # 1. Incoming Load (same for both, roughly)
    axs[0].plot(steps, rl_history["load"], color='black', label='Request Load', alpha=0.7)
    axs[0].set_title('Simulated Incoming Request Load')
    axs[0].set_ylabel('Requests')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    # 2. Resource Allocation
    axs[1].plot(steps, rl_history["allocation"], label='RL Agent (PPO)', color='blue')
    axs[1].plot(steps, baseline_history["allocation"], label='Baseline', color='red', linestyle='--')
    axs[1].set_title('Allocated Resources (Cost Driver)')
    axs[1].set_ylabel('# Resources')
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    # 3. Utilization %
    axs[2].plot(steps, rl_history["utilization"], label='RL Agent (PPO)', color='blue')
    axs[2].plot(steps, baseline_history["utilization"], label='Baseline', color='red', linestyle='--')
    axs[2].axhline(y=70, color='green', linestyle=':', label='Optimal Min (70%)')
    axs[2].axhline(y=85, color='green', linestyle=':', label='Optimal Max (85%)')
    axs[2].axhline(y=100, color='black', linestyle='-.', label='Overload Limit (100%)')
    axs[2].set_title('Resource Utilization (%)')
    axs[2].set_ylabel('Utilization %')
    axs[2].legend(loc='lower right')
    axs[2].grid(True, alpha=0.3)
    
    # 4. Cumulative Reward
    rl_cumulative = np.cumsum(rl_history["reward"])
    base_cumulative = np.cumsum(baseline_history["reward"])
    axs[3].plot(steps, rl_cumulative, label='RL Agent (PPO)', color='blue')
    axs[3].plot(steps, base_cumulative, label='Baseline', color='red', linestyle='--')
    axs[3].set_title('Cumulative Performance Reward')
    axs[3].set_xlabel('Time Step')
    axs[3].set_ylabel('Reward')
    axs[3].legend()
    axs[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.subplots_adjust(top=0.94)
    
    # Save the plot
    plot_path = os.path.join("evaluation_results.png")
    plt.savefig(plot_path)
    print(f"\n[OK] Saved evaluation charts to: {plot_path}")
    
    try:
        # Attempt to show it if running locally
        plt.show()
    except Exception:
        pass

def main():
    print("=" * 60)
    print("  Phase 4: Agent Evaluation vs. Baseline")
    print("=" * 60)
    
    if not os.path.exists(MODEL_PATH + ".zip"):
        print(f"Error: Model file '{MODEL_PATH}.zip' not found.")
        print("Please run 'python train.py' first to train the agent.")
        return

    # Load RL Model
    print("Loading trained PPO model...")
    model = PPO.load(MODEL_PATH)

    # Run Evaluators
    # We use a fixed seed to ensure both environments experience the exact same noise & load spikes
    seed = 42
    
    print("\nRunning Evaluation: RL Agent...")
    env_rl = CloudResourceEnv()
    env_rl.reset(seed=seed)
    rl_history = run_evaluation(env_rl, "RL Agent", is_rl_agent=True, model=model)

    print("\nRunning Evaluation: Baseline Heuristic...")
    env_base = CloudResourceEnv()
    env_base.reset(seed=seed)
    base_history = run_evaluation(env_base, "Baseline", is_rl_agent=False)
    
    # Generate Plots
    print("\nGenerating comparative charts...")
    plot_comparison(rl_history, base_history)

if __name__ == "__main__":
    main()
