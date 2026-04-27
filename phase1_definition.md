# Phase 1: Problem Definition (Cloud Context)

## 1. Goal
* **Minimize total operational cost:** Ensure that we do not over-provision resources, paying only for what is necessary.
* **Maximize resource utilization percentage:** Keep active resources working as close to their capacity as safely possible without degradation of service.

## 2. Actions (The Agent's Levers)
The agent will have custom scaling options based on incoming requests, bounded by the maximum available resources. 
* **Scale Up:** Add resources (e.g., +1 VM/Container).
* **Scale Down:** Remove resources to save costs (e.g., -1 VM/Container).
* **Maintain (No-op):** Keep the currently allocated resources as they are.

*The actions will be constrained by checking the maximum resources available and the currently allocated resources.*

## 3. State Space (What the Environment Observes)
To make informed scaling decisions and check constraints, the agent will observe the following metrics at each time step:
* **Utilization Rate:** Current resource utilization percentage (e.g., CPU or Memory usage).
* **Allocated Resources:** The number of resources currently running.
* **Maximum Resources:** The upper limit of resources available in the pool.
* **Request Load:** The incoming workload or request queue length.

## 4. Reward Formulation (Concept)
The reward function will be designed to balance the two primary goals:
* **Cost Efficiency:** Penalty (negative reward) proportional to the number of allocated resources.
* **Utilization Optimization:** Positive reward when utilization is in an optimal band (e.g., 70-85%). High penalties if utilization reaches 100% (resource exhaustion/dropped requests) or drops too low (wasted resources).

---
**Next Steps:**
With Phase 1 defined, we can move on to **Phase 2**, which involves building the Gymnasium environment (`gym.Env`) in Python to simulate this cloud infrastructure based on the State Space, Action Space, and Reward Function defined above.
