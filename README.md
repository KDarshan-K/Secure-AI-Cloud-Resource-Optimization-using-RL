# Secure AI-Based Cloud Resource Optimization Using Reinforcement Learning

**An intelligent approach to cloud resource allocation using Deep Q-Network (DQN), workload analysis, and security monitoring.**

## About the Project

Cloud computing provides flexible computing resources, but managing CPU, memory, energy consumption, and operational costs efficiently remains a challenge.

Traditional resource allocation methods often depend on fixed rules and may not adapt effectively to changing workloads. This project explores a Reinforcement Learning-based approach to make adaptive cloud resource allocation decisions.

A Deep Q-Network (DQN) agent interacts with a custom Gymnasium environment, observes workload conditions, and selects suitable resource allocation levels. The system also includes security monitoring scenarios to examine suspicious workload behaviour.

## Project Objectives

- Improve CPU and memory resource utilization.
- Reduce unnecessary resource allocation and wastage.
- Evaluate energy consumption and operational cost.
- Consider Service Level Agreement (SLA) compliance.
- Monitor suspicious workload behaviour.
- Compare DQN-based allocation with a traditional baseline.

## Key Features

- Custom cloud resource allocation environment using Gymnasium.
- Deep Q-Network implementation using Stable-Baselines3.
- Five resource allocation levels: 60%, 80%, 100%, 120%, and 150%.
- Multi-objective reward mechanism.
- Workload dataset processing.
- Traditional vs DQN performance comparison.
- Simulated security monitoring and attack scenarios.
- Interactive Streamlit dashboard.
- TensorBoard training visualization.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Gymnasium | Custom RL environment |
| Stable-Baselines3 | DQN implementation |
| PyTorch | Deep learning framework |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning utilities |
| Matplotlib | Visualization |
| Streamlit | Interactive dashboard |
| TensorBoard | Training monitoring |

## Dataset Sources

The project uses workload and billing data from:

1. Google Cluster Trace
2. Alibaba Cluster Data
3. Amazon Web Services Cost and Usage Reports (AWS CUR)

The prepared reinforcement learning dataset is stored in `datasets/rl_training_dataset.csv`.

Please refer to the original dataset providers for their terms of use and redistribution permissions.

## Project Structure

```text
Secure-AI-Cloud-Resource-Optimization/
│
├── datasets/
│   ├── google_cluster_trace.csv
│   ├── alibaba_cluster_trace.csv
│   ├── aws_cur_report.csv
│   └── rl_training_dataset.csv
│
├── results/
│   ├── comparison_results.csv
│   ├── dqn_evaluation.csv
│   └── summary.csv
│
├── saved_models/
│   └── cloud_dqn_model.zip
│
├── environment.py
├── train.py
├── test_env.py
├── evaluate.py
├── comparison.py
├── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Secure-AI-Cloud-Resource-Optimization
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Run the following commands from the project root directory.

### 1. Test the environment

```bash
python test_env.py
```

### 2. Train the DQN model

```bash
python train.py
```

The trained model is saved in the `saved_models/` directory, according to the training script configuration.

### 3. Evaluate the model

```bash
python evaluate.py
```

### 4. Compare resource allocation methods

```bash
python comparison.py
```

### 5. Launch the Streamlit dashboard

```bash
python -m streamlit run app.py
```

Open the dashboard at:

http://localhost:8501

## TensorBoard Monitoring

TensorBoard can be used to visualize training metrics recorded by the training process.

```bash
python -m tensorboard.main --logdir=logs
```

Open:

http://localhost:6006

## Security Monitoring

The security module includes simulated scenarios for examining:

- Normal workload operation.
- Unauthenticated telemetry spoofing attempts.
- Load inflation.
- Simulated UDP flood activity.
- Load suppression and recovery.
- Forensic checks and hash-chain integrity verification.

These scenarios are used to evaluate security monitoring behaviour in the project environment.

## Performance Evaluation

The system evaluates resource allocation using the following metrics:

- CPU utilization
- Memory utilization
- Resource wastage
- SLA violations
- Estimated energy consumption
- Estimated operational cost
- Security-risk indicator
- Allocation efficiency

The `results/` directory contains the available evaluation and comparison outputs.

## Limitations

- Resource allocation is evaluated in a simulated, dataset-driven environment.
- The system does not directly control production cloud infrastructure.
- Energy and cost values are model-based estimates.
- Security scenarios are simulated and do not represent complete production-grade cloud protection.

## Future Enhancements

- Integration with live cloud infrastructure.
- Advanced reinforcement learning algorithms.
- Improved security-aware resource allocation.
- Real-time workload monitoring.
- More extensive workload datasets.
- Automated cloud scaling and deployment.

## Author

**Ayush**  
Computer Science and Engineering

## Academic Project

Developed as a final-year engineering project focused on Reinforcement Learning, Cloud Computing, and Security Monitoring.