# FlowMind AI 🚦
### Intelligent Traffic Signal Control Using Deep Reinforcement Learning

FlowMind AI is an intelligent traffic signal control system that uses **Reinforcement Learning (RL)** to optimize traffic flow at a simulated four-way intersection. It combines the SUMO traffic simulator with Python-based AI agents to make adaptive traffic signal decisions and compare their performance against conventional traffic control strategies.

The project provides an interactive dashboard where users can observe simulations, compare AI controllers, manually interact with traffic signals, and analyze performance metrics.

---

## 📌 Project Overview

Traditional traffic signals often operate using fixed timings, which do not adapt to changing traffic conditions. FlowMind AI explores how reinforcement learning can improve traffic management by dynamically allocating green signal time based on traffic conditions.

The system implements two reinforcement learning algorithms:

- **Deep Q-Network (DQN)**
- **Proximal Policy Optimization (PPO)**

Their performance is compared with:

- Rule-Based Traffic Control
- Fixed-Time Traffic Control

---

## ✨ Features

- **AI vs AI:** Compare two traffic controllers simultaneously under identical traffic demand and random seed conditions.
- **Human vs AI:** Compete against an AI-controlled traffic signal by manually changing signal states.
- **Live Simulation:** Observe traffic movement and monitor traffic conditions in real time.
- **Interactive Traffic Signals:** Clickable traffic lights for manual signal control.
- **Performance Analysis:** Evaluate controllers using waiting time, queue length, and vehicle arrival metrics.
- **Trained Reinforcement Learning Models:** Use previously trained DQN and PPO models for simulation.
- **Results Logging:** Save simulation results in CSV format.
- **Interactive Dashboard:** Navigate different modules through a graphical interface.

---

## 🧠 Traffic Controllers

| Controller | Description |
|---|---|
| DQN | Uses Deep Q-Learning to select traffic signal actions. |
| PPO | Uses Proximal Policy Optimization to make adaptive signal decisions. |
| Rule-Based | Makes decisions based on observed traffic conditions and queue information. |
| Fixed-Time | Uses predefined traffic signal timings. |

The DQN and PPO models are trained separately and their saved weights are loaded during evaluation.

---

## 🛠️ Technologies Used

- **Python** – Main programming language
- **SUMO** – Microscopic traffic simulation
- **TraCI** – Interface for controlling SUMO through Python
- **PyTorch** – Deep learning and reinforcement learning models
- **Tkinter** – Graphical user interface
- **NumPy** – Numerical computations
- **CSV** – Simulation results storage

---

## 📊 Performance Evaluation

FlowMind AI evaluates traffic controllers using the following metrics:

| Metric | Description |
|---|---|
| Average Waiting Time | Average time vehicles spend waiting in traffic. |
| Average Queue Length | Average number of vehicles waiting at the intersection. |
| Vehicles Arrived | Total vehicles that successfully reach their destinations. |
| Simulation Duration | Total simulated time required to complete the traffic scenario. |

### Five-Seed Evaluation Results

| Controller | Mean Waiting Time (s) | Mean Queue Length | Vehicles Arrived |
|---|---:|---:|---:|
| PPO | 3.0272 | 0.9959 | 1,200 |
| DQN | 3.0728 | 1.0105 | 1,200 |
| Rule-Based | 5.5220 | 1.8160 | 1,200 |
| Fixed-Time | 12.2400 | 3.9940 | 1,200 |

**Observation:** In this evaluation, PPO achieved the lowest average waiting time, closely followed by DQN. Both reinforcement learning controllers outperformed the Rule-Based and Fixed-Time controllers in the simulated environment.

*Note: These results represent the specific simulation configuration and evaluation scenarios used in this project. They should not be interpreted as guaranteed real-world traffic performance.*

---

## 📁 Project Structure

```text
FlowMind-AI/
│
├── agents/
│   ├── dqn_agent.py
│   ├── ppo_agent.py
│   └── ...
│
├── simulation/
│   ├── SUMO network files
│   ├── route files
│   └── traffic demand files
│
├── evaluation/
│   ├── evaluation scripts
│   └── comparison scripts
│
├── results/
│   ├── trained model checkpoints
│   └── evaluation CSV files
│
├── dashboard.py
├── ai_vs_ai_dashboard.py
├── human_vs_ai_dashboard.py
├── requirements.txt
└── README.md
```

*The structure above is a simplified overview. Additional Python modules and configuration files may be present in the repository.*

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/FlowMind-AI.git
cd FlowMind-AI
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install SUMO

Download and install SUMO from:

https://sumo.dlr.de/docs/Installing/index.html

Make sure SUMO is installed and its `bin` directory is available through your system PATH.

TraCI must also be accessible to your Python environment. Follow the SUMO documentation if additional configuration is required.

### 5. Run FlowMind AI

```bash
python dashboard.py
```

The graphical dashboard will open, allowing you to access the available simulation modules.

---

## 🖥️ Application Modules

### 1. AI vs AI
Compare two selected traffic controllers simultaneously and observe their performance under the same traffic demand.

### 2. Human vs AI
Manually control traffic signals while an AI controller manages the opposing traffic direction.

### 3. Live Simulation
Run a traffic simulation and observe vehicle movement, traffic signal states, and intersection activity.

### 4. Results & Analysis
Review recorded simulation experiments and compare traffic performance using collected metrics.

### 5. User Manual
Access instructions and explanations for the application's modules and functionality.

---

## 📸 Screenshots

Screenshots of the application can be added here.

Suggested screenshots:

- Home Dashboard
- AI vs AI Simulation
- Human vs AI Simulation
- Live Traffic Simulation
- Results & Analysis

---

## 🔮 Future Improvements

Potential future enhancements include:

- Extending the system to multiple intersections.
- Integrating real-world traffic datasets.
- Implementing continuous reinforcement learning.
- Exploring additional reinforcement learning algorithms.
- Introducing emergency vehicle prioritization.
- Improving pedestrian traffic management.
- Deploying the application through a web-based interface.

---

## 🎯 Project Goal

The primary goal of FlowMind AI is to demonstrate how reinforcement learning can be applied to intelligent traffic signal management and how adaptive AI-based controllers can be evaluated against traditional traffic control approaches.

---

## 📚 References

1. Mnih, V., et al. (2015). *Human-level control through deep reinforcement learning.* Nature. https://doi.org/10.1038/nature14236
2. Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms.* https://arxiv.org/abs/1707.06347
3. López, P. A., et al. (2018). *Microscopic Traffic Simulation using SUMO.* IEEE ITSC. https://doi.org/10.1109/ITSC.2018.8569938
4. SUMO Documentation: https://sumo.dlr.de/docs/
5. TraCI Documentation: https://sumo.dlr.de/docs/TraCI.html
6. PyTorch Documentation: https://pytorch.org/docs/stable/index.html
7. Python Documentation: https://docs.python.org/3/

---

**FlowMind AI — Making Traffic Signals Smarter with Reinforcement Learning.** 🚦
