# 6G Network Analysis Project: SP-LSTM & Q-Learning

Welcome to my implementation of an advanced framework for 6G network traffic analysis. This project was a personal undertaking to explore and apply the concepts from the academic paper, **"Advancing 6G Network Performance: AI/ML Framework for Proactive Management and Dynamic Optimal Routing."**

My goal was to challenge myself by building a complex, two-tiered AI/ML system from the ground up, deepening my understanding of custom neural network layers and reinforcement learning in a practical networking scenario.

<br>

## About The Project

This project tackles the challenge of managing next-generation 6G networks through a dual-layered AI/ML approach:

1.  **Forecasting with SP-LSTM**: I implemented the custom **Speed-optimized LSTM (SP-LSTM)** model to proactively predict network congestion based on traffic patterns. This involved creating a custom Keras layer to match the paper's architecture.

2.  **Dynamic Routing with Q-Learning**: Using the predictions from the SP-LSTM model, I implemented a **Q-learning** agent to find the most efficient data routing paths dynamically. This agent learns to avoid congestion and optimize network performance in real-time.

---

## My Contributions

While this project is rooted in the concepts of the original paper, I have made significant architectural and functional enhancements to create a more robust and flexible implementation.

-   **Custom Network Topology from Scratch**: A major contribution of this project is the **programmatic creation of the network topology**. Instead of using a pre-existing simulator file like NetSim, I designed and built the entire network graph—including core nodes, gNBs, and UEs—from the ground up using Python's **`networkx` library**. This provides a fully code-based, transparent, and easily modifiable topology.

-   **Complete Code Refactoring**: I re-engineered the entire codebase from a series of scripts into a clean, modular project. This involved separating concerns into distinct modules for **data loading (`data_loader.py`)**, the **model architecture (`model.py`)**, and **visualizations (`visualization.py`)**, making the project much easier to read, maintain, and extend.

-   **Centralized Configuration**: To facilitate experimentation, I introduced a central `config.py` file. This allows for easy adjustment of all key hyperparameters—such as learning rates, model size, and episode counts—without needing to search through the codebase.

-   **Enhanced Visualization Suite**: I created a dedicated module for generating all plots. This includes the dynamic comparison of predicted vs. actual throughput, RL training curves, and a professional, multi-layered visualization of the network topology with the final optimal path highlighted.

---

## Project Structure

I structured the project to be clean and maintainable:

```
/my_6g_project/
|
|-- data/
|   |-- Dataset.csv
|
|-- artifacts/
|   |-- (Outputs are saved here)
|
|-- src/
|   |-- data_loader.py, model.py, etc.
|
|-- config.py
|-- train_lstm.py
|-- run_q_learning.py
|-- requirements.txt
|-- README.md
```

---

## How to Run

### 1. Setup

First, clone the repository and install the required dependencies:
```bash
git clone https://github.com/alborzbm/6G-Traffic-Analysis-Project.git
cd 6G-Traffic-Analysis-Project
pip install -r requirements.txt
```
Make sure `Dataset.csv` is in the `data/` folder.

### 2. Train the Prediction Model
```bash
python train_lstm.py
```
This script trains the SP-LSTM and saves the predictions to the `artifacts/` directory.

### 3. Run the Q-Learning Routing Algorithm
```bash
python run_q_learning.py
```
This script uses the predictions to find and visualize the optimal network path.

---

## Expected Results

The goal of this implementation is to reproduce the key findings from the original paper, which demonstrated:
-   **High Prediction Accuracy** (approx. 99.998%).
-   **Faster Training Times** for SP-LSTM compared to traditional LSTM.
-   **Effective Path Optimization** via the Q-learning agent.

My personal experiments and results can be found by running the scripts as described above.

---

## Acknowledgements

This project would not have been possible without the foundational research presented in the following paper. I am grateful to the original authors for sharing their innovative work.

-   **Paper**: "Advancing 6G Network Performance: AI/ML Framework for Proactive Management and Dynamic Optimal Routing"
-   **Authors**: Petro Mushidi Tshakwanda, Sisay Tadesse Arzo, and Michael Devetsikiotis
-   **DOI**: [10.1109/OJCS.2024.3398540](https://doi.org/10.1109/OJCS.2024.3398540)
