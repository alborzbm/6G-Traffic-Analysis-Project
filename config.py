# config.py

# ─── PATHS ───────────────────────────────────────────────────────────────────
DATA_FILE = "data/Dataset.csv"
ARTIFACTS_DIR = "artifacts/"
PREDICTIONS_FILE = f"{ARTIFACTS_DIR}predicted_output.csv"
ROUTING_OUTPUT_FILE = f"{ARTIFACTS_DIR}optimal_routing_output.csv"
TOPOLOGY_PLOT_FILE = f"{ARTIFACTS_DIR}network_topology.png"
RL_PLOT_FILE = f"{ARTIFACTS_DIR}rl_training_curves.png"

# ─── SP-LSTM MODEL PARAMETERS ────────────────────────────────────────────────
LSTM_UNITS = 64
LSTM_EPOCHS = 10
LSTM_BATCH_SIZE = 32
LSTM_VALIDATION_SPLIT = 0.2
LSTM_INITIAL_LR = 0.01
LSTM_DECAY_STEPS = 100000
LSTM_DECAY_RATE = 0.96

# ─── Q-LEARNING PARAMETERS ────────────────────────────────────────────────────
RL_EPISODES = 100
RL_ALPHA = 0.5      # Learning Rate
RL_GAMMA = 0.95     # Discount Factor
RL_EPSILON = 0.1    # Epsilon for ε-greedy

# ─── TOPOLOGY PARAMETERS ──────────────────────────────────────────────────────
CORE_NODES = ["AMF_3", "SMF_2", "UPF_1"]
GNB_NODES = ["gNB_2", "gNB_7", "gNB_8", "gNB_18"]
UES_PER_GNB = 16

# ─── Q-LEARNING ROUTING ───────────────────────────────────────────────────────
# Define the start and end nodes for finding the optimal path
OPTIMAL_PATH_START = 'gNB_18'
OPTIMAL_PATH_END = 'gNB_8'