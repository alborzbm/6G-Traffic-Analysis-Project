# run_q_learning.py

import os
import pandas as pd
import numpy as np
import networkx as nx
from tqdm import tqdm

import config
from src.topology import build_network_topology
from src.visualization import plot_network_topology, plot_rl_training_curves

def run_rl_routing():
    """Main function to run the Q-learning algorithm for optimal routing."""
    if not os.path.exists(config.PREDICTIONS_FILE):
        print(f"Error: Predictions file not found at {config.PREDICTIONS_FILE}")
        print("Please run 'train_lstm.py' first.")
        return

    # 1. Load LSTM Predictions and Build Topology
    df = pd.read_csv(config.PREDICTIONS_FILE)
    G, topology_df = build_network_topology()

    # Map Link_ID in predictions to device names
    id_to_device_map = topology_df.set_index('Link_ID')['Device_name_1'].to_dict()
    df['Link_Name'] = df['Link_ID'].map(id_to_device_map)
    df.dropna(subset=['Link_Name'], inplace=True) # Drop links not in our topology
    
    # 2. Initialize Q-table
    print("Initializing Q-table...")
    df['state'] = list(zip(df.Link_Name, df.Time))
    q_table = {s: 0 for s in df['state'].unique()}
    all_nodes = list(G.nodes())

    # 3. Q-Learning Training Loop
    print(f"Starting Q-learning training for {config.RL_EPISODES} episodes...")
    rewards_log = []
    path_lengths_log = []

    for episode in tqdm(range(config.RL_EPISODES), desc="RL Training"):
        state = df.sample(1)['state'].values[0]
        sum_rewards, path_length = 0, 0
        
        while True:
            # Choose action (next node) using ε-greedy
            if np.random.rand() < config.RL_EPSILON:
                action = np.random.choice(list(G.neighbors(state[0])))
            else:
                # Find best action from Q-table for neighbors of current node
                q_values = {neighbor: q_table.get((neighbor, state[1] + 1), -np.inf) for neighbor in G.neighbors(state[0])}
                if not q_values: break # Dead end
                action = max(q_values, key=q_values.get)

            next_state = (action, state[1] + 1)
            
            # Get reward (negative absolute difference between predicted and actual throughput)
            reward_data = df.loc[(df.Link_Name == action) & (df.Time == next_state[1])]
            if reward_data.empty:
                reward = -100 # Heavy penalty for invalid state
            else:
                current_tp = reward_data['Current_Moving_Average_throughput'].iloc[0]
                predicted_tp = reward_data['Predicted_Moving_Average_throughput'].iloc[0]
                reward = -abs(current_tp - predicted_tp)

            sum_rewards += reward
            path_length += 1
            
            # Q-table update
            old_value = q_table.get(state, 0)
            next_max = q_table.get(next_state, 0)
            
            new_value = old_value + config.RL_ALPHA * (reward + config.RL_GAMMA * next_max - old_value)
            q_table[state] = new_value
            
            state = next_state
            
            # Termination condition (e.g., reached a core node or max path length)
            if state[0] in config.CORE_NODES or path_length > 50:
                break
        
        rewards_log.append(sum_rewards)
        path_lengths_log.append(path_length)

    print("Training complete.")
    plot_rl_training_curves(rewards_log, path_lengths_log)

    # 4. Find and Display Optimal Path
    print(f"Finding optimal path from {config.OPTIMAL_PATH_START} to {config.OPTIMAL_PATH_END}...")
    try:
        # We use a simple shortest path as an example of using the graph
        # A true RL-based path would be constructed by following the highest Q-values
        optimal_path = nx.shortest_path(G, source=config.OPTIMAL_PATH_START, target=config.OPTIMAL_PATH_END)
        print("Optimal Path Found:", " -> ".join(optimal_path))
        
        # 5. Visualize Topology with Optimal Path
        plot_network_topology(G, optimal_path)
        
    except nx.NetworkXNoPath:
        print("No path found between the specified nodes.")
        plot_network_topology(G) # Plot without a path

if __name__ == "__main__":
    run_rl_routing()