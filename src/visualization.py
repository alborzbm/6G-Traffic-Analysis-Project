# src/visualization.py

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import config

def plot_prediction_results(predicted_df):
    """Plots the actual vs. predicted throughput for each link."""
    print("Plotting prediction results...")
    unique_links = predicted_df["Link_ID"].unique()
    for link in unique_links:
        link_data = predicted_df[predicted_df["Link_ID"] == link]
        plt.figure(figsize=(12, 6))
        plt.plot(link_data["Time"].values, link_data["Current_Moving_Average_throughput"].values, label="Actual Throughput")
        plt.plot(link_data["Time"].values, link_data["Predicted_Moving_Average_throughput"].values, label="Predicted Throughput", linestyle='--')
        plt.xlabel("Time")
        plt.ylabel("Throughput (Mbps)")
        plt.title(f"Throughput Prediction for Link {link}")
        plt.legend()
        plt.grid(True)
        # Save the plot
        plot_path = f"{config.ARTIFACTS_DIR}prediction_link_{link}.png"
        plt.savefig(plot_path)
        print(f"Saved plot to {plot_path}")
        plt.close() # Close plot to avoid displaying it in console

def plot_rl_training_curves(rewards, path_lengths):
    """Plots the rewards and path lengths from the Q-learning training."""
    print("Plotting RL training curves...")
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(rewards)
    plt.xlabel('Episode')
    plt.ylabel('Sum of Rewards')
    plt.title('Rewards per Episode')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(path_lengths)
    plt.xlabel('Episode')
    plt.ylabel('Path Length')
    plt.title('Path Length per Episode')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(config.RL_PLOT_FILE)
    print(f"Saved RL training plot to {config.RL_PLOT_FILE}")
    plt.close()

def plot_network_topology(G, optimal_path=None):
    """Creates a professional visualization of the network topology."""
    print("Plotting network topology...")
    pos = {}
    core_center = np.array([0, 0])
    core_r, gnb_r, ue_r = 0.8, 3.2, 1.2

    for i, node in enumerate(config.CORE_NODES):
        angle = 2 * np.pi * i / len(config.CORE_NODES)
        pos[node] = core_center + core_r * np.array([np.cos(angle), np.sin(angle)])

    for i, node in enumerate(config.GNB_NODES):
        angle = 2 * np.pi * i / len(config.GNB_NODES) + np.pi / 4
        pos[node] = core_center + gnb_r * np.array([np.cos(angle), np.sin(angle)])

    for gnb in config.GNB_NODES:
        gnb_angle = np.arctan2(pos[gnb][1], pos[gnb][0])
        gnb_num = gnb.split('_')[1]
        ues = [f"UE_{gnb_num}_{i}" for i in range(1, config.UES_PER_GNB + 1)]
        for j, ue in enumerate(ues):
            angle = (2 * np.pi * j / len(ues)) + gnb_angle
            pos[ue] = pos[gnb] + ue_r * np.array([np.cos(angle), np.sin(angle)])

    color_map = ['#FFB300' if n in config.CORE_NODES else '#1976D2' if n in config.GNB_NODES else '#90CAF9' for n in G.nodes]

    plt.figure(figsize=(16, 14))
    nx.draw_networkx_nodes(G, pos, node_size=1200, node_color=color_map, alpha=0.95)
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=1.0)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')

    if optimal_path:
        edges_opt = list(zip(optimal_path, optimal_path[1:]))
        nx.draw_networkx_edges(G, pos, edgelist=edges_opt, edge_color='red', width=3.0)

    plt.axis('off')
    plt.title('6G Network Topology with Optimal Path', fontsize=20, pad=20)
    plt.tight_layout()
    plt.savefig(config.TOPOLOGY_PLOT_FILE)
    print(f"Saved network topology plot to {config.TOPOLOGY_PLOT_FILE}")
    plt.close()