# src/topology.py

import networkx as nx
import pandas as pd
import numpy as np
import config

def build_network_topology():
    """Builds the 6G network topology with core nodes, gNBs, and UEs."""
    print("Building network topology...")
    
    # Create the network graph
    G = nx.Graph()
    
    # Add core nodes
    for node in config.CORE_NODES:
        G.add_node(node, type='core')
    
    # Add gNB nodes
    for node in config.GNB_NODES:
        G.add_node(node, type='gnb')
    
    # Add UE nodes for each gNB
    for gnb in config.GNB_NODES:
        gnb_num = gnb.split('_')[1]
        for i in range(1, config.UES_PER_GNB + 1):
            ue_name = f"UE_{gnb_num}_{i}"
            G.add_node(ue_name, type='ue', parent_gnb=gnb)
            # Connect UE to its gNB
            G.add_edge(ue_name, gnb)
    
    # Connect gNBs to core nodes
    for i, gnb in enumerate(config.GNB_NODES):
        # Connect to AMF
        G.add_edge(gnb, config.CORE_NODES[0])
        # Connect to SMF (if different from AMF)
        if len(config.CORE_NODES) > 1:
            G.add_edge(gnb, config.CORE_NODES[1])
        # Connect to UPF (if different from AMF and SMF)
        if len(config.CORE_NODES) > 2:
            G.add_edge(gnb, config.CORE_NODES[2])
    
    # Connect core nodes to each other
    for i in range(len(config.CORE_NODES)):
        for j in range(i + 1, len(config.CORE_NODES)):
            G.add_edge(config.CORE_NODES[i], config.CORE_NODES[j])
    
    # Create topology dataframe for mapping
    topology_data = []
    link_id = 1
    
    # Add core-to-core links
    for i in range(len(config.CORE_NODES)):
        for j in range(i + 1, len(config.CORE_NODES)):
            topology_data.append({
                'Link_ID': link_id,
                'Device_name_1': config.CORE_NODES[i],
                'Device_name_2': config.CORE_NODES[j],
                'Link_type': 'core-to-core'
            })
            link_id += 1
    
    # Add gNB-to-core links
    for gnb in config.GNB_NODES:
        for core in config.CORE_NODES:
            topology_data.append({
                'Link_ID': link_id,
                'Device_name_1': gnb,
                'Device_name_2': core,
                'Link_type': 'gnb-to-core'
            })
            link_id += 1
    
    # Add UE-to-gNB links
    for gnb in config.GNB_NODES:
        gnb_num = gnb.split('_')[1]
        for i in range(1, config.UES_PER_GNB + 1):
            ue_name = f"UE_{gnb_num}_{i}"
            topology_data.append({
                'Link_ID': link_id,
                'Device_name_1': ue_name,
                'Device_name_2': gnb,
                'Link_type': 'ue-to-gnb'
            })
            link_id += 1
    
    topology_df = pd.DataFrame(topology_data)
    
    print(f"Network topology built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    print(f"Core nodes: {config.CORE_NODES}")
    print(f"gNB nodes: {config.GNB_NODES}")
    print(f"UEs per gNB: {config.UES_PER_GNB}")
    
    return G, topology_df

