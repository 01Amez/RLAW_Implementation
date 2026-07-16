#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2: Graph-Attention Memory Processor
This script acts as the main entry point for the graph memory processor.
It imports classes from its sub-components and contains a self-contained unit test.
"""

import sys
import os

try:
    from RLAW_Implementation.2_Graph_Memory_Processor.gat_layers import GraphAttentionLayer, GATModel
    from RLAW_Implementation.2_Graph_Memory_Processor.scene_graph import SemanticSceneGraph
    from RLAW_Implementation.2_Graph_Memory_Processor.memory_manager import GraphMemoryManager
except ImportError:
    # Fallback to local import if run directly from this folder
    from gat_layers import GraphAttentionLayer, GATModel
    from scene_graph import SemanticSceneGraph
    from memory_manager import GraphMemoryManager

# Expose definitions for external imports
__all__ = ["GraphAttentionLayer", "GATModel", "SemanticSceneGraph", "GraphMemoryManager"]

if __name__ == "__main__":
    # Test initialization and execution
    memory_manager = GraphMemoryManager(feature_dim=16)
    
    # Simulate environment state observation inputs
    print("Updating Graph Memory from raw observations...")
    memory_manager.update_memory_from_observation("You see a sponge and a faucet.")
    memory_manager.update_memory_from_observation("You see a sink.")
    memory_manager.update_memory_from_observation("Clean sponge with faucet", action="clean sponge in sink")
    
    # Verify graph compilation
    adj, node_to_idx = memory_manager.scene_graph.generate_adjacency_tensor()
    print(f"Adjacency matrix shape: {adj.shape}")
    print(f"Nodes compiled: {list(node_to_idx.keys())}")
    
    # Run GAT message passing
    features = memory_manager.run_gat_processing()
    print(f"GAT Output representations shape: {features.shape}")
    
    # Print serialized representation
    serialized_str = memory_manager.serialize_graph_to_text()
    print("\n--- Serialized Graph Memory (to be appended to LLM Prompt) ---")
    print(serialized_str)
