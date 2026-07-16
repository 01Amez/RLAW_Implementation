# -*- coding: utf-8 -*-
"""
Logical semantic scene graph manager using networkx to track nodes and edges.
"""

import networkx as nx
import torch
from typing import Dict, Tuple, Any

class SemanticSceneGraph:
    """Logical graph representing entities, categories, and relative positions in the environment."""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        
    def add_entity(self, name: str, category: str):
        """Adds a physical entity (e.g., room, container, object) as a node."""
        if not self.graph.has_node(name):
            self.graph.add_node(name, category=category, state="unknown")
            
    def add_relation(self, source: str, relation: str, target: str):
        """Adds a directional relation (e.g., 'sponge' -> 'inside' -> 'sink')."""
        self.add_entity(source, "object")
        self.add_entity(target, "container" if "room" not in target else "room")
        self.graph.add_edge(source, target, relation=relation)
        
    def update_node_state(self, node: str, state: str):
        """Updates attributes of a node (e.g., 'sponge' state to 'clean')."""
        if self.graph.has_node(node):
            self.graph.nodes[node]["state"] = state

    def generate_adjacency_tensor(self) -> Tuple[torch.Tensor, Dict[str, int]]:
        """Compiles the networkx graph into PyTorch tensors for GAT processing."""
        nodes = list(self.graph.nodes)
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        num_nodes = len(nodes)
        
        # Add self-loops to adjacency
        adj = torch.eye(num_nodes)
        for u, v in self.graph.edges:
            adj[node_to_idx[u], node_to_idx[v]] = 1.0
            
        return adj, node_to_idx
