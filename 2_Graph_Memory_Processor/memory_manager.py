# -*- coding: utf-8 -*-
"""
Memory manager component that processes observations, updates the spatial graph,
and translates topology into textual representations for the Actor LLM.
"""

import torch
from typing import Dict, List, Tuple, Any

# Support both absolute package import and relative local import
try:
    from RLAW_Implementation.2_Graph_Memory_Processor.scene_graph import SemanticSceneGraph
    from RLAW_Implementation.2_Graph_Memory_Processor.gat_layers import GATModel
except ImportError:
    from scene_graph import SemanticSceneGraph
    from gat_layers import GATModel

class GraphMemoryManager:
    """Orchestrates scene graph updates and compiles structural memory context for the LLM."""
    
    def __init__(self, feature_dim: int = 16):
        self.scene_graph = SemanticSceneGraph()
        self.feature_dim = feature_dim
        self.gat = GATModel(num_features=feature_dim, hidden_dim=8, num_classes=feature_dim)
        
        # Dummy embedding dictionary for simplicity (maps words/features to vectors)
        self.vocab_features = {}

    def _get_feature_vector(self, node_name: str) -> torch.Tensor:
        """Helper to yield a feature vector representing the node's semantic profile."""
        if node_name not in self.vocab_features:
            # Initialize with random features
            self.vocab_features[node_name] = torch.randn(self.feature_dim)
        return self.vocab_features[node_name]

    def update_memory_from_observation(self, observation: str, action: str = ""):
        """Parses environment interactions and updates the internal graph database."""
        # Clean inputs
        obs_lower = observation.lower()
        act_lower = action.lower() if action else ""
        
        # Simple heuristic parser representing language understanding of scene transitions
        if "you see a" in obs_lower:
            # E.g., "you see a table and a sponge"
            parts = obs_lower.split("see a")[-1].replace(".", "").split("and")
            for part in parts:
                obj = part.strip()
                if obj:
                    self.scene_graph.add_entity(obj, "object")
                    
        if "in" in act_lower or "on" in act_lower:
            # E.g., "put sponge in sink" or "clean sponge with faucet"
            words = act_lower.split()
            if len(words) >= 4:
                obj = words[1]
                relation = words[2]  # in / on / with
                target = words[3]
                self.scene_graph.add_relation(obj, relation, target)
                
        if "clean" in act_lower and "sponge" in act_lower:
            self.scene_graph.update_node_state("sponge", "clean")

    def run_gat_processing(self) -> torch.Tensor:
        """Executes deep message-passing to propagate entity state properties."""
        adj, node_to_idx = self.scene_graph.generate_adjacency_tensor()
        num_nodes = len(node_to_idx)
        if num_nodes == 0:
            return torch.empty(0)
            
        # Build raw feature matrix
        x = torch.stack([self._get_feature_vector(node) for node in node_to_idx.keys()])
        
        # Run Graph Attention Model
        self.gat.eval()
        with torch.no_grad():
            node_representations = self.gat(x, adj)
            
        return node_representations

    def serialize_graph_to_text(self) -> str:
        """Transforms structural graph topology into a compact textual summary for prompt insertion."""
        if not self.scene_graph.graph.nodes:
            return "Graph Memory is currently empty."
            
        lines = []
        for node, attrs in self.scene_graph.graph.nodes(data=True):
            category = attrs.get("category", "unknown")
            state = attrs.get("state", "unknown")
            relations = []
            
            # Find outgoing edges representing relations
            for _, neighbor, edge_attrs in self.scene_graph.graph.out_edges(node, data=True):
                rel = edge_attrs.get("relation", "connected to")
                relations.append(f"{rel} {neighbor}")
                
            rel_str = ", ".join(relations) if relations else "isolated"
            lines.append(f"- Entity: '{node}' ({category}), State: '{state}', Relations: [{rel_str}]")
            
        return "Graph Memory Representation:\n" + "\n".join(lines)
