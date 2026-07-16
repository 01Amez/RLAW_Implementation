# -*- coding: utf-8 -*-
"""
Custom Graph Attention Network (GAT) Layers and Models.
Implements the mathematical formulation from Equations 10 and 11 in the RLAW paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphAttentionLayer(nn.Module):
    """
    Custom Graph Attention Network (GAT) Layer.
    Implements:
    alpha_{i,j} = softmax_j( LeakyReLU( a^T [W h_i || W h_j] ) )
    h_i^{(l+1)} = \sigma( \sum_{j \in N(i)} \alpha_{i,j} W h_j )
    """
    def __init__(self, in_features: int, out_features: int, alpha: float = 0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha

        # Learnable weight matrix W
        self.W = nn.Linear(in_features, out_features, bias=False)
        # Learnable attention parameter vector 'a' (size is 2 * out_features because of concatenation)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.W.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: Node feature matrix, shape [num_nodes, in_features]
            adj_matrix: Adjacency matrix, shape [num_nodes, num_nodes] (1 for neighbor, 0 otherwise)
        Returns:
            Updated node feature matrix, shape [num_nodes, out_features]
        """
        num_nodes = h.size(0)
        
        # Linear projection Wh: [num_nodes, out_features]
        Wh = self.W(h) 
        
        # Prepare concatenation inputs: repeat rows/cols to pair all nodes (i, j)
        # Wh_repeated_in_chunks: [num_nodes * num_nodes, out_features]
        Wh_repeated_in_chunks = Wh.repeat_interleave(num_nodes, dim=0)
        # Wh_repeated_alternating: [num_nodes * num_nodes, out_features]
        Wh_repeated_alternating = Wh.repeat(num_nodes, 1)
        
        # Concatenate pairs: [num_nodes * num_nodes, 2 * out_features]
        all_combinations_concat = torch.cat([Wh_repeated_in_chunks, Wh_repeated_alternating], dim=1)
        
        # Reshape to construct pairwise tensor: [num_nodes, num_nodes, 2 * out_features]
        all_combinations_concat = all_combinations_concat.view(num_nodes, num_nodes, 2 * self.out_features)
        
        # Compute raw attention scores: e_{i,j} = LeakyReLU( a^T [Wh_i || Wh_j] )
        # self.a is [2 * out_features, 1], so dot product results in [num_nodes, num_nodes, 1]
        e = self.leakyrelu(torch.matmul(all_combinations_concat, self.a).squeeze(2))
        
        # Mask out non-neighbors. Zero in adjacency matrix gets masked with -9e15
        zero_vec = -9e15 * torch.ones_like(e)
        attention_scores = torch.where(adj_matrix > 0, e, zero_vec)
        
        # Apply Softmax: alpha_{i,j}
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Perform neighborhood aggregation: \sum_{j} \alpha_{i,j} Wh_j
        h_prime = torch.matmul(attention_weights, Wh)
        
        return F.elu(h_prime)


class GATModel(nn.Module):
    """2-layer GAT Network processing scene feature representations."""
    def __init__(self, num_features: int, hidden_dim: int, num_classes: int):
        super(GATModel, self).__init__()
        self.gat1 = GraphAttentionLayer(num_features, hidden_dim)
        self.gat2 = GraphAttentionLayer(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = self.gat1(x, adj)
        x = self.gat2(x, adj)
        return x
