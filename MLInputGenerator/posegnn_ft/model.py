from .posegnn.model import PosEGNN

import torch
import torch.nn as nn

from torch_geometric.nn import global_mean_pool

from pathlib import Path
import os

class PosEGNN_FT(nn.Module):
    def __init__(self):

        super(PosEGNN_FT, self).__init__()

        self.intermediate_size = 256
        self.hidden_size = 256

        self.regressor = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size, self.intermediate_size),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(self.intermediate_size, 1)
        )

    def forward(self, batch):
        output_dict = self.transformer(batch)

        node_emb =  output_dict['embedding_0']

        node_emb = node_emb[..., -1].squeeze()

        graph_emb = global_mean_pool(node_emb, batch.batch)

        return self.regressor(graph_emb)
    
    def getEmbeddings(self, batch, layer_idx):
        output_dict = self.transformer(batch)
        node_emb =  output_dict['embedding_0']

        node_emb = node_emb[..., layer_idx].squeeze(2)

        graph_emb = global_mean_pool(node_emb, batch.batch)

        return graph_emb


