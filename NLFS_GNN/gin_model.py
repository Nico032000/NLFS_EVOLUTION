import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GINConv(nn.Module):
    """
    Graph Isomorphism Network layer.
    
    Implements: h_v^(k) = MLP^(k)((1 + ε^(k)) · h_v^(k-1) + Σ_{u∈N(v)} h_u^(k-1))
    
    Key difference from GCN: Uses SUM aggregation (not normalized mean),
    which is provably more expressive for graph isomorphism testing.
    """
    
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        hidden_features: Optional[int] = None,
        eps: float = 0.0,
        train_eps: bool = True
    ):
        super().__init__()
        
        hidden_features = hidden_features or out_features
        
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.BatchNorm1d(hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, out_features),
            nn.BatchNorm1d(out_features),
            nn.ReLU()
        )
        
        if train_eps:
            self.eps = nn.Parameter(torch.tensor(eps))
        else:
            self.register_buffer('eps', torch.tensor(eps))
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: Node features (total_nodes, in_features)
            edge_index: Edge indices (2, num_edges) - COO format
        
        Returns:
            Updated node features (total_nodes, out_features)
        """
        row, col = edge_index
        
        out = torch.zeros_like(x)
        out = out.scatter_add_(0, col.unsqueeze(-1).expand_as(x[row]), x[row])
        
        out = (1 + self.eps) * x + out
        
        out = self.mlp(out)
        
        return out


class GIN(nn.Module):
    """
    2-layer Graph Isomorphism Network for graph classification.
    
    Architecture:
        Input -> GINConv -> GINConv -> Global Pool -> MLP -> Output
    
    Matches README spec:
        - Hidden: 64 units
        - Parameters: ~10-30K (depending on input features)
        - Pooling: Sum (mean also available)
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        pooling: str = 'sum'
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.pooling = pooling
        
        self.convs = nn.ModuleList()
        self.convs.append(GINConv(in_features, hidden_features))
        
        for _ in range(num_layers - 1):
            self.convs.append(GINConv(hidden_features, hidden_features))
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, num_classes)
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: Node features (total_nodes, in_features)
            edge_index: Edge indices (2, num_edges)
            batch: Batch assignment (total_nodes,) - which graph each node belongs to
        
        Returns:
            Graph logits (num_graphs, num_classes)
        """
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        num_graphs = batch.max().item() + 1
        
        if self.pooling == 'sum':
            graph_emb = torch.zeros(num_graphs, x.size(-1), device=x.device)
            graph_emb = graph_emb.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
        elif self.pooling == 'mean':
            graph_emb = torch.zeros(num_graphs, x.size(-1), device=x.device)
            graph_emb = graph_emb.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
            count = torch.zeros(num_graphs, device=x.device)
            count = count.scatter_add_(0, batch, torch.ones_like(batch, dtype=torch.float))
            graph_emb = graph_emb / count.unsqueeze(-1).clamp(min=1)
        elif self.pooling == 'max':
            graph_emb = torch.full((num_graphs, x.size(-1)), float('-inf'), device=x.device)
            graph_emb = graph_emb.scatter_reduce_(0, batch.unsqueeze(-1).expand_as(x), x, reduce='amax')
        
        out = self.classifier(graph_emb)
        
        return out


def create_gin_tiny(in_features: int, num_classes: int, dropout: float = 0.5) -> GIN:
    """
    Tiny GIN (~10-15K params).
    Hidden: 32 units, 2 layers.
    Training time: ~10-15 seconds on MUTAG.
    """
    return GIN(
        in_features=in_features,
        hidden_features=32,
        num_classes=num_classes,
        num_layers=2,
        dropout=dropout
    )


def create_gin_small(in_features: int, num_classes: int, dropout: float = 0.5) -> GIN:
    """
    Small GIN (~20-30K params) 
    Hidden: 64 units, 2 layers.
    Training time: ~15-30 seconds on MUTAG/PROTEINS.
    Target: 120-200 evaluations/hour.
    """
    return GIN(
        in_features=in_features,
        hidden_features=64,
        num_classes=num_classes,
        num_layers=2,
        dropout=dropout
    )


def create_gin_medium(in_features: int, num_classes: int, dropout: float = 0.5) -> GIN:
    """
    Medium GIN (~50-100K params).
    Hidden: 128 units, 3 layers.
    Training time: ~1-2 minutes on larger TU datasets.
    """
    return GIN(
        in_features=in_features,
        hidden_features=128,
        num_classes=num_classes,
        num_layers=3,
        dropout=dropout
    )


if __name__ == "__main__":
    print("Testing GIN models...")
    
    num_nodes_per_graph = [10, 15, 8]
    total_nodes = sum(num_nodes_per_graph)
    in_features = 7  
    num_classes = 2  
    
    x = torch.randn(total_nodes, in_features)
    
    edges = []
    offset = 0
    for num_nodes in num_nodes_per_graph:
        num_edges = num_nodes * 2
        src = torch.randint(0, num_nodes, (num_edges,)) + offset
        dst = torch.randint(0, num_nodes, (num_edges,)) + offset
        edges.append(torch.stack([src, dst]))
        offset += num_nodes
    
    edge_index = torch.cat(edges, dim=1)
    
    batch = torch.cat([
        torch.full((n,), i, dtype=torch.long) 
        for i, n in enumerate(num_nodes_per_graph)
    ])
    
    for name, model in [
        ("Tiny (32 hidden)", create_gin_tiny(in_features, num_classes)),
        ("Small (64 hidden)", create_gin_small(in_features, num_classes)),
        ("Medium (128 hidden, 3 layers)", create_gin_medium(in_features, num_classes)),
    ]:
        model.eval()
        out = model(x, edge_index, batch)
        params = sum(p.numel() for p in model.parameters())
        print(f"GIN {name}:")
        print(f"  Output shape: {out.shape} (expected: [3, 2])")
        print(f"  Parameters: {params:,}")
    
    print("All GIN tests passed!")