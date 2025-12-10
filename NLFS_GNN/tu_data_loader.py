import torch
import numpy as np
import os
import urllib.request
import zipfile
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass


@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    num_nodes: int


class TUDataset:
    """
    TU Dataset for graph classification.
    
    Supported datasets:
        - MUTAG: 188 graphs, molecular mutagenicity
        - PROTEINS: 1,113 graphs, enzyme classification
        - PTC_MR: 344 graphs, carcinogenicity
        - NCI1: 4,110 graphs, anti-cancer activity
    
    Attributes:
        graphs: List of GraphData objects
        num_classes: Number of classes
        num_features: Number of node features
    """
    
    URLS = {
        'MUTAG': 'https://www.chrsmrrs.com/graphkerneldatasets/MUTAG.zip',
        'PROTEINS': 'https://www.chrsmrrs.com/graphkerneldatasets/PROTEINS.zip',
        'PTC_MR': 'https://www.chrsmrrs.com/graphkerneldatasets/PTC_MR.zip',
        'NCI1': 'https://www.chrsmrrs.com/graphkerneldatasets/NCI1.zip',
    }
    
    def __init__(
        self,
        name: str = 'MUTAG',
        root: str = './data',
        device: Optional[torch.device] = None
    ):
        self.name = name
        self.root = os.path.join(root, name)
        self.device = device or torch.device('cpu')
        
        self._download()
        self._load()
        
        self.to(self.device)
    
    def _download(self):
        """Download dataset if not present."""
        os.makedirs(self.root, exist_ok=True)
        
        indicator_file = os.path.join(self.root, f'{self.name}_A.txt')
        if os.path.exists(indicator_file):
            return
        
        if self.name not in self.URLS:
            raise ValueError(f"Unknown dataset: {self.name}. Available: {list(self.URLS.keys())}")
        
        print(f"Downloading {self.name} dataset...")
        
        url = self.URLS[self.name]
        zip_path = os.path.join(self.root, f'{self.name}.zip')
        
        try:
            urllib.request.urlretrieve(url, zip_path)
            
            # Extract
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(os.path.dirname(self.root))
            
            os.remove(zip_path)
            print(f"Download complete!")
            
        except Exception as e:
            print(f"Download failed: {e}")
            print("Creating synthetic dataset for testing...")
            self._create_synthetic()
    
    def _create_synthetic(self):
        """Create synthetic MUTAG-like dataset for testing."""
        print(f"Creating synthetic {self.name}-like dataset...")
        
        if self.name == 'MUTAG':
            num_graphs = 188
            num_features = 7
        elif self.name == 'PROTEINS':
            num_graphs = 1113
            num_features = 3
        else:
            num_graphs = 200
            num_features = 7
        
        self.graphs = []
        self.num_classes = 2
        self.num_features = num_features
        
        for i in range(num_graphs):
            num_nodes = np.random.randint(10, 30)
            num_edges = num_nodes * 2
            
            x = torch.zeros(num_nodes, num_features)
            node_types = torch.randint(0, num_features, (num_nodes,))
            x.scatter_(1, node_types.unsqueeze(1), 1)
            
            src = torch.randint(0, num_nodes, (num_edges,))
            dst = torch.randint(0, num_nodes, (num_edges,))
            edge_index = torch.stack([
                torch.cat([src, dst]),
                torch.cat([dst, src])
            ])
            
            y = torch.tensor(np.random.randint(0, 2))
            
            self.graphs.append(GraphData(
                x=x, edge_index=edge_index, y=y, num_nodes=num_nodes
            ))
        
        print(f"Created {num_graphs} synthetic graphs")
    
    def _load(self):
        """Load TU dataset from files."""
        cache_path = os.path.join(self.root, 'processed.pt')
        if os.path.exists(cache_path):
            print(f"Loading cached {self.name} data...")
            data = torch.load(cache_path, weights_only=False)
            self.graphs = data['graphs']
            self.num_classes = data['num_classes']
            self.num_features = data['num_features']
            return
        
        prefix = os.path.join(self.root, self.name)
        
        if not os.path.exists(f'{prefix}_A.txt'):
            self._create_synthetic()
            return
        
        print(f"Processing {self.name} dataset...")
        
        edges = np.loadtxt(f'{prefix}_A.txt', delimiter=',', dtype=np.int64)
        edges -= 1
        
        graph_indicator = np.loadtxt(f'{prefix}_graph_indicator.txt', dtype=np.int64)
        graph_indicator -= 1
        
        graph_labels = np.loadtxt(f'{prefix}_graph_labels.txt', dtype=np.int64)
        
        node_labels_path = f'{prefix}_node_labels.txt'
        node_attrs_path = f'{prefix}_node_attributes.txt'
        
        if os.path.exists(node_attrs_path):
            node_features = np.loadtxt(node_attrs_path, delimiter=',')
            if node_features.ndim == 1:
                node_features = node_features.reshape(-1, 1)
        elif os.path.exists(node_labels_path):
            node_labels = np.loadtxt(node_labels_path, dtype=np.int64)
            num_labels = node_labels.max() + 1
            node_features = np.eye(num_labels)[node_labels]
        else:
            num_nodes = len(graph_indicator)
            node_features = np.ones((num_nodes, 1))
        
        num_graphs = graph_labels.shape[0]
        self.graphs = []
        
        unique_labels = np.unique(graph_labels)
        label_map = {l: i for i, l in enumerate(unique_labels)}
        
        for g_idx in range(num_graphs):
            node_mask = graph_indicator == g_idx
            node_indices = np.where(node_mask)[0]
            
            if len(node_indices) == 0:
                continue
            
            x = torch.tensor(node_features[node_mask], dtype=torch.float32)
            
            node_offset = node_indices.min()
            edge_mask = (edges[:, 0] >= node_indices.min()) & \
                       (edges[:, 0] <= node_indices.max()) & \
                       (edges[:, 1] >= node_indices.min()) & \
                       (edges[:, 1] <= node_indices.max())
            
            graph_edges = edges[edge_mask] - node_offset
            edge_index = torch.tensor(graph_edges.T, dtype=torch.long)
            
            y = torch.tensor(label_map[graph_labels[g_idx]], dtype=torch.long)
            
            self.graphs.append(GraphData(
                x=x, edge_index=edge_index, y=y, num_nodes=len(node_indices)
            ))
        
        self.num_classes = len(unique_labels)
        self.num_features = node_features.shape[1]
        
        torch.save({
            'graphs': self.graphs,
            'num_classes': self.num_classes,
            'num_features': self.num_features
        }, cache_path)
        
        print(f"Loaded {len(self.graphs)} graphs")
    
    def to(self, device: torch.device):
        """Move all data to device."""
        self.device = device
        for g in self.graphs:
            g.x = g.x.to(device)
            g.edge_index = g.edge_index.to(device)
            g.y = g.y.to(device)
        return self
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        return self.graphs[idx]
    
    def __repr__(self):
        return (
            f"TUDataset({self.name}, "
            f"num_graphs={len(self.graphs)}, "
            f"num_features={self.num_features}, "
            f"num_classes={self.num_classes})"
        )


class TUDataLoader:
    """
    Mini-batch data loader for TU datasets.
    
    Batches multiple graphs together for efficient training.
    """
    
    def __init__(
        self,
        dataset: TUDataset,
        batch_size: int = 32,
        shuffle: bool = True,
        drop_last: bool = False
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        self.num_graphs = len(dataset)
        self.indices = list(range(self.num_graphs))
    
    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        for start_idx in range(0, self.num_graphs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.num_graphs)
            
            if self.drop_last and (end_idx - start_idx) < self.batch_size:
                continue
            
            batch_indices = self.indices[start_idx:end_idx]
            yield self._collate(batch_indices)
    
    def _collate(self, indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Collate multiple graphs into a single batched graph.
        
        Returns:
            x: Batched node features (total_nodes, num_features)
            edge_index: Batched edge indices (2, total_edges)
            batch: Graph assignment for each node (total_nodes,)
            y: Graph labels (num_graphs,)
        """
        x_list = []
        edge_list = []
        batch_list = []
        y_list = []
        
        node_offset = 0
        
        for i, idx in enumerate(indices):
            g = self.dataset[idx]
            
            x_list.append(g.x)
            edge_list.append(g.edge_index + node_offset)
            batch_list.append(torch.full((g.num_nodes,), i, dtype=torch.long, device=g.x.device))
            y_list.append(g.y)
            
            node_offset += g.num_nodes
        
        x = torch.cat(x_list, dim=0)
        edge_index = torch.cat(edge_list, dim=1)
        batch = torch.cat(batch_list, dim=0)
        y = torch.stack(y_list)
        
        return x, edge_index, batch, y
    
    def __len__(self):
        if self.drop_last:
            return self.num_graphs // self.batch_size
        return (self.num_graphs + self.batch_size - 1) // self.batch_size


def get_train_val_test_split(
    dataset: TUDataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[List[int], List[int], List[int]]:
    """
    Get train/val/test split indices.
    
    Default: 80% train, 10% val, 10% test
    """
    np.random.seed(seed)
    
    num_graphs = len(dataset)
    indices = np.random.permutation(num_graphs)
    
    train_end = int(train_ratio * num_graphs)
    val_end = int((train_ratio + val_ratio) * num_graphs)
    
    train_idx = indices[:train_end].tolist()
    val_idx = indices[train_end:val_end].tolist()
    test_idx = indices[val_end:].tolist()
    
    return train_idx, val_idx, test_idx


class TUDatasetCache:
    """Global cache for TU datasets."""
    _cache: Dict[str, TUDataset] = {}
    
    @classmethod
    def get(cls, name: str, device: Optional[torch.device] = None, **kwargs) -> TUDataset:
        if name not in cls._cache:
            cls._cache[name] = TUDataset(name=name, device=device, **kwargs)
        elif device is not None and cls._cache[name].device != device:
            cls._cache[name].to(device)
        return cls._cache[name]
    
    @classmethod
    def clear(cls):
        cls._cache = {}


def load_tu_dataset(
    name: str = 'MUTAG',
    device: Optional[torch.device] = None,
    use_cache: bool = True
) -> TUDataset:
    """
    Load TU dataset.
    
    Args:
        name: Dataset name ('MUTAG', 'PROTEINS', 'PTC_MR', 'NCI1')
        device: Device to load data to
        use_cache: Whether to use cached dataset
    
    Returns:
        TUDataset object
    """
    if use_cache:
        return TUDatasetCache.get(name, device=device)
    return TUDataset(name=name, device=device)


if __name__ == "__main__":
    print("Testing TU dataset loader...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("\n" + "="*60)
    print("Loading MUTAG dataset...")
    dataset = load_tu_dataset('MUTAG', device=device)
    print(dataset)
    
    train_idx, val_idx, test_idx = get_train_val_test_split(dataset)
    print(f"Split: {len(train_idx)} train, {len(val_idx)} val, {len(test_idx)} test")
    
    class SubsetDataset:
        def __init__(self, dataset, indices):
            self.graphs = [dataset.graphs[i] for i in indices]
            self.num_features = dataset.num_features
            self.num_classes = dataset.num_classes
        def __len__(self):
            return len(self.graphs)
        def __getitem__(self, idx):
            return self.graphs[idx]
    
    train_dataset = SubsetDataset(dataset, train_idx)
    loader = TUDataLoader(train_dataset, batch_size=32, shuffle=True)
    
    print(f"\nTesting data loader...")
    for batch_idx, (x, edge_index, batch, y) in enumerate(loader):
        print(f"Batch {batch_idx}:")
        print(f"  x shape: {x.shape}")
        print(f"  edge_index shape: {edge_index.shape}")
        print(f"  batch shape: {batch.shape}")
        print(f"  y shape: {y.shape}")
        if batch_idx >= 2:
            break
    
    print("TU dataset loader test passed!")