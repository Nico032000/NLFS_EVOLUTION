import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
from typing import Tuple, Optional, Dict, Any, Callable, List

from gin_model import create_gin_tiny, create_gin_small, create_gin_medium, GIN
from tu_data_loader import (
    load_tu_dataset, TUDataset, TUDataLoader, 
    get_train_val_test_split, TUDatasetCache
)


FITNESS_MODE = 'robust'  

OVERFIT_PENALTY = 0.5      
MIN_VAL_ACC_WEIGHT = 0.75  


class TUDataCache:
    """Global cache for TU dataset splits."""
    _cache: Dict[str, Dict] = {}
    
    @classmethod
    def get(cls, name: str, device: torch.device) -> Dict:
        if name not in cls._cache:
            dataset = load_tu_dataset(name, device=device, use_cache=True)
            train_idx, val_idx, test_idx = get_train_val_test_split(dataset)
            
            cls._cache[name] = {
                'dataset': dataset,
                'train_idx': train_idx,
                'val_idx': val_idx,
                'test_idx': test_idx,
            }
        return cls._cache[name]


def compute_robust_fitness(
    val_acc: float,
    train_acc: float,
    mode: str = 'robust'
) -> float:
    """
    Compute fitness that penalizes overfitting.
    
    Args:
        val_acc: Validation accuracy
        train_acc: Training accuracy
        mode: Fitness calculation mode
            - 'val_acc': Pure validation accuracy
            - 'robust': Penalizes train-val gap
            - 'generalization': Strongly penalizes overfitting
    
    Returns:
        Robust fitness score (higher is better)
    """
    if mode == 'val_acc':
        return val_acc
    
    elif mode == 'robust':
        overfit_gap = abs(train_acc - val_acc)
        fitness = val_acc - OVERFIT_PENALTY * overfit_gap
        return max(fitness, 0.0)
    
    elif mode == 'generalization':
        overfit_gap = train_acc - val_acc  
        
        if overfit_gap > 0:
            fitness = val_acc - 0.8 * overfit_gap
        else:
            fitness = val_acc + 0.1 * abs(overfit_gap)
        
        return max(fitness, 0.0)
    
    else:
        return val_acc


def train_gin(
    model: GIN,
    dataset: TUDataset,
    train_idx: List[int],
    val_idx: List[int],
    loss_fn: Callable,
    optimizer: optim.Optimizer,
    num_epochs: int,
    batch_size: int = 32,
    early_stop_patience: int = 20,
    min_epochs: int = 20,
    fitness_mode: str = 'robust'
) -> Optional[Tuple[float, float, float, float, Dict[str, float]]]:
    """
    Train GIN with evolved loss function.
    
    Args:
        model: GIN model
        dataset: TU dataset
        train_idx: Training graph indices
        val_idx: Validation graph indices
        loss_fn: Evolved loss function (or None for CE)
        optimizer: Optimizer
        num_epochs: Maximum number of epochs
        batch_size: Batch size for training
        early_stop_patience: Patience for early stopping
        min_epochs: Minimum epochs before early stopping
        fitness_mode: How to compute fitness ('val_acc', 'robust', 'generalization')
    
    Returns:
        (robust_fitness, val_loss, train_acc, train_loss, summary) or None if training fails
    """
    best_val_acc = 0.0
    best_val_loss = float('inf')
    best_train_acc = 0.0
    best_robust_fitness = 0.0
    patience_counter = 0
    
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
    val_dataset = SubsetDataset(dataset, val_idx)
    
    train_loader = TUDataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = TUDataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        
        for x, edge_index, batch, y in train_loader:
            optimizer.zero_grad()
            
            logits = model(x, edge_index, batch)
            
            try:
                if loss_fn is not None:
                    loss = loss_fn(None, logits, y_indices=y)
                else:
                    loss = F.cross_entropy(logits, y)
                
                if epoch < 5 and loss.item() < 0.01:
                    return None
                
                if torch.isnan(loss) or torch.isinf(loss):
                    return None
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                train_loss_sum += loss.item() * y.size(0)
                train_correct += (logits.argmax(dim=1) == y).sum().item()
                train_total += y.size(0)
                
            except Exception as e:
                return None
        
        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total
        
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for x, edge_index, batch, y in val_loader:
                logits = model(x, edge_index, batch)
                
                try:
                    if loss_fn is not None:
                        loss = loss_fn(None, logits, y_indices=y)
                    else:
                        loss = F.cross_entropy(logits, y)
                    
                    if torch.isnan(loss) or torch.isinf(loss):
                        return None
                    
                    val_loss_sum += loss.item() * y.size(0)
                    val_correct += (logits.argmax(dim=1) == y).sum().item()
                    val_total += y.size(0)
                    
                except:
                    return None
        
        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total
        
        robust_fitness = compute_robust_fitness(val_acc, train_acc, fitness_mode)
        
        if robust_fitness > best_robust_fitness:
            best_robust_fitness = robust_fitness
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_train_acc = train_acc
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch >= min_epochs and patience_counter >= early_stop_patience:
            break
    
    if best_val_acc < 0.55:
        return None
    
    summary = {
        'best_val_acc': best_val_acc,
        'best_val_loss': best_val_loss,
        'best_train_acc': best_train_acc,
        'best_robust_fitness': best_robust_fitness,
        'overfit_gap': best_train_acc - best_val_acc,
        'fitness_mode': fitness_mode,
        'final_epoch': epoch + 1
    }
    
    return best_robust_fitness, best_val_loss, best_train_acc, train_loss, summary


def fitness_function_gin_tiny(
    loss_fn: Callable,
    device: Optional[torch.device] = None,
    dataset_name: str = 'MUTAG',
    fitness_mode: str = None,
    **kwargs
) -> Optional[Tuple[float, float, float, float, float, Dict]]:
    """
    Ultra-fast fitness using GIN Tiny (32 hidden, ~10-15K params).
    
    Training: 50 epochs, ~10-15 seconds on H100.
    Target: 200+ evaluations/hour.
    
    Returns:
        (robust_fitness, val_loss, train_acc, train_loss, time, summary) or None
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if fitness_mode is None:
        fitness_mode = FITNESS_MODE
    
    start = time.time()
    
    data = TUDataCache.get(dataset_name, device)
    dataset = data['dataset']
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    
    model = create_gin_tiny(
        in_features=dataset.num_features,
        num_classes=dataset.num_classes,
        dropout=0.5
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    result = train_gin(
        model=model,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        loss_fn=loss_fn,
        optimizer=optimizer,
        num_epochs=50,
        batch_size=32,
        early_stop_patience=15,
        min_epochs=15,
        fitness_mode=fitness_mode
    )
    
    if result is None:
        return None
    
    robust_fitness, val_loss, train_acc, train_loss, summary = result
    
    elapsed = time.time() - start
    
    return robust_fitness, val_loss, train_acc, train_loss, elapsed, summary


def fitness_function_gin_small(
    loss_fn: Callable,
    device: Optional[torch.device] = None,
    dataset_name: str = 'MUTAG',
    fitness_mode: str = None,
    **kwargs
) -> Optional[Tuple[float, float, float, float, float, Dict]]:
    """
    Standard fitness using GIN Small (64 hidden, ~20-30K params).
    
    This is the README-specified configuration:
    - 2-layer GIN with 64 hidden units
    - Training: 100 epochs, ~15-30 seconds on H100
    - Target: 120-200 evaluations/hour
    
    Returns:
        (robust_fitness, val_loss, train_acc, train_loss, time, summary) or None
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if fitness_mode is None:
        fitness_mode = FITNESS_MODE
    
    start = time.time()
    
    data = TUDataCache.get(dataset_name, device)
    dataset = data['dataset']
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    
    model = create_gin_small(
        in_features=dataset.num_features,
        num_classes=dataset.num_classes,
        dropout=0.5
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    result = train_gin(
        model=model,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        loss_fn=loss_fn,
        optimizer=optimizer,
        num_epochs=100,
        batch_size=32,
        early_stop_patience=20,
        min_epochs=30,
        fitness_mode=fitness_mode
    )
    
    if result is None:
        return None
    
    robust_fitness, val_loss, train_acc, train_loss, summary = result
    
    elapsed = time.time() - start
    
    return robust_fitness, val_loss, train_acc, train_loss, elapsed, summary


def fitness_function_gin_medium(
    loss_fn: Callable,
    device: Optional[torch.device] = None,
    dataset_name: str = 'PROTEINS',
    fitness_mode: str = None,
    **kwargs
) -> Optional[Tuple[float, float, float, float, float, Dict]]:
    """
    Full fitness using GIN Medium (128 hidden, 3 layers, ~50-100K params).
    
    Training: 150 epochs, ~1-2 minutes on H100.
    Target: 30-60 evaluations/hour.
    
    Returns:
        (robust_fitness, val_loss, train_acc, train_loss, time, summary) or None
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if fitness_mode is None:
        fitness_mode = FITNESS_MODE
    
    start = time.time()
    
    data = TUDataCache.get(dataset_name, device)
    dataset = data['dataset']
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    
    model = create_gin_medium(
        in_features=dataset.num_features,
        num_classes=dataset.num_classes,
        dropout=0.5
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    result = train_gin(
        model=model,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        loss_fn=loss_fn,
        optimizer=optimizer,
        num_epochs=150,
        batch_size=32,
        early_stop_patience=30,
        min_epochs=50,
        fitness_mode=fitness_mode
    )
    
    if result is None:
        return None
    
    robust_fitness, val_loss, train_acc, train_loss, summary = result
    
    elapsed = time.time() - start
    
    return robust_fitness, val_loss, train_acc, train_loss, elapsed, summary


def fitness_function_gin_two_stage(
    loss_fn: Callable,
    device: Optional[torch.device] = None,
    dataset_name: str = 'MUTAG',
    fitness_mode: str = None,
    **kwargs
) -> Optional[Tuple[float, float, float, float, float, Dict]]:
    """
    Two-stage fitness: Tiny screening -> Small evaluation.

    
    Stage 1: GIN Tiny (50 epochs). Fast screening.
    Stage 2: GIN Small (100 epochs). Thorough evaluation.
    
    Returns:
        (robust_fitness, val_loss, train_acc, train_loss, time, summary) or None
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if fitness_mode is None:
        fitness_mode = FITNESS_MODE
    
    result_tiny = fitness_function_gin_tiny(loss_fn, device, dataset_name, fitness_mode)
    
    if result_tiny is None:
        return None
    
    robust_fitness_tiny, _, _, _, _, summary_tiny = result_tiny
    
    if robust_fitness_tiny < 0.55:
        return None
    
    result_small = fitness_function_gin_small(loss_fn, device, dataset_name, fitness_mode)
    
    return result_small


def final_test_evaluation(
    loss_fn: Callable,
    device: Optional[torch.device] = None,
    dataset_name: str = 'MUTAG'
) -> Dict[str, float]:
    """
    Final evaluation on test set for reporting.
    
    Use this only for the best discovered loss functions.
    NOTE: This always uses pure accuracy, not robust fitness.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data = TUDataCache.get(dataset_name, device)
    dataset = data['dataset']
    train_idx = data['train_idx']
    test_idx = data['test_idx']
    
    model = create_gin_small(
        in_features=dataset.num_features,
        num_classes=dataset.num_classes,
        dropout=0.5
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    result = train_gin(
        model=model,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=data['val_idx'],
        loss_fn=loss_fn,
        optimizer=optimizer,
        num_epochs=200,
        batch_size=32,
        early_stop_patience=30,
        min_epochs=50,
        fitness_mode='val_acc' 
    )
    
    if result is None:
        return {'test_acc': 0.0, 'status': 'failed'}
    
    model.eval()
    
    class SubsetDataset:
        def __init__(self, dataset, indices):
            self.graphs = [dataset.graphs[i] for i in indices]
            self.num_features = dataset.num_features
            self.num_classes = dataset.num_classes
        def __len__(self):
            return len(self.graphs)
        def __getitem__(self, idx):
            return self.graphs[idx]
    
    test_dataset = SubsetDataset(dataset, test_idx)
    test_loader = TUDataLoader(test_dataset, batch_size=32, shuffle=False)
    
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for x, edge_index, batch, y in test_loader:
            logits = model(x, edge_index, batch)
            test_correct += (logits.argmax(dim=1) == y).sum().item()
            test_total += y.size(0)
    
    test_acc = test_correct / test_total
    
    return {
        'test_acc': test_acc,
        'val_acc': result[0],  
        'train_acc': result[2],
        'status': 'success'
    }


if __name__ == "__main__":
    print("Testing GIN fitness functions with ROBUST FITNESS...")
    print(f"Fitness mode: {FITNESS_MODE}")
    print(f"Overfit penalty: {OVERFIT_PENALTY}")
    print("This helps find loss functions that generalize better!")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("\n" + "="*60)
    print("Testing with Cross-Entropy loss on MUTAG")
    print("="*60)
    
    print("\nTesting fitness_function_gin_tiny...")
    result = fitness_function_gin_tiny(None, device, 'MUTAG')
    if result:
        robust_fitness, val_loss, train_acc, train_loss, elapsed, summary = result
        print(f"  Robust Fitness: {robust_fitness:.4f}")
        print(f"  Val Acc: {summary['best_val_acc']:.4f}")
        print(f"  Train Acc: {train_acc:.4f}")
        print(f"  Overfit Gap: {summary['overfit_gap']:.4f}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Estimated eval/hour: {3600/elapsed:.0f}")
    else:
        print("  Training failed")
    
    print("\nTesting fitness_function_gin_small (README SPEC)...")
    result = fitness_function_gin_small(None, device, 'MUTAG')
    if result:
        robust_fitness, val_loss, train_acc, train_loss, elapsed, summary = result
        print(f"  Robust Fitness: {robust_fitness:.4f}")
        print(f"  Val Acc: {summary['best_val_acc']:.4f}")
        print(f"  Train Acc: {train_acc:.4f}")
        print(f"  Overfit Gap: {summary['overfit_gap']:.4f}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Estimated eval/hour: {3600/elapsed:.0f}")
    else:
        print("  Training failed")
        
    print("\n" + "="*60)
    print("Comparing fitness modes...")
    print("="*60)
    
    for mode in ['val_acc', 'robust', 'generalization']:
        result = fitness_function_gin_small(None, device, 'MUTAG', fitness_mode=mode)
        if result:
            fitness, _, train_acc, _, _, summary = result
            print(f"\n  Mode '{mode}':")
            print(f"    Fitness: {fitness:.4f}")
            print(f"    Val Acc: {summary['best_val_acc']:.4f}")
            print(f"    Overfit Gap: {summary['overfit_gap']:.4f}")
    
    print("\n" + "="*60)
    print("All GIN fitness function tests complete!")
    print("="*60)