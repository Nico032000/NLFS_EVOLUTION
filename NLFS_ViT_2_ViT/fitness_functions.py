import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import numpy as np
import time
from typing import Tuple, Optional, Dict, Any
from data_augmentation import get_cifar10_dataloaders
from vit_model import create_vit_nano, create_vit_tiny, create_vit_small


def get_warmup_cosine_scheduler(
    optimizer: optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    target_lr: float = 1e-3,
    min_lr: float = 1e-7
) -> LambdaLR:
    """
    Create a learning rate scheduler with warmup and cosine decay.

    Args:
        optimizer: PyTorch optimizer
        total_steps: Total number of training steps
        warmup_steps: Number of warmup steps
        target_lr: Target learning rate after warmup
        min_lr: Minimum learning rate

    Returns:
        LambdaLR scheduler
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        else:
            # Cosine decay
            progress = float(current_step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return max(min_lr / target_lr, 0.5 * (1.0 + np.cos(np.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    loss_fn,
    optimizer: optim.Optimizer,
    scheduler: LambdaLR,
    device: torch.device,
    num_epochs: int,
    steps_per_epoch: int,
    early_stop_threshold: Optional[float] = None,
    early_stop_epoch: int = 6
) -> Tuple[float, float, Dict[str, float]]:
    """
    Train a model with the given loss function.

    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        loss_fn: Loss function
        optimizer: PyTorch optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        num_epochs: Number of epochs
        steps_per_epoch: Steps per epoch
        early_stop_threshold: Accuracy threshold for early stopping
        early_stop_epoch: Epoch to start checking early stopping

    Returns:
        Tuple of (best_val_accuracy, best_val_loss, summary)

    Note: Returns summary statistics instead of full history to prevent memory leaks.
    Uses mixed precision training for 2x speedup.
    """
    model.to(device)

    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    best_val_acc = 0.0
    best_val_loss = float('inf')
    best_train_acc = 0.0
    final_train_acc = 0.0
    final_val_acc = 0.0

    train_iter = iter(train_loader)

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for step in range(steps_per_epoch):
            try:
                images, labels = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                images, labels = next(train_iter)

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    labels_one_hot = torch.nn.functional.one_hot(labels, num_classes=10).float()
                    outputs_probs = torch.nn.functional.softmax(outputs, dim=-1)
                    loss = loss_fn(labels_one_hot, outputs_probs)
            else:
                outputs = model(images)
                labels_one_hot = torch.nn.functional.one_hot(labels, num_classes=10).float()
                outputs_probs = torch.nn.functional.softmax(outputs, dim=-1)
                loss = loss_fn(labels_one_hot, outputs_probs)

            try:
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"NaN/Inf loss detected at epoch {epoch}, step {step}: loss={loss.item()}")
                    return None

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

            except Exception as e:
                print(f"Loss computation failed at epoch {epoch}, step {step}: {e}")
                import traceback
                traceback.print_exc()
                return None

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_loss /= steps_per_epoch
        train_acc = train_correct / train_total

        if train_loss < 0:
            print(f"Early stopping: negative train loss {train_loss:.4f} (broken loss function)")
            return None

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                labels_one_hot = torch.nn.functional.one_hot(labels, num_classes=10).float()

                outputs_probs = torch.nn.functional.softmax(outputs, dim=-1)

                try:
                    loss = loss_fn(labels_one_hot, outputs_probs)
                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        val_loss += loss.item()
                except (RuntimeError, ValueError) as e:
                    pass

                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        if train_acc > best_train_acc:
            best_train_acc = train_acc

        final_train_acc = train_acc
        final_val_acc = val_acc

        if early_stop_threshold is not None and epoch >= early_stop_epoch:
            if train_acc < early_stop_threshold:
                print(f"Early stopping at epoch {epoch}: train_acc={train_acc:.4f} < threshold={early_stop_threshold}")
                return None

    summary = {
        'best_train_acc': best_train_acc,
        'best_val_acc': best_val_acc,
        'final_train_acc': final_train_acc,
        'final_val_acc': final_val_acc,
        'best_val_loss': best_val_loss
    }

    print(f"Training completed: best_val_acc={best_val_acc:.4f}, best_val_loss={best_val_loss:.4f}")
    return best_val_acc, best_val_loss, summary


def fitness_function_vit_nano_ultrafast(loss_fn, device: Optional[torch.device] = None):
    """
    Ultra-fast fitness function using ViT-Nano for rapid screening.

    This function trains a very small ViT-Nano model on 64x64 images for just 5 epochs
    to quickly filter out poor loss functions with maximum speed on H100.

    Args:
        loss_fn: Loss function to evaluate
        device: Device to train on (defaults to CUDA if available)

    Returns:
        Tuple of (best_val_accuracy, best_val_loss, total_time, history) or None if training fails
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    start = time.time()
    threshold = 0.20

    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=256,
        img_size=64,
        augmentation_magnitude=-1,
        num_workers=4
    )

    model = create_vit_nano(img_size=64, num_classes=10, dropout=0.1)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    total_steps = 5 * 50
    scheduler = get_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps=50)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=5,
        steps_per_epoch=50,
        early_stop_threshold=threshold,
        early_stop_epoch=2
    )

    if result is None:
        return None

    best_val_acc, best_val_loss, history = result

    max_train_acc = history.get('best_train_acc', history.get('final_train_acc', 0.0))
    if max_train_acc < threshold:
        print(f"Training accuracy threshold not met: max_train_acc={max_train_acc:.4f} < threshold={threshold}")
        return None

    finish = time.time()
    total_time = finish - start

    return best_val_acc, best_val_loss, total_time, history


def fitness_function_vit_standard(loss_fn, device: Optional[torch.device] = None):
    """
    Fitness function using a tiny ViT model on standard-sized images.

    This function trains a ViT-Tiny model on CIFAR-10 with 64x64 images
    for faster training (optimized for H100).

    Args:
        loss_fn: Loss function to evaluate
        device: Device to train on (defaults to CUDA if available)

    Returns:
        Tuple of (best_val_accuracy, best_val_loss, total_time, history) or None if training fails
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    start = time.time()
    threshold = 0.20

    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=256,
        img_size=64,
        augmentation_magnitude=-1,
        num_workers=4
    )

    model = create_vit_tiny(img_size=64, num_classes=10, dropout=0.1)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    total_steps = 10 * 100
    scheduler = get_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps=300)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=10,
        steps_per_epoch=75,
        early_stop_threshold=threshold,
        early_stop_epoch=5
    )

    if result is None:
        return None

    best_val_acc, best_val_loss, history = result


    max_train_acc = history.get('best_train_acc', history.get('final_train_acc', 0.0))
    if max_train_acc < threshold:
        print(f"Training accuracy threshold not met: max_train_acc={max_train_acc:.4f} < threshold={threshold}")
        return None



    finish = time.time()
    total_time = finish - start

    return best_val_acc, best_val_loss, total_time, history


def fitness_function_vit_rand_aug(loss_fn, device: Optional[torch.device] = None):
    """
    Fitness function using ViT model with RandAugment (optimized for H100).

    This is the primary fitness function that:
    1. First screens with ViT-Nano on 64x64 images for 5 epochs (ultra-fast)
    2. Then trains a tiny ViT with RandAugment on 96x96 images for 40 epochs

    Args:
        loss_fn: Loss function to evaluate
        device: Device to train on (defaults to CUDA if available)

    Returns:
        Tuple of (best_val_accuracy, best_val_loss, total_time, history) or None if training fails
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    threshold = 0.20
    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=256,
        img_size=64,
        augmentation_magnitude=-1,
        num_workers=4
    )

    model = create_vit_nano(img_size=64, num_classes=10, dropout=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = get_warmup_cosine_scheduler(optimizer, 5 * 50, warmup_steps=50)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=5,
        steps_per_epoch=50
    )

    if result is None:
        return None

    _, _, screening_history = result

    max_screening_acc = screening_history.get('best_train_acc', screening_history.get('final_train_acc', 0.0))
    if max_screening_acc < threshold:
        print(f"Screening failed: max_screening_acc={max_screening_acc:.4f} < threshold={threshold}")
        return None
    print(f"Screening passed: max_screening_acc={max_screening_acc:.4f}")

    start = time.time()
    threshold = 0.15

    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=128,
        img_size=96,
        augmentation_magnitude=5,
        num_workers=4
    )

    model = create_vit_tiny(img_size=96, num_classes=10, dropout=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    total_steps = 40 * 75
    scheduler = get_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps=300)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=40,
        steps_per_epoch=75,
        early_stop_threshold=threshold,
        early_stop_epoch=15
    )

    if result is None:
        return None

    best_val_acc, best_val_loss, history = result

    finish = time.time()
    total_time = finish - start

    return best_val_acc, best_val_loss, total_time, history


def fitness_function_vit_progressive(loss_fn, device: Optional[torch.device] = None):
    """
    Progressive fitness function that trains with increasing image sizes.

    Similar to the progressive training in the original framework, this function:
    1. Trains on 64x64 images
    2. Continues training on 96x96 images
    3. Finally trains on 128x128 images

    Args:
        loss_fn: Loss function to evaluate
        device: Device to train on (defaults to CUDA if available)

    Returns:
        Tuple of (best_val_accuracy, best_val_loss, total_time, history) or None if training fails
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    start = time.time()

    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=128,
        img_size=64,
        augmentation_magnitude=3,
        num_workers=2
    )

    model = create_vit_tiny(img_size=64, num_classes=10, dropout=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = get_warmup_cosine_scheduler(optimizer, 30 * 100, warmup_steps=300)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=30,
        steps_per_epoch=100,
        early_stop_threshold=0.30,
        early_stop_epoch=10
    )

    if result is None:
        return None

    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=64,
        img_size=96,
        augmentation_magnitude=5,
        num_workers=2
    )

    model = create_vit_small(img_size=96, num_classes=10, dropout=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = get_warmup_cosine_scheduler(optimizer, 40 * 100, warmup_steps=400)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=40,
        steps_per_epoch=100,
        early_stop_threshold=0.25,
        early_stop_epoch=15
    )

    if result is None:
        return None

    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=48,
        img_size=128,
        augmentation_magnitude=8,
        num_workers=2
    )

    model = create_vit_small(img_size=128, num_classes=10, dropout=0.2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = get_warmup_cosine_scheduler(optimizer, 50 * 100, warmup_steps=500)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=50,
        steps_per_epoch=100
    )

    if result is None:
        return None

    best_val_acc, best_val_loss, history = result

    finish = time.time()
    total_time = finish - start

    return best_val_acc, best_val_loss, total_time, history


if __name__ == "__main__":
    print("Testing fitness functions with cross-entropy loss...")

    def ce_loss(y_true, y_pred):
        """Cross-entropy loss for testing."""
        return nn.functional.cross_entropy(y_pred, y_true)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\nTesting fitness_function_vit_standard...")
    result = fitness_function_vit_standard(ce_loss, device)
    if result is not None:
        val_acc, val_loss, time_taken, history = result
        print(f"Best val accuracy: {val_acc:.4f}")
        print(f"Best val loss: {val_loss:.4f}")
        print(f"Time taken: {time_taken:.2f}s")
    else:
        print("Training failed")
