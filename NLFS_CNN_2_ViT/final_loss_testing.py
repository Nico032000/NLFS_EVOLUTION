import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import logging
import pickle
import argparse
from typing import Dict, List, Optional
from data_augmentation import get_cifar10_dataloaders, get_cifar100_dataloaders
from vit_model import create_vit_small, create_vit_base
from fitness_functions import get_warmup_cosine_scheduler
from loss_projection import progressive_test


def basemodel_test(
    loss_fn,
    use_pretrained: bool = False,
    dataset: int = 0,
    device: Optional[torch.device] = None
) -> Dict[str, List[float]]:
    """
    Test loss function with base model training on 32x32 images.

    Args:
        loss_fn: Loss function to test
        use_pretrained: Whether to use pretrained weights (not implemented)
        dataset: 0 for CIFAR-10, 1 for CIFAR-100
        device: Device to use for training

    Returns:
        Dictionary containing training history
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    num_classes = 10 if dataset == 0 else 100

    if dataset == 0:
        train_loader, _, test_loader = get_cifar10_dataloaders(
            batch_size=64,
            img_size=32,  
            augmentation_magnitude=-1,  
            validation_split=0.0,  
            num_workers=2
        )
    else:
        train_loader, _, test_loader = get_cifar100_dataloaders(
            batch_size=64,
            img_size=32,
            augmentation_magnitude=-1,
            validation_split=0.0,
            num_workers=2
        )

    if use_pretrained:
        print("Using pretrained weights (not implemented yet)")
        model = create_vit_small(
            img_size=32,
            num_classes=num_classes,
            dropout=0.1,
            use_pretrained=True
        )
        epochs = 160
        total_steps = epochs * 100
        warmup_steps = 1600
    else:
        print("Random initialization")
        model = create_vit_small(
            img_size=32,
            num_classes=num_classes,
            dropout=0.1,
            use_pretrained=False
        )
        epochs = 4 * 160  
        total_steps = epochs * 100
        warmup_steps = 6400

    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = get_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps)

    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    steps_per_epoch = 100
    train_iter = iter(train_loader)

    for epoch in range(epochs):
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
            outputs = model(images)

            labels_one_hot = torch.nn.functional.one_hot(labels, num_classes=num_classes).float()

            try:
                loss = loss_fn(labels_one_hot, outputs)

                if torch.isnan(loss) or torch.isinf(loss):
                    print("NaN or Inf loss detected!")
                    break

                loss.backward()
                optimizer.step()
                scheduler.step()

            except Exception as e:
                print(f"Loss computation failed: {e}")
                break

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_loss /= steps_per_epoch
        train_acc = train_correct / train_total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                labels_one_hot = torch.nn.functional.one_hot(labels, num_classes=num_classes).float()

                try:
                    loss = loss_fn(labels_one_hot, outputs)
                    val_loss += loss.item()
                except:
                    pass

                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= len(test_loader)
        val_acc = val_correct / val_total

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    return history


def create_parser():
    """Create command line parser for final loss testing."""
    parser = argparse.ArgumentParser(description='Final Loss Testing for ViT in PyTorch')
    parser.add_argument('--logs_file', type=str, default='vit_final_testing.log',
                       help='Output File For Logging')
    parser.add_argument('--batch', type=int, default=-2,
                       help='Loss index (-2 for cross-entropy, -1 for custom, 0+ for evolved)')
    parser.add_argument('--dataset', type=int, default=0,
                       help='Dataset (0 for CIFAR-10, 1 for CIFAR-100)')
    parser.add_argument('--losses_file', type=str, default='final_4_losses',
                       help='File containing final best losses')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    return parser


def custom_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Example custom loss function (similar to Baikal loss from original code).

    Args:
        y_true: True labels (one-hot encoded)
        y_pred: Predicted probabilities

    Returns:
        Loss value
    """
    eps = 1e-7
    return -torch.mean(torch.sum(
        torch.log(y_pred + eps) - y_true / (y_pred + eps),
        dim=-1
    ))


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()

    logging.basicConfig(filename=args.logs_file, level=logging.DEBUG)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if args.batch == -2:
        def loss_fn(y_true, y_pred):
            return nn.functional.cross_entropy(y_pred, y_true)
        base = "categorical_cross"
        print("Using Cross-Entropy Loss")
    elif args.batch == -1:
        loss_fn = custom_loss
        base = "custom_loss"
        print("Using Custom Loss")
    else:
        try:
            losses = pickle.load(open(args.losses_file, "rb"))
            loss_fn = losses[args.batch].call
            base = f"best_loss_{args.batch}"
            print(f"Using Evolved Loss {args.batch}")
        except (FileNotFoundError, IndexError) as e:
            print(f"Error loading loss function: {e}")
            print("Please run loss_projection.py first to generate final losses.")
            exit(1)

    msg = "--- Base Model ---"
    print(msg)
    logging.info(msg)
    histories = []
    for i in range(0, 6):
        print(f"\nRun {i + 1}/6")
        hist = basemodel_test(loss_fn, use_pretrained=False, dataset=args.dataset, device=device)
        msg = f" Iter: {i + 1} - Acc: {np.max(hist['val_acc']):.4f}"
        print(msg)
        logging.info(msg)
        histories.append(hist)
    pickle.dump(histories, open(f"{base}_base_test", "wb"))

    msg = "--- Base Model Pretrained ---"
    print(msg)
    logging.info(msg)
    histories = []
    for i in range(0, 6):
        print(f"\nRun {i + 1}/6")
        hist = basemodel_test(loss_fn, use_pretrained=True, dataset=args.dataset, device=device)
        msg = f" Iter: {i + 1} - Acc: {np.max(hist['val_acc']):.4f}"
        print(msg)
        logging.info(msg)
        histories.append(hist)
    pickle.dump(histories, open(f"{base}_base_test_pretrained", "wb"))

    msg = "--- Progressive Model ---"
    print(msg)
    logging.info(msg)
    histories = []
    for i in range(0, 6):
        print(f"\nRun {i + 1}/6")
        hist = progressive_test(
            loss_fn,
            use_pretrained=False,
            use_test_set=True,
            dataset=args.dataset,
            device=device
        )
        msg = f" Iter: {i + 1} - Acc: {np.max(hist['val_acc']):.4f}"
        print(msg)
        logging.info(msg)
        histories.append(hist)
    pickle.dump(histories, open(f"{base}_progressive_test", "wb"))

    msg = "--- Progressive Model Pretrained ---"
    print(msg)
    logging.info(msg)
    histories = []
    for i in range(0, 6):
        print(f"\nRun {i + 1}/6")
        hist = progressive_test(
            loss_fn,
            use_pretrained=True,
            use_test_set=True,
            dataset=args.dataset,
            device=device
        )
        msg = f" Iter: {i + 1} - Acc: {np.max(hist['val_acc']):.4f}"
        print(msg)
        logging.info(msg)
        histories.append(hist)
    pickle.dump(histories, open(f"{base}_progressive_test_pretrained", "wb"))

    print("\n=== Testing Complete ===")
