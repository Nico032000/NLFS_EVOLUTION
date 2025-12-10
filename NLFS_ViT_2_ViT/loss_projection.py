import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import logging
import pickle
import argparse
from typing import Tuple, Optional, List, Dict
from data_augmentation import get_cifar10_dataloaders, get_cifar100_dataloaders
from vit_model import create_vit_small
from fitness_functions import get_warmup_cosine_scheduler


def progressive_test(
    loss_fn,
    target_shapes: Tuple[int] = (96, 128, 160, 192),
    dropouts: Tuple[float] = (0.1, 0.2, 0.3, 0.4),
    magnitudes: Tuple[int] = (5, 8, 12, 15),
    use_pretrained: bool = False,
    use_test_set: bool = False,
    dataset: int = 0,
    device: Optional[torch.device] = None
) -> Dict[str, List[float]]:
    """
    Progressive testing with increasing image sizes and augmentation.

    Args:
        loss_fn: Loss function to test
        target_shapes: Target image sizes for each stage
        dropouts: Dropout rates for each stage
        magnitudes: RandAugment magnitudes for each stage
        use_pretrained: Whether to use pretrained weights (not implemented)
        use_test_set: Whether to use test set instead of validation set
        dataset: 0 for CIFAR-10, 1 for CIFAR-100
        device: Device to use for training

    Returns:
        Dictionary containing training history
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if use_pretrained:
        print("Using pretrained weights (not implemented yet)")
    else:
        print("Random initialization")

    num_classes = 10 if dataset == 0 else 100
    stages = min([len(target_shapes), len(dropouts), len(magnitudes)])

    model = None

    combined_history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    for stage, target_shape, dropout, magnitude in zip(
        range(stages), target_shapes, dropouts, magnitudes
    ):
        print(f">>>> stage: {stage + 1}/{stages}, target_shape: {target_shape}, "
              f"dropout: {dropout}, magnitude: {magnitude}")

        if dataset == 0:
            if use_test_set:
                train_loader, _, test_loader = get_cifar10_dataloaders(
                    batch_size=64,
                    img_size=target_shape,
                    augmentation_magnitude=magnitude,
                    validation_split=0.0,
                    num_workers=2
                )
                val_loader = test_loader
            else:
                train_loader, val_loader, _ = get_cifar10_dataloaders(
                    batch_size=64,
                    img_size=target_shape,
                    augmentation_magnitude=magnitude,
                    validation_split=0.1,
                    num_workers=2
                )
        else:
            if use_test_set:
                train_loader, _, test_loader = get_cifar100_dataloaders(
                    batch_size=64,
                    img_size=target_shape,
                    augmentation_magnitude=magnitude,
                    validation_split=0.0,
                    num_workers=2
                )
                val_loader = test_loader
            else:
                train_loader, val_loader, _ = get_cifar100_dataloaders(
                    batch_size=64,
                    img_size=target_shape,
                    augmentation_magnitude=magnitude,
                    validation_split=0.1,
                    num_workers=2
                )

        if model is None:
            model = create_vit_small(
                img_size=target_shape,
                num_classes=num_classes,
                dropout=dropout,
                use_pretrained=use_pretrained
            )
        else:
            print(f">>>> Changing dropout rate to: {dropout}")
            model = create_vit_small(
                img_size=target_shape,
                num_classes=num_classes,
                dropout=dropout,
                use_pretrained=use_pretrained
            )

        model.to(device)

        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        total_steps = 160 * 100  # 160 epochs * 100 steps
        scheduler = get_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps=1600)

        epochs = 160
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

            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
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

            val_loss /= len(val_loader)
            val_acc = val_correct / val_total

            combined_history['train_loss'].append(train_loss)
            combined_history['train_acc'].append(train_acc)
            combined_history['val_loss'].append(val_loss)
            combined_history['val_acc'].append(val_acc)

            if epoch >= 40 and train_acc < 0.45:
                print(f"Early stopping at epoch {epoch}")
                break

            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Print stage results
        stage_val_accs = combined_history['val_acc'][-epochs:]
        best_val_acc = max(stage_val_accs)
        print(f"Stage {stage + 1} - Best Val Acc: {best_val_acc:.4f}")

    return combined_history


def create_parser():
    """Create command line parser for loss projection."""
    parser = argparse.ArgumentParser(description='Loss Projection for ViT in PyTorch')
    parser.add_argument('--logs_file', type=str, default='vit_loss_projection.log',
                       help='Output File For Logging')
    parser.add_argument('--batch', type=int, default=0,
                       help='Batch index for processing losses')
    parser.add_argument('--losses_file', type=str, default='vit_best_150',
                       help='File containing best losses from evolution')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    return parser


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()

    logging.basicConfig(filename=args.logs_file, level=logging.DEBUG)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    try:
        all_losses = pickle.load(open(args.losses_file, "rb"))
        if args.batch == 0:
            inds = all_losses[0:75]
        elif args.batch == 1:
            inds = all_losses[75:]
        else:
            inds = all_losses
    except FileNotFoundError:
        print(f"Error: Could not find {args.losses_file}")
        print("Please run loss_function_evolution.py first to generate evolved losses.")
        exit(1)

    target_shapes = [
        (96,),
        (96, 128),
        (96, 128, 160),
        (96, 128, 160, 192)
    ]
    dropouts = [
        (0.1,),
        (0.1, 0.2),
        (0.1, 0.2, 0.3),
        (0.1, 0.2, 0.3, 0.4)
    ]
    magnitudes = [
        (5,),
        (5, 8),
        (5, 8, 12),
        (5, 8, 12, 15)
    ]
    sizes = [25, 12, 6, 4]

    for i in range(0, 4):
        start = time.time()
        msg = f"--- Starting Phase {i + 1} ---"
        logging.info(msg)
        print(msg)

        res = []
        for j, ind in enumerate(inds):
            msg = f"{j}, {ind.msg}"
            print(msg)
            logging.info(msg)

            if i == 0:
                hist = progressive_test(
                    ind.call,
                    target_shapes=target_shapes[i],
                    dropouts=dropouts[i],
                    magnitudes=magnitudes[i],
                    device=device
                )
            else:
                hist = progressive_test(
                    ind.call,
                    target_shapes=target_shapes[i],
                    dropouts=dropouts[i],
                    magnitudes=magnitudes[i],
                    device=device
                )

            f = np.max(hist['val_acc'])
            print(f"Best Val Acc: {f}")
            logging.info(f)
            res.append(f)

        res = np.asarray(res)
        pickle.dump([inds, res], open(f"results_batch_{args.batch}_phase_{i + 1}", "wb"))

        bst = np.argsort(-res)[0:sizes[i]]
        inds = [inds[idx] for idx in bst]

        end = time.time()
        msg = f"Ending Phase {i + 1}... Time Taken: {(end - start) / 60.0:.2f} min"
        print(msg)
        logging.info(msg)
