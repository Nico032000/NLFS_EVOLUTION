import time
import pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

from data_augmentation import get_cifar10_dataloaders
from vit_model import create_vit_tiny
from fitness_functions import get_warmup_cosine_scheduler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class EnhancedGeneticAlgorithm:
    pass


def ce_loss_prob(y_true: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Cross-entropy assuming probs are softmax outputs and y_true is one-hot."""
    eps = 1e-8
    probs_clamped = torch.clamp(probs, eps, 1.0 - eps)
    logp = torch.log(probs_clamped)
    loss = -(y_true * logp).sum(dim=1).mean()
    return loss


def make_evolved_loss(loss_obj):
    """Wrap GA loss object into a (y_true_one_hot, probs) -> scalar loss function."""
    def loss_fn(y_true: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        return loss_obj.call(
            y_true,
            probs,
            cross_entropy=False,
            pred=True,
        )
    return loss_fn


def load_best_loss(ckpt_path: str):
    """Load best loss object (max fitness) from GA checkpoint."""
    print(f"Loading GA checkpoint: {ckpt_path}")
    with open(ckpt_path, "rb") as f:
        ga = pickle.load(f)

    fitness = np.asarray(ga.fitness, dtype=float)
    best_idx = int(fitness.argmax())
    best_obj = ga.gen[best_idx]
    msg = getattr(best_obj, "msg", "")
    best_fit = float(fitness[best_idx])

    print("=" * 80)
    print("Best evolved loss from GA:")
    print(f"Index: {best_idx}, GA fitness (short-run val acc): {best_fit:.4f}")
    print("Equation:")
    print(msg)
    print("=" * 80)

    return best_obj, msg, best_fit


def train_vit(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    loss_fn,
    device: torch.device,
    num_epochs: int,
    lr: float = 1e-3,
    use_scheduler: bool = True,
    tag: str = ""
):
    """Standard training loop with optional warmup+cosine scheduler."""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    total_steps = num_epochs * len(train_loader)
    if use_scheduler:
        scheduler = get_warmup_cosine_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=max(100, total_steps // 10),
        )
    else:
        scheduler = None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0

    step = 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            probs = F.softmax(outputs, dim=-1)
            labels_one_hot = F.one_hot(labels, num_classes=10).float()

            loss = loss_fn(labels_one_hot, probs)
            loss.backward()
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            running_loss += loss.item() * labels.size(0)
            preds = probs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

            step += 1

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total

        # validation
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                probs = F.softmax(outputs, dim=-1)
                labels_one_hot = F.one_hot(labels, num_classes=10).float()

                loss = loss_fn(labels_one_hot, probs)

                val_loss_sum += loss.item() * labels.size(0)
                preds = probs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"{tag} Epoch {epoch}/{num_epochs} "
            f"- Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch

    return best_val_acc, best_val_loss, best_epoch, history


def plot_val_acc(history_ce, history_ev, out_path: str, title: str):
    epochs = range(1, len(history_ce["val_acc"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history_ce["val_acc"], label="CE")
    plt.plot(epochs, history_ev["val_acc"], label="Evolved")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved plot to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs_small", type=int, default=100)
    parser.add_argument("--epochs_big", type=int, default=100)
    parser.add_argument("--ga_ckpt", type=str,
                        default="nas_loss_vit_pytorch_tb/nas_loss_vit_pytorch_tb_vit_4")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load best evolved loss from GA
    best_loss_obj, best_msg, best_fit = load_best_loss(args.ga_ckpt)
    evolved_loss_fn = make_evolved_loss(best_loss_obj)
    print("\n=== Long run: Small ViT (64x64), CE vs Evolved ===")
    train_loader_s, val_loader_s, _ = get_cifar10_dataloaders(
        batch_size=128,
        img_size=64,
        augmentation_magnitude=-1,  # no RandAug
        num_workers=4,
        noise_prob=0.3,  
    )

    # CE
    model_small_ce = create_vit_tiny(img_size=64, num_classes=10, dropout=0.1)
    ce_best_acc_s, ce_best_loss_s, ce_best_epoch_s, hist_ce_s = train_vit(
        model_small_ce,
        train_loader_s,
        val_loader_s,
        ce_loss_prob,
        device,
        num_epochs=args.epochs_small,
        tag="[Small-CE]"
    )

    torch.save(
        {
            "history": hist_ce_s,
            "best_val_acc": ce_best_acc_s,
            "best_val_loss": ce_best_loss_s,
            "best_epoch": ce_best_epoch_s,
        },
        "long_small_ce.pt",
    )
    print(f"Small ViT CE: best_val_acc={ce_best_acc_s:.4f} at epoch {ce_best_epoch_s}")

    # Evolved
    model_small_ev = create_vit_tiny(img_size=64, num_classes=10, dropout=0.1)
    ev_best_acc_s, ev_best_loss_s, ev_best_epoch_s, hist_ev_s = train_vit(
        model_small_ev,
        train_loader_s,
        val_loader_s,
        evolved_loss_fn,
        device,
        num_epochs=args.epochs_small,
        tag="[Small-Evolved]"
    )

    torch.save(
        {
            "history": hist_ev_s,
            "best_val_acc": ev_best_acc_s,
            "best_val_loss": ev_best_loss_s,
            "best_epoch": ev_best_epoch_s,
            "msg": best_msg,
            "fitness": best_fit,
        },
        "long_small_evolved.pt",
    )
    print(f"Small ViT evolved: best_val_acc={ev_best_acc_s:.4f} at epoch {ev_best_epoch_s}")

    plot_val_acc(
        hist_ce_s,
        hist_ev_s,
        "long_small_val_acc.png",
        "Small ViT (64x64) – CE vs Evolved",
    )

    # ------------------------------------------------------------------
    # 2) RandAug ViT-Tiny (96x6) – long run
    # ------------------------------------------------------------------
    print("\n=== Long run: RandAug ViT-Tiny (96x96), CE vs Evolved ===")
    train_loader_b, val_loader_b, _ = get_cifar10_dataloaders(
        batch_size=128,
        img_size=96,
        augmentation_magnitude=5,  # RandAug
        num_workers=4,
        noise_prob=0.3,  
    )

    # CE
    model_big_ce = create_vit_tiny(img_size=96, num_classes=10, dropout=0.1)
    ce_best_acc_b, ce_best_loss_b, ce_best_epoch_b, hist_ce_b = train_vit(
        model_big_ce,
        train_loader_b,
        val_loader_b,
        ce_loss_prob,
        device,
        num_epochs=args.epochs_big,
        tag="[Big-CE]"
    )

    torch.save(
        {
            "history": hist_ce_b,
            "best_val_acc": ce_best_acc_b,
            "best_val_loss": ce_best_loss_b,
            "best_epoch": ce_best_epoch_b,
        },
        "long_big_ce.pt",
    )
    print(f"RandAug ViT-Tiny CE: best_val_acc={ce_best_acc_b:.4f} at epoch {ce_best_epoch_b}")

    # Evolved
    model_big_ev = create_vit_tiny(img_size=96, num_classes=10, dropout=0.1)
    ev_best_acc_b, ev_best_loss_b, ev_best_epoch_b, hist_ev_b = train_vit(
        model_big_ev,
        train_loader_b,
        val_loader_b,
        evolved_loss_fn,
        device,
        num_epochs=args.epochs_big,
        tag="[Big-Evolved]"
    )

    torch.save(
        {
            "history": hist_ev_b,
            "best_val_acc": ev_best_acc_b,
            "best_val_loss": ev_best_loss_b,
            "best_epoch": ev_best_epoch_b,
            "msg": best_msg,
            "fitness": best_fit,
        },
        "long_big_evolved.pt",
    )
    print(f"RandAug ViT-Tiny evolved: best_val_acc={ev_best_acc_b:.4f} at epoch {ev_best_epoch_b}")

    plot_val_acc(
        hist_ce_b,
        hist_ev_b,
        "long_big_val_acc.png",
        "RandAug ViT-Tiny (96x96) – CE vs Evolved",
    )

    print("\nDone. Saved:")
    print("  long_small_ce.pt, long_small_evolved.pt, long_small_val_acc.png")
    print("  long_big_ce.pt,  long_big_evolved.pt,  long_big_val_acc.png")


if __name__ == "__main__":
    main()
