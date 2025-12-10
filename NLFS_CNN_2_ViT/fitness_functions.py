import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import numpy as np
import time
from typing import Tuple, Optional, Dict, Any
from data_augmentation import get_cifar10_dataloaders
from cnn_model import create_resnet_small

def get_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps, target_lr=1e-3, min_lr=1e-7):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        else:
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(min_lr / target_lr, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)

def train_model(model, train_loader, val_loader, loss_fn, optimizer, scheduler, device, num_epochs, steps_per_epoch, early_stop_threshold=None, early_stop_epoch=6):
    model.to(device)
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    best_val_acc = 0.0
    best_val_loss = float('inf')
    best_train_acc = 0.0

    train_iter = iter(train_loader)

    for epoch in range(num_epochs):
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
            if torch.isnan(loss) or torch.isinf(loss): return None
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
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_loss /= steps_per_epoch
        train_acc = train_correct / train_total
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                labels_one_hot = torch.nn.functional.one_hot(labels, num_classes=10).float()
                outputs_probs = torch.nn.functional.softmax(outputs, dim=-1)
                try:
                    loss = loss_fn(labels_one_hot, outputs_probs)
                    val_loss += loss.item()
                except: pass
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = val_correct / len(val_loader.dataset)
        
        if val_acc > best_val_acc: best_val_acc = val_acc
        if val_loss < best_val_loss: best_val_loss = val_loss
        if train_acc > best_train_acc: best_train_acc = train_acc
        
        if early_stop_threshold is not None and epoch >= early_stop_epoch:
            if train_acc < early_stop_threshold: return None

    summary = {'best_train_acc': best_train_acc, 'best_val_acc': best_val_acc}
    return best_val_acc, best_val_loss, summary


def fitness_function_vit_standard(loss_fn, device=None):
    """
    INITIALIZATION PHASE
    4 Epochs: Just enough to verify the loss function isn't broken.
    """
    if device is None: device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    start = time.time()
    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=256, img_size=32, augmentation_magnitude=-1, num_workers=2
    )
    model = create_resnet_small(img_size=32, num_classes=10, dropout=0.0)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    scheduler = get_warmup_cosine_scheduler(optimizer, 4 * 50, warmup_steps=20)
    result = train_model(model, train_loader, val_loader, loss_fn, optimizer, scheduler, device, 4, 50, 0.20, 3)
    
    if result is None: return None
    best_val_acc, best_val_loss, history = result
    return best_val_acc, best_val_loss, time.time() - start, history

def fitness_function_vit_rand_aug(loss_fn, device=None):
    """
    EVOLUTION PHASE
    4 Epochs Screening + 20 Epochs Main Training
    """
    if device is None: device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=128, img_size=32, augmentation_magnitude=-1, num_workers=2
    )
    model = create_resnet_small(img_size=32, num_classes=10, dropout=0.0)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = get_warmup_cosine_scheduler(optimizer, 4 * 50, warmup_steps=40)

    result = train_model(model, train_loader, val_loader, loss_fn, optimizer, scheduler, device, 4, 50)
    if result is None: return None
    
    _, _, summary = result
    if summary['best_train_acc'] < 0.20: return None

    start = time.time()
    train_loader, val_loader, _ = get_cifar10_dataloaders(
        batch_size=128, img_size=32, augmentation_magnitude=5, num_workers=2
    )
    model = create_resnet_small(img_size=32, num_classes=10, dropout=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    scheduler = get_warmup_cosine_scheduler(optimizer, 20 * 75, 200)

    result = train_model(model, train_loader, val_loader, loss_fn, optimizer, scheduler, device, 20, 75, 0.15, 10)
    if result is None: return None

    best_val_acc, best_val_loss, history = result
    
    return best_val_acc, best_val_loss, time.time() - start, history