import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from PIL import Image, ImageEnhance, ImageOps
import random
import numpy as np
from typing import Tuple, Optional

class RandAugment:
    def __init__(self, n: int = 2, m: int = 9):
        self.n = n
        self.m = m
        self.augment_list = [
            self.auto_contrast, self.equalize, self.invert, self.rotate,
            self.posterize, self.solarize, self.color, self.contrast,
            self.brightness, self.sharpness, self.shear_x, self.shear_y,
            self.translate_x, self.translate_y,
        ]
    def __call__(self, img: Image.Image) -> Image.Image:
        if self.m == -1: return img
        ops = random.choices(self.augment_list, k=self.n)
        for op in ops: img = op(img)
        return img
    def _float_parameter(self, level, maxval): return float(level) * maxval / 15.0
    def _int_parameter(self, level, maxval): return int(level * maxval / 15)
    def auto_contrast(self, img): return ImageOps.autocontrast(img)
    def equalize(self, img): return ImageOps.equalize(img)
    def invert(self, img): return ImageOps.invert(img)
    def rotate(self, img):
        degrees = self._float_parameter(self.m, 30.0)
        if random.random() > 0.5: degrees = -degrees
        return img.rotate(degrees, fillcolor=(128, 128, 128))
    def posterize(self, img):
        bits = 4 - self._int_parameter(self.m, 4)
        return ImageOps.posterize(img, bits)
    def solarize(self, img):
        threshold = 256 - self._int_parameter(self.m, 256)
        return ImageOps.solarize(img, threshold)
    def color(self, img):
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5: factor = 1.0 / factor
        return ImageEnhance.Color(img).enhance(factor)
    def contrast(self, img):
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5: factor = 1.0 / factor
        return ImageEnhance.Contrast(img).enhance(factor)
    def brightness(self, img):
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5: factor = 1.0 / factor
        return ImageEnhance.Brightness(img).enhance(factor)
    def sharpness(self, img):
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5: factor = 1.0 / factor
        return ImageEnhance.Sharpness(img).enhance(factor)
    def shear_x(self, img):
        shear = self._float_parameter(self.m, 0.3)
        if random.random() > 0.5: shear = -shear
        return img.transform(img.size, Image.AFFINE, (1, shear, 0, 0, 1, 0), fillcolor=(128, 128, 128))
    def shear_y(self, img):
        shear = self._float_parameter(self.m, 0.3)
        if random.random() > 0.5: shear = -shear
        return img.transform(img.size, Image.AFFINE, (1, 0, 0, shear, 1, 0), fillcolor=(128, 128, 128))
    def translate_x(self, img):
        pixels = self._int_parameter(self.m, 10)
        if random.random() > 0.5: pixels = -pixels
        return img.transform(img.size, Image.AFFINE, (1, 0, pixels, 0, 1, 0), fillcolor=(128, 128, 128))
    def translate_y(self, img):
        pixels = self._int_parameter(self.m, 10)
        if random.random() > 0.5: pixels = -pixels
        return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, pixels), fillcolor=(128, 128, 128))

class ResizeKeepAspectRatio:
    def __init__(self, target_size): self.target_size = target_size
    def __call__(self, img):
        width, height = img.size
        if width < height:
            new_width, new_height = self.target_size, int(height * self.target_size / width)
        else:
            new_width, new_height = int(width * self.target_size / height), self.target_size
        img = img.resize((new_width, new_height), Image.BILINEAR)
        left = (new_width - self.target_size) // 2
        top = (new_height - self.target_size) // 2
        img = img.crop((left, top, left + self.target_size, top + self.target_size))
        return img

# --- LEAKAGE FIX (CORRECTED) ---
def get_cifar10_dataloaders(batch_size=128, img_size=32, augmentation_magnitude=9, validation_split=0.1, num_workers=2, pin_memory=True):
    mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]

    if augmentation_magnitude >= 0:
        train_transform = transforms.Compose([
            ResizeKeepAspectRatio(img_size), RandAugment(n=2, m=augmentation_magnitude),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(img_size), transforms.ToTensor(), transforms.Normalize(mean, std)
        ])

    test_transform = transforms.Compose([
        transforms.Resize(img_size), transforms.ToTensor(), transforms.Normalize(mean, std)
    ])

    full_train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=None)
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)

    num_train = len(full_train_dataset)
    indices = list(range(num_train))
    split = int(np.floor(validation_split * num_train))

    rng = np.random.RandomState(42)
    rng.shuffle(indices)

    train_idx, val_idx = indices[split:], indices[:split]

    class TransformedSubset(torch.utils.data.Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
        def __getitem__(self, index):
            x, y = self.subset[index]
            if self.transform: x = self.transform(x)
            return x, y
        def __len__(self): return len(self.subset)

    train_subset = Subset(full_train_dataset, train_idx)
    val_subset = Subset(full_train_dataset, val_idx)

    train_dataset = TransformedSubset(train_subset, transform=train_transform)
    val_dataset = TransformedSubset(val_subset, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader, test_loader