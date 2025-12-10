
import torch
import torchvision
import torchvision.transforms as transforms
from torchvision import datasets 
from torch.utils.data import DataLoader, random_split
from PIL import Image, ImageEnhance, ImageOps
import random
import numpy as np
from typing import Tuple, Optional

class NoisyCIFAR10(datasets.CIFAR10):
    """
    CIFAR-10 where a fraction of training labels are randomly corrupted.

    noise_prob: fraction of labels to replace with a random class (0–1).
    num_classes: number of classes (10 for CIFAR-10).
    """

    def __init__(self, *args, noise_prob: float = 0.0,
                 num_classes: int = 10, **kwargs):
        super().__init__(*args, **kwargs)

        if self.train and noise_prob > 0.0:
            targets = np.array(self.targets)
            n = len(targets)
    
            mask = np.random.rand(n) < noise_prob
            num_noisy = mask.sum()

            if num_noisy > 0:
                random_labels = np.random.randint(
                    low=0, high=num_classes, size=num_noisy
                )
                targets[mask] = random_labels

            self.targets = targets.tolist()



class RandAugment:
    """
    RandAugment: Practical automated data augmentation.

    Based on "RandAugment: Practical automated data augmentation with a reduced search space"
    https://arxiv.org/abs/1909.13719

    Args:
        n: Number of augmentation transformations to apply sequentially
        m: Magnitude for all augmentation transformations (0-15)
    """

    def __init__(self, n: int = 2, m: int = 9):
        self.n = n
        self.m = m
        self.augment_list = [
            self.auto_contrast,
            self.equalize,
            self.invert,
            self.rotate,
            self.posterize,
            self.solarize,
            self.color,
            self.contrast,
            self.brightness,
            self.sharpness,
            self.shear_x,
            self.shear_y,
            self.translate_x,
            self.translate_y,
        ]

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply RandAugment to an image."""
        if self.m == -1:  # No augmentation for testing
            return img

        ops = random.choices(self.augment_list, k=self.n)
        for op in ops:
            img = op(img)
        return img

    def _float_parameter(self, level: int, maxval: float) -> float:
        """Map level (0-15) to a float parameter."""
        return float(level) * maxval / 15.0

    def _int_parameter(self, level: int, maxval: int) -> int:
        """Map level (0-15) to an int parameter."""
        return int(level * maxval / 15)

    def auto_contrast(self, img: Image.Image) -> Image.Image:
        """Apply AutoContrast to the image."""
        return ImageOps.autocontrast(img)

    def equalize(self, img: Image.Image) -> Image.Image:
        """Equalize the image histogram."""
        return ImageOps.equalize(img)

    def invert(self, img: Image.Image) -> Image.Image:
        """Invert the image colors."""
        return ImageOps.invert(img)

    def rotate(self, img: Image.Image) -> Image.Image:
        """Rotate the image by a random angle."""
        degrees = self._float_parameter(self.m, 30.0)
        if random.random() > 0.5:
            degrees = -degrees
        return img.rotate(degrees, fillcolor=(128, 128, 128))

    def posterize(self, img: Image.Image) -> Image.Image:
        """Posterize the image."""
        bits = 4 - self._int_parameter(self.m, 4)
        return ImageOps.posterize(img, bits)

    def solarize(self, img: Image.Image) -> Image.Image:
        """Solarize the image."""
        threshold = 256 - self._int_parameter(self.m, 256)
        return ImageOps.solarize(img, threshold)

    def color(self, img: Image.Image) -> Image.Image:
        """Adjust color balance."""
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5:
            factor = 1.0 / factor if factor != 0 else 1.0
        return ImageEnhance.Color(img).enhance(factor)

    def contrast(self, img: Image.Image) -> Image.Image:
        """Adjust contrast."""
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5:
            factor = 1.0 / factor if factor != 0 else 1.0
        return ImageEnhance.Contrast(img).enhance(factor)

    def brightness(self, img: Image.Image) -> Image.Image:
        """Adjust brightness."""
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5:
            factor = 1.0 / factor if factor != 0 else 1.0
        return ImageEnhance.Brightness(img).enhance(factor)

    def sharpness(self, img: Image.Image) -> Image.Image:
        """Adjust sharpness."""
        factor = self._float_parameter(self.m, 1.8) + 0.1
        if random.random() > 0.5:
            factor = 1.0 / factor if factor != 0 else 1.0
        return ImageEnhance.Sharpness(img).enhance(factor)

    def shear_x(self, img: Image.Image) -> Image.Image:
        """Shear the image along the X axis."""
        shear = self._float_parameter(self.m, 0.3)
        if random.random() > 0.5:
            shear = -shear
        width, height = img.size
        return img.transform(
            (width, height),
            Image.AFFINE,
            (1, shear, 0, 0, 1, 0),
            fillcolor=(128, 128, 128)
        )

    def shear_y(self, img: Image.Image) -> Image.Image:
        """Shear the image along the Y axis."""
        shear = self._float_parameter(self.m, 0.3)
        if random.random() > 0.5:
            shear = -shear
        width, height = img.size
        return img.transform(
            (width, height),
            Image.AFFINE,
            (1, 0, 0, shear, 1, 0),
            fillcolor=(128, 128, 128)
        )

    def translate_x(self, img: Image.Image) -> Image.Image:
        """Translate the image along the X axis."""
        pixels = self._int_parameter(self.m, 10)
        if random.random() > 0.5:
            pixels = -pixels
        width, height = img.size
        return img.transform(
            (width, height),
            Image.AFFINE,
            (1, 0, pixels, 0, 1, 0),
            fillcolor=(128, 128, 128)
        )

    def translate_y(self, img: Image.Image) -> Image.Image:
        """Translate the image along the Y axis."""
        pixels = self._int_parameter(self.m, 10)
        if random.random() > 0.5:
            pixels = -pixels
        width, height = img.size
        return img.transform(
            (width, height),
            Image.AFFINE,
            (1, 0, 0, 0, 1, pixels),
            fillcolor=(128, 128, 128)
        )


class ResizeKeepAspectRatio:
    """
    Resize image while maintaining aspect ratio, then center crop.

    Args:
        target_size: Target size (height and width)
    """

    def __init__(self, target_size: int):
        self.target_size = target_size

    def __call__(self, img: Image.Image) -> Image.Image:
        """Resize and crop the image."""
        width, height = img.size

        if width < height:
            new_width = self.target_size
            new_height = int(height * self.target_size / width)
        else:
            new_height = self.target_size
            new_width = int(width * self.target_size / height)

        img = img.resize((new_width, new_height), Image.BILINEAR)

        # Center crop to target size
        left = (new_width - self.target_size) // 2
        top = (new_height - self.target_size) // 2
        right = left + self.target_size
        bottom = top + self.target_size

        img = img.crop((left, top, right, bottom))
        return img


def get_cifar10_dataloaders(
    batch_size: int = 128,
    img_size: int = 224,
    augmentation_magnitude: int = 9,
    validation_split: float = 0.1,
    num_workers: int = 4,
    pin_memory: bool = True,
    noise_prob: float = 0.0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Get CIFAR-10 data loaders with RandAugment.

    Args:
        batch_size: Batch size for training
        img_size: Target image size
        augmentation_magnitude: RandAugment magnitude (0-15, -1 for no augmentation)
        validation_split: Fraction of training data to use for validation
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]

    if augmentation_magnitude >= 0:
        train_transform = transforms.Compose([
            ResizeKeepAspectRatio(img_size),
            RandAugment(n=2, m=augmentation_magnitude),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    test_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    if noise_prob > 0.0:
        train_dataset = NoisyCIFAR10(
            root='./data',
            train=True,
            download=True,
            transform=train_transform,
            noise_prob=noise_prob,
            num_classes=10,
        )
    else:
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data',
            train=True,
            download=True,
            transform=train_transform
        )

    test_dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=test_transform
    )

    train_size = int((1 - validation_split) * len(train_dataset))
    val_size = len(train_dataset) - train_size

    val_dataset_full = torchvision.datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=test_transform
    )

    train_dataset, _ = random_split(train_dataset, [train_size, val_size])
    _, val_dataset = random_split(val_dataset_full, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


def get_cifar100_dataloaders(
    batch_size: int = 128,
    img_size: int = 224,
    augmentation_magnitude: int = 9,
    validation_split: float = 0.1,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Get CIFAR-100 data loaders with RandAugment.

    Args:
        batch_size: Batch size for training
        img_size: Target image size
        augmentation_magnitude: RandAugment magnitude (0-15, -1 for no augmentation)
        validation_split: Fraction of training data to use for validation
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    mean = [0.5071, 0.4867, 0.4408]
    std = [0.2675, 0.2565, 0.2761]

    if augmentation_magnitude >= 0:
        train_transform = transforms.Compose([
            ResizeKeepAspectRatio(img_size),
            RandAugment(n=2, m=augmentation_magnitude),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    test_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    train_dataset = torchvision.datasets.CIFAR100(
        root='./data',
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = torchvision.datasets.CIFAR100(
        root='./data',
        train=False,
        download=True,
        transform=test_transform
    )

    train_size = int((1 - validation_split) * len(train_dataset))
    val_size = len(train_dataset) - train_size

    val_dataset_full = torchvision.datasets.CIFAR100(
        root='./data',
        train=True,
        download=True,
        transform=test_transform
    )

    train_dataset, _ = random_split(train_dataset, [train_size, val_size])
    _, val_dataset = random_split(val_dataset_full, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("Testing CIFAR-10 data loaders...")
    train_loader, val_loader, test_loader = get_cifar10_dataloaders(
        batch_size=32, img_size=224, augmentation_magnitude=9
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # Check one batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
