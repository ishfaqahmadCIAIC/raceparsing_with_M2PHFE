#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Race-Component Dataset Loader - FIXED VERSION FOR 23K DATASET
=============================================================
Changes from original:
  1. Mask validation: remaps invalid values (-1, >55) to background (55)
     instead of crashing  needed for new 23k UTKFace dataset
  2. CoarseDropout: updated to new albumentations API parameter names
  3. Stronger augmentations: aggressive crop, rotation, dropout to fight overfitting
  4. Removed old assert that blocked masks with values outside 0-55

Classes loaded from masks:
  0-54  = face components (5 races × 11 components)
  55    = background
  Total = 56 classes (model output size set by training script Config)
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from typing import Dict, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data.distributed import DistributedSampler


class RaceComponentDataset(Dataset):
    """
    Dataset for race-specific component segmentation.

    Supports both:
      - Old 1k dataset (balanced_race_dataset_1k with race subdirectories)
      - New 23k dataset (utkface_race_components_dataset with flat image dir)

    CSV must contain columns: image_id, race_id, img_path, mask_path
    """

    def __init__(
            self,
            csv_path: str,
            mode: str = 'train',
            transform: Optional[A.Compose] = None,
            num_classes: int = 56,
            num_races: int = 5,
            num_components: int = 11,
            img_size: int = 512
    ):
        """
        Args:
            csv_path: Path to CSV file (must have img_path and mask_path columns)
            mode: 'train' or 'val'
            transform: Albumentations transforms
            num_classes: 56 (5 races × 11 components + 1 background)
            num_races: 5
            num_components: 11
            img_size: Image size for resizing
        """
        self.csv_path = csv_path
        self.metadata = pd.read_csv(csv_path)
        self.mode = mode
        self.transform = transform
        self.num_classes = num_classes
        self.num_races = num_races
        self.num_components = num_components
        self.img_size = img_size

        # Get unique image IDs
        self.image_ids = self.metadata['image_id'].unique()

        print(f"Loaded {len(self.image_ids)} images for {mode} mode")

        # Race distribution
        if 'race_id' in self.metadata.columns:
            self.race_dist = self.metadata.groupby('race_id')['image_id'].nunique()
            print(f"Race distribution: {dict(self.race_dist)}")

        # Set default transform if not provided
        if self.transform is None:
            if self.mode == 'train':
                self.transform = get_train_transforms(self.img_size)
            else:
                self.transform = get_val_transforms(self.img_size)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample"""
        image_id = self.image_ids[idx]

        # Get metadata for this image
        img_metadata = self.metadata[self.metadata['image_id'] == image_id].iloc[0]

        img_path = img_metadata['img_path']
        mask_path = img_metadata['mask_path']

        # Load image
        if not os.path.exists(img_path):
            raise FileNotFoundError(
                f"Image not found: {img_path}\n"
                f"Make sure paths in CSV are correct!"
            )

        image = np.array(Image.open(img_path).convert('RGB'))

        # Load mask
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        mask = np.load(mask_path)

        # Validate mask for NaN
        if np.isnan(mask).any():
            raise ValueError(f"NaN found in mask: {mask_path}")

        # Get race label
        race_id = int(img_metadata['race_id'])

        # Process mask: values 0-54 = face components, 55 = background
        # FIX: Remap any invalid values (-1 or >55) to background (55)
        # New 23k dataset has some masks with -1 (unlabeled pixels from BiSeNet)
        mask_processed = mask.copy().astype(np.int64)
        mask_processed[(mask_processed < 0) | (mask_processed > 55)] = 55

        # Apply augmentations
        if self.transform:
            augmented = self.transform(image=image, mask=mask_processed)
            image = augmented['image']
            mask_processed = augmented['mask']
            mask_processed = mask_processed.long()
        else:
            image = T.ToTensor()(image)
            image = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)
            mask_processed = torch.from_numpy(mask_processed).long()

        return {
            'image': image,           # (3, H, W)
            'mask': mask_processed,   # (H, W) with values 0-55
            'race_id': torch.tensor(race_id, dtype=torch.long),  # 0-4
            'image_id': image_id,
            'filename': os.path.basename(img_path)
        }


def get_train_transforms(img_size: int = 512):
    """
    Strong training augmentations to fight overfitting.

    Key changes from original:
      - RandomResizedCrop scale (0.5, 1.0)  was (0.8, 1.0)
      - Rotation ±30°  was ±15°
      - CoarseDropout added  randomly erases patches
      - Stronger color/blur augmentations
    """
    return A.Compose([
        # Aggressive random crop  forces model to learn from partial faces
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.5, 1.0),
            ratio=(0.75, 1.33),
            p=1.0
        ),

        A.HorizontalFlip(p=0.5),

        # Strong geometric transforms
        A.Affine(
            scale=(0.8, 1.2),
            translate_percent={'x': (-0.1, 0.1), 'y': (-0.1, 0.1)},
            rotate=(-30, 30),
            p=0.7
        ),

        # CoarseDropout  randomly erases patches (new albumentations API)
        A.CoarseDropout(
            num_holes_range=(2, 8),
            hole_height_range=(img_size // 16, img_size // 8),
            hole_width_range=(img_size // 16, img_size // 8),
            p=0.5
        ),

        # Blur augmentations
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 9), p=1.0),
            A.MotionBlur(blur_limit=9, p=1.0),
            A.MedianBlur(blur_limit=7, p=1.0),
        ], p=0.4),

        # Geometric distortions
        A.OneOf([
            A.OpticalDistortion(distort_limit=0.4, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.4, p=1.0),
            A.ElasticTransform(alpha=1, sigma=50, p=1.0),
        ], p=0.3),

        # Color augmentations
        A.HueSaturationValue(
            hue_shift_limit=30,
            sat_shift_limit=40,
            val_shift_limit=30,
            p=0.6
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.6
        ),

        # Additional augmentations
        A.RandomGamma(gamma_limit=(70, 130), p=0.3),
        A.CLAHE(clip_limit=4.0, p=0.2),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.3),

        # Normalization
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_val_transforms(img_size: int = 512):
    """Validation transforms (no augmentation, just resize and normalize)"""
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def create_data_loaders(
        train_csv: str,
        val_csv: str,
        batch_size: int = 8,
        img_size: int = 512,
        num_workers: int = 4,
        rank: int = 0,
        world_size: int = 1
):
    """
    Create data loaders with multi-GPU support.

    Args:
        train_csv: Path to train CSV (must have img_path and mask_path columns)
        val_csv: Path to val CSV (must have img_path and mask_path columns)
        batch_size: Batch size per GPU
        img_size: Image size
        num_workers: Number of data loading workers
        rank: Process rank for distributed training
        world_size: Total number of processes

    Returns:
        train_loader, val_loader, train_sampler
    """

    # Create datasets
    train_dataset = RaceComponentDataset(
        csv_path=train_csv,
        mode='train',
        transform=get_train_transforms(img_size),
        img_size=img_size
    )

    val_dataset = RaceComponentDataset(
        csv_path=val_csv,
        mode='val',
        transform=get_val_transforms(img_size),
        img_size=img_size
    )

    # Multi-GPU: Create distributed samplers
    if world_size > 1:
        if rank == 0:
            print(f"Creating DistributedSampler for rank {rank}/{world_size}")

        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True
        )

        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False
        )

        shuffle = False
    else:
        if rank == 0:
            print("Using standard DataLoader (no distributed sampler)")
        train_sampler = None
        val_sampler = None
        shuffle = True

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=shuffle if train_sampler is None else False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    if rank == 0:
        print(f"\n? DataLoaders created:")
        print(f"   Train batches per GPU: {len(train_loader)}")
        print(f"   Val batches per GPU: {len(val_loader)}")
        if world_size > 1:
            print(f"   Effective batch size: {batch_size * world_size}")

    return train_loader, val_loader, train_sampler


# ============================================================================
# Testing
# ============================================================================

if __name__ == '__main__':
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("TESTING RACE COMPONENT DATASET")
    print("=" * 70)

    # Update these paths to test with your dataset
    train_csv = '/home/sha/PycharmProjects/Race Segmentation/CelebMASKHQ/utkface_race_components_dataset/RaceParsing_train.csv'
    val_csv = '/home/sha/PycharmProjects/Race Segmentation/CelebMASKHQ/utkface_race_components_dataset/RaceParsing_val.csv'

    if not os.path.exists(train_csv):
        print(f"Train CSV not found: {train_csv}")
        exit(1)

    if not os.path.exists(val_csv):
        print(f"Val CSV not found: {val_csv}")
        exit(1)

    print(f"Train CSV: {train_csv}")
    print(f"Val CSV: {val_csv}\n")

    print("Creating dataset...")
    dataset = RaceComponentDataset(
        csv_path=train_csv,
        mode='train',
        img_size=256  # Using 256 for faster testing
    )

    print(f"\nDataset size: {len(dataset)}")

    print("\nLoading first sample...")
    try:
        sample = dataset[0]

        print(f"Sample loaded successfully:")
        print(f"   Image shape: {sample['image'].shape}")
        print(f"   Mask shape: {sample['mask'].shape}")
        print(f"   Race ID: {sample['race_id'].item()}")
        print(f"   Image ID: {sample['image_id']}")
        print(f"   Mask range: [{sample['mask'].min()}, {sample['mask'].max()}]")
        print(f"   Unique mask values: {torch.unique(sample['mask']).tolist()}")

        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Image (denormalize)
        img = sample['image'].numpy().transpose(1, 2, 0)
        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)

        axes[0].imshow(img)
        axes[0].set_title(f"Image: {sample['image_id']}")
        axes[0].axis('off')

        # Mask
        mask = sample['mask'].numpy()
        axes[1].imshow(mask, cmap='tab20')
        axes[1].set_title(f"Mask (Race: {sample['race_id'].item()})")
        axes[1].axis('off')

        plt.tight_layout()
        plt.savefig('dataset_test.png', dpi=150)
        print("\nSaved visualization to 'dataset_test.png'")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED!")
    print("=" * 70)