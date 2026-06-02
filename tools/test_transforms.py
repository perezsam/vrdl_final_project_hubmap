"""
HuBMAP 2026: Augmentation & Domain Adaptation Engine
Wraps Albumentations and torchstain for High-Resolution Mask R-CNN training.
"""

import cv2
from typing import Dict

import albumentations as A
import numpy as np
import torch
import torchstain
import torchvision


class MacenkoNormalizer:
    def __init__(self, reference_image: np.ndarray, p: float = 0.5):
        self.p = p
        self.normalizer = torchstain.normalizers.MacenkoNormalizer(backend='numpy')
        self.normalizer.fit(reference_image)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.p:
            try:
                norm_img, _, _ = self.normalizer.normalize(I=image)
                return norm_img
            except Exception:
                return image
        return image


class HubmapTransforms:
    def __init__(self, is_train: bool, macenko_ref: np.ndarray = None, img_size: int = 512):
        self.is_train = is_train
        self.img_size = img_size
        
        self.macenko = None
        if is_train and macenko_ref is not None:
            self.macenko = MacenkoNormalizer(reference_image=macenko_ref, p=0.5)
        elif not is_train and macenko_ref is not None:
            self.macenko = MacenkoNormalizer(reference_image=macenko_ref, p=1.0)

        # We DO NOT use BboxParams anymore to prevent Albumentations from desyncing masks and labels
        if is_train:
            self.augs = A.Compose([
                A.Resize(height=img_size, width=img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(scale=(0.8, 1.2), translate_percent=(-0.1, 0.1), rotate=(-180, 180), p=0.5),
                A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.3),
                A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.3),
            ])
        else:
            self.augs = A.Compose([
                A.Resize(height=img_size, width=img_size)
            ])

    def __call__(self, image: np.ndarray, target: Dict[str, torch.Tensor]) -> tuple:
        if self.macenko is not None:
            image = self.macenko(image)

        masks = list(target["masks"].numpy())
        labels = target["labels"].numpy().tolist()
        
        # 1. Handle naturally empty WSI tiles
        if not masks:
            image = cv2.resize(image, (self.img_size, self.img_size))
            img_tensor = torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
            
            target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target["labels"] = torch.zeros((0,), dtype=torch.int64)
            target["masks"] = torch.zeros((0, self.img_size, self.img_size), dtype=torch.uint8)
            return img_tensor, target

        # 2. Augment ONLY the image and masks
        augmented = self.augs(
            image=image,
            masks=masks
        )

        img_tensor = torch.as_tensor(augmented['image'], dtype=torch.float32).permute(2, 0, 1) / 255.0
        
        valid_masks = []
        valid_labels = []
        
        # 3. Filter valid masks and keep labels perfectly synced
        for m, l in zip(augmented['masks'], labels):
            m_tensor = torch.as_tensor(m, dtype=torch.uint8)
            if m_tensor.sum() >= 16:  # Mathematical min_area filter
                valid_masks.append(m_tensor)
                valid_labels.append(l)

        if len(valid_masks) > 0:
            target["masks"] = torch.stack(valid_masks)
            target["labels"] = torch.as_tensor(valid_labels, dtype=torch.int64)
            
            # 4. Dynamically calculate mathematically perfect bounding boxes from augmented masks
            boxes = torchvision.ops.masks_to_boxes(target["masks"])
            
            # 5. Safety check: Remove degenerate boxes (width or height == 0) caused by severe clipping
            valid_idx = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            
            if valid_idx.any():
                target["boxes"] = boxes[valid_idx]
                target["labels"] = target["labels"][valid_idx]
                target["masks"] = target["masks"][valid_idx]
            else:
                target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
                target["labels"] = torch.zeros((0,), dtype=torch.int64)
                target["masks"] = torch.zeros((0, self.img_size, self.img_size), dtype=torch.uint8)
        else:
            target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target["labels"] = torch.zeros((0,), dtype=torch.int64)
            target["masks"] = torch.zeros((0, self.img_size, self.img_size), dtype=torch.uint8)

        return img_tensor, target