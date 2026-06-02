"""
HuBMAP 2026: Native PyTorch Dataset for Mask R-CNN.
Handles YOLO-to-MaskRCNN coordinate conversion and data loading.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class HubmapDataset(Dataset):
    """
    PyTorch Dataset for HuBMAP 3-Class Instance Segmentation.
    Expects labels in normalized YOLO format: [class_id, xc, yc, w, h, poly_x1, poly_y1, ...]
    """

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        transforms=None,
        img_size: int = 512,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transforms = transforms
        self.img_size = img_size
        
        # Only index images that have a corresponding label file
        self.image_paths = sorted([
            p for p in self.images_dir.glob("*.tif")
            if (self.labels_dir / f"{p.stem}.txt").exists()
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def _parse_yolo_label(self, label_path: Path) -> Tuple[List[int], List[List[float]]]:
        """Parses the YOLO .txt file. Returns class labels and raw polygons."""
        classes, polygons = [], []
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                classes.append(int(parts[0]) + 1)  # MaskRCNN expects 0 as background
                polygons.append([float(x) for x in parts[1:]])
        return classes, polygons

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_path = self.image_paths[idx]
        label_path = self.labels_dir / f"{img_path.stem}.txt"

        # 1. Load Image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 2. Parse Labels & Polygons
        classes, norm_polygons = self._parse_yolo_label(label_path)
        
        boxes = []
        masks = []
        labels = []

        # 3. Rasterize Polygons to Masks & Extract Bounding Boxes
        for cls_id, poly in zip(classes, norm_polygons):
            # Denormalize polygon coordinates
            coords = np.array(poly, dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= self.img_size
            coords[:, 1] *= self.img_size
            pts = np.int32([coords])

            # Generate Binary Mask
            mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
            cv2.fillPoly(mask, pts, 1)

            # Extract Absolute Bounding Box [xmin, ymin, xmax, ymax]
            x_min, y_min = coords.min(axis=0)
            x_max, y_max = coords.max(axis=0)

            # Prevent zero-area boxes
            if x_max > x_min and y_max > y_min:
                boxes.append([x_min, y_min, x_max, y_max])
                masks.append(mask)
                labels.append(cls_id)

        # 4. Handle Empty Targets
        if not boxes:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            masks = torch.zeros((0, self.img_size, self.img_size), dtype=torch.uint8)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            masks = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        # 5. Apply Transforms (Macenko, Albumentations)
        if self.transforms is not None:
            # Note: The transforms wrapper must handle both boxes and masks
            image, target = self.transforms(image, {"boxes": boxes, "masks": masks, "labels": labels})
        else:
            image = torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
            target = {"boxes": boxes, "masks": masks, "labels": labels}

        return image, target