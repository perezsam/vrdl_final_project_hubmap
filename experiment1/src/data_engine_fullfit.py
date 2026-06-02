"""
HuBMAP YOLO26 - FULL FIT ENGINE.

Aggregates 100% of available training data (WSIs 1, 2, 3, 4) into a single folder.
Bypasses cross-validation entirely for final deployment training.
"""

import json
import os
import shutil
from typing import Dict, List
import pandas as pd
import yaml
from tqdm import tqdm

class YOLODataEngineFullFit:
    def __init__(self, data_root: str = "data", img_size: int = 512) -> None:
        self.data_root = data_root
        self.img_size = img_size
        self.hubmap_dir = os.path.join(data_root, "hubmap")
        self.tile_meta_path = os.path.join(self.hubmap_dir, "tile_meta.csv")
        self.polygons_path = os.path.join(self.hubmap_dir, "polygons.jsonl")
        
        # New dedicated output folder for the Full Fit
        self.yolo_out_dir = os.path.join(data_root, "processed", "yolo_dataset_fullfit")
        self.max_empty_ratio = 0.20

        print("[INFO] Loading Metadata & Polygons for FULL FIT...")
        self.meta_df = pd.read_csv(self.tile_meta_path)
        self.annotations_map: Dict[str, List[Dict]] = {}
        
        with open(self.polygons_path, "r") as f:
            for line in f:
                data = json.loads(line)
                self.annotations_map[data["id"]] = data["annotations"]

    def calculate_telemetry(self) -> None:
        """Calculates instance counts required for Hard Negative Mining."""
        instance_counts = []
        for _, row in self.meta_df.iterrows():
            tile_id = row["id"]
            raw_annots = self.annotations_map.get(tile_id, [])
            vessels = [a for a in raw_annots if a["type"] == "blood_vessel"]
            instance_counts.append(len(vessels))
        self.meta_df["instance_count"] = instance_counts

    def build_full_fit_directory(self) -> None:
        """Aggregates WSIs 1-4. No validation split."""
        print("\n[INFO] Building Full Fit Directory (WSIs 1, 2, 3, 4)...")
        
        # We only need a train directory, but YOLO expects a val directory structure
        # to exist, even if we disable it in the training script.
        os.makedirs(os.path.join(self.yolo_out_dir, "train", "images"), exist_ok=True)
        os.makedirs(os.path.join(self.yolo_out_dir, "train", "labels"), exist_ok=True)

        # Grab all tiles from WSIs 1, 2, 3, and 4. (Excludes Dataset 3 / WSIs 6-14)
        train_df = self.meta_df[
            self.meta_df['source_wsi'].isin([1, 2, 3, 4]) & 
            self.meta_df['dataset'].isin([1, 2])
        ].copy()

        # Apply Hard Negative Mining (Keep 20% empty background tiles)
        empty_tiles = train_df[train_df["instance_count"] == 0]
        pos_tiles = train_df[train_df["instance_count"] > 0]
        
        allowed_empties = int((len(pos_tiles) * self.max_empty_ratio) / (1 - self.max_empty_ratio))
        
        if len(empty_tiles) > allowed_empties:
            empty_tiles = empty_tiles.sample(n=allowed_empties, random_state=42)
            
        train_df = pd.concat([pos_tiles, empty_tiles]).sample(frac=1, random_state=42)

        print(f"  > Packing {len(train_df)} total tiles into the training pool.")
        
        self._process_subset(train_df, "train")
        self._generate_yaml()

    def _process_subset(self, df: pd.DataFrame, split_name: str) -> None:
        desc = f"Processing {split_name.upper()}"
        for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
            tile_id = row["id"]
            src_img = os.path.join(self.hubmap_dir, "train", f"{tile_id}.tif")
            dst_img = os.path.join(self.yolo_out_dir, split_name, "images", f"{tile_id}.tif")
            lbl_path = os.path.join(self.yolo_out_dir, split_name, "labels", f"{tile_id}.txt")

            if os.path.exists(src_img):
                shutil.copy(src_img, dst_img)

            raw_annots = self.annotations_map.get(tile_id, [])
            yolo_polygons = []
            for annot in raw_annots:
                if annot["type"] != "blood_vessel":
                    continue
                coords = annot["coordinates"][0]
                norm_coords = []
                for pt in coords:
                    norm_x = max(0.0, min(1.0, pt[0] / self.img_size))
                    norm_y = max(0.0, min(1.0, pt[1] / self.img_size))
                    norm_coords.extend([f"{norm_x:.6f}", f"{norm_y:.6f}"])
                
                if len(norm_coords) >= 6:
                    yolo_polygons.append("0 " + " ".join(norm_coords))

            with open(lbl_path, "w") as f:
                if yolo_polygons:
                    f.write("\n".join(yolo_polygons) + "\n")

    def _generate_yaml(self) -> None:
        """Generates the portable relative data.yaml file."""
        yaml_path = os.path.join(self.yolo_out_dir, "hubmap_yolo.yaml")
        yaml_data = {
            "path": "data/processed/yolo_dataset_fullfit",
            "train": "train/images",
            "val": "train/images",  # Dummy pointer. We will disable validation in train.py
            "names": {0: "blood_vessel"},
        }
        with open(yaml_path, "w") as f:
            yaml.dump(yaml_data, f, sort_keys=False)
        print(f"\n[SUCCESS] Clean relative config written to {yaml_path}")

if __name__ == "__main__":
    print("\n[INFO] Initializing Full Fit Data Engine...")
    engine = YOLODataEngineFullFit()
    engine.calculate_telemetry()
    engine.build_full_fit_directory()
    print("\n[SUCCESS] Full Fit dataset ready for YOLO Blind Flight.")