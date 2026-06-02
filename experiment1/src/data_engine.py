"""
HuBMAP YOLO26 Data Engine.

Executes StratifiedGroupKFold, Hard Negative Mining, and YOLO Polygon Normalization.
Ensures WSI-grouped splits to prevent data leakage across tiles.
"""

import json
import os
import shutil
from typing import Dict, List

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm


class YOLODataEngine:
    """Handles the transformation of Kaggle JSONL annotations into YOLO format."""

    def __init__(self, data_root: str = "data", img_size: int = 512) -> None:
        self.data_root = data_root
        self.img_size = img_size
        self.hubmap_dir = os.path.join(data_root, "hubmap")
        self.tile_meta_path = os.path.join(self.hubmap_dir, "tile_meta.csv")
        self.polygons_path = os.path.join(self.hubmap_dir, "polygons.jsonl")
        self.yolo_out_dir = os.path.join(data_root, "processed", "yolo_dataset")
        self.max_empty_ratio = 0.20

        print("[INFO] Loading Metadata & Polygons...")
        self.meta_df = pd.read_csv(self.tile_meta_path)
        self.annotations_map: Dict[str, List[Dict]] = {}
        
        with open(self.polygons_path, "r") as f:
            for line in f:
                data = json.loads(line)
                self.annotations_map[data["id"]] = data["annotations"]

    def calculate_telemetry(self) -> None:
        """Calculates density tiers for stratified splitting."""
        density_tiers = []
        instance_counts = []

        for _, row in self.meta_df.iterrows():
            tile_id = row["id"]
            raw_annots = self.annotations_map.get(tile_id, [])
            
            # Count only blood_vessel for binary segmentation
            vessels = [a for a in raw_annots if a["type"] == "blood_vessel"]
            count = len(vessels)
            instance_counts.append(count)

            if count == 0:
                density_tiers.append("Zero")
            elif count < 30:
                density_tiers.append("Low")
            else:
                density_tiers.append("High")

        self.meta_df["instance_count"] = instance_counts
        self.meta_df["density_tier"] = density_tiers

    def generate_compound_split(self, n_splits: int = 4) -> None:
        """Generates leak-free WSI-grouped stratified splits with balance verification."""
        print("[INFO] Optimizing Stratified GroupKFold Distribution...")
        
        best_score = float("inf")
        best_metadata = None
        target_high_density_min = 3  # Force every fold to get a fair share of dense tiles
        
        # Iteratively search for a well-balanced seed configuration
        for seed in range(1000):
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            temp_df = self.meta_df.copy()
            temp_df["fold"] = -1

            split_gen = sgkf.split(
                X=temp_df,
                y=temp_df["density_tier"],
                groups=temp_df["source_wsi"],
            )
            
            for fold, (_, val_idx) in enumerate(split_gen):
                temp_df.loc[val_idx, "fold"] = fold

            # Distribution Telemetry Analysis
            counts = temp_df.groupby(["fold", "density_tier"]).size().unstack(fill_value=0)
            
            # If a fold is completely missing the 'High' tier, we skip it if possible
            if "High" not in counts.columns or len(counts) < n_splits:
                # Save it as an absolute last resort if we never find a split with 'High' in all folds
                if best_metadata is None:
                    best_metadata = temp_df.copy()
                continue
                
            min_high = counts["High"].min()
            max_high = counts["High"].max()
            high_variance = max_high - min_high
            
            # ALWAYS track the most balanced distribution we've seen so far
            if high_variance < best_score:
                best_score = high_variance
                best_metadata = temp_df.copy()
            
            # Early stopping condition: we found our perfect threshold
            if min_high >= target_high_density_min:
                print(f"  > Found optimized split configuration at seed {seed}")
                break
        else:
            print(f"[WARNING] Perfect distribution constraint not met. Using best available (variance: {best_score}).")

        # Failsafe check
        if best_metadata is None:
            raise RuntimeError("Could not generate any valid fold split.")
            
        self.meta_df = best_metadata

        # Save the tracking artifact for verification scripts
        processed_dir = os.path.join(self.data_root, "processed")
        os.makedirs(processed_dir, exist_ok=True)
        self.meta_df.to_csv(
            os.path.join(processed_dir, "hubmap_compound_split.csv"), index=False
        )
            
    def build_yolo_directories(self, target_fold: int = 0) -> None:
        """Builds strict WSI-isolated directories, enforcing Dataset 1 Validation Purity."""
        print(f"\n[INFO] Building Strict WSI-Isolated Fold {target_fold}...")
        
        for split in ["train", "val"]:
            os.makedirs(os.path.join(self.yolo_out_dir, split, "images"), exist_ok=True)
            os.makedirs(os.path.join(self.yolo_out_dir, split, "labels"), exist_ok=True)

        # 1. Strict WSI Holdout Logic
        if target_fold == 0:
            val_wsi = 1
            train_wsis = [2, 3, 4]
        elif target_fold == 1:
            val_wsi = 2
            train_wsis = [1, 3, 4]
        else:
            raise ValueError("Only folds 0 and 1 are supported for this Grandmaster architecture.")
            
        # 2. Validation Purity: ONLY Dataset 1 from the Validation WSI
        val_df = self.meta_df[(self.meta_df['source_wsi'] == val_wsi) & (self.meta_df['dataset'] == 1)].copy()
        
        # 3. Train Set: Dataset 1 & 2 from the Train WSIs. 
        # The Validation WSI's Dataset 2 tiles are EXCLUDED entirely to prevent color leakage.
        train_df = self.meta_df[self.meta_df['source_wsi'].isin(train_wsis) & self.meta_df['dataset'].isin([1, 2])].copy()

        # 4. Hard Negative Mining (Keep 20% empty background tiles)
        empty_tiles = train_df[train_df["instance_count"] == 0]
        pos_tiles = train_df[train_df["instance_count"] > 0]
        
        allowed_empties = int(
            (len(pos_tiles) * self.max_empty_ratio) / (1 - self.max_empty_ratio)
        )
        
        if len(empty_tiles) > allowed_empties:
            empty_tiles = empty_tiles.sample(n=allowed_empties, random_state=42)
            
        train_df = pd.concat([pos_tiles, empty_tiles]).sample(frac=1, random_state=42)

        # Execute processing
        print(f"  > Training on {len(train_df)} tiles (WSI {train_wsis})")
        print(f"  > Validating on {len(val_df)} purely expert tiles (WSI {val_wsi})")
        
        self._process_subset(train_df, "train")
        self._process_subset(val_df, "val")
        self._generate_yaml()

    def _process_subset(self, df: pd.DataFrame, split_name: str) -> None:
        """Normalizes polygons and migrates files."""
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
        """Generates the Ultralytics data.yaml file."""
        yaml_path = os.path.join(self.yolo_out_dir, "hubmap_yolo.yaml")
        yaml_data = {
            "path": os.path.abspath(self.yolo_out_dir),
            "train": "train/images",
            "val": "val/images",
            "names": {0: "blood_vessel"},
        }
        with open(yaml_path, "w") as f:
            yaml.dump(yaml_data, f, sort_keys=False)
        print(f"\n[SUCCESS] YOLO config written to {yaml_path}")


if __name__ == "__main__":
    print("\n[INFO] Initializing 2-Fold Grandmaster WSI-Holdout Pipeline...")
    engine = YOLODataEngine()
    
    # Required to calculate 'instance_count' for Hard Negative Mining
    engine.calculate_telemetry()
    
    # Store the base path before appending fold suffixes
    base_out_dir = engine.yolo_out_dir
    
    # Execute the Strict 2-Fold WSI Holdout
    for fold in range(2):
        engine.yolo_out_dir = f"{base_out_dir}_fold_{fold}"
        engine.build_yolo_directories(target_fold=fold)
        
    print("\n[SUCCESS] All Purified Folds Generated. Ready for YOLO Training.")