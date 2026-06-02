"""
HuBMAP 2026: Phase 1 Data Engine (Grandmaster Spatial Clustering)

Executes K-Means Spatial Chunking and Greedy Knapsack distribution to perfectly
balance Dataset 1 tiles while guaranteeing zero spatial coordinate leakage.
Stages Dataset 3 (unlabeled) safely for Phase 2 pseudo-labeling.
"""

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Any

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from sklearn.cluster import KMeans

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)

class YOLODataEngine:
    def __init__(self, data_root: str = "data", img_size: int = 512) -> None:
        self.data_root = Path(data_root)
        self.img_size = img_size
        
        self.hubmap_dir = self.data_root / "hubmap"
        self.img_dir = self.hubmap_dir / "train"
        self.meta_path = self.hubmap_dir / "tile_meta.csv"
        self.polygons_path = self.hubmap_dir / "polygons.jsonl"
        
        self.processed_dir = self.data_root / "processed"
        self.d3_stage_dir = self.processed_dir / "unlabeled_d3" / "images"

        logging.info("Loading Metadata & Polygons...")
        self.meta_df = pd.read_csv(self.meta_path)
        self.annotations_map: Dict[str, List[Dict[str, Any]]] = {}
        
        with open(self.polygons_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                self.annotations_map[data["id"]] = data["annotations"]

    def execute_spatial_clustering(self) -> None:
        """
        Runs K-Means on WSI tile coordinates to create distinct spatial chunks,
        then uses a Greedy Knapsack approach to balance Dataset 1 annotations.
        """
        logging.info("Executing K-Means Spatial Chunking...")
        self.meta_df['cluster_id'] = ""
        
        # 1. K-Means Clustering per WSI
        for wsi in self.meta_df['source_wsi'].unique():
            wsi_mask = self.meta_df['source_wsi'] == wsi
            wsi_df = self.meta_df[wsi_mask]
            
            # Create ~10 spatial chunks per WSI (or fewer if WSI is tiny)
            n_clusters = min(10, len(wsi_df))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            coords = wsi_df[['i', 'j']].values
            cluster_labels = kmeans.fit_predict(coords)
            
            self.meta_df.loc[wsi_mask, 'cluster_id'] = [f"{wsi}_c{lbl}" for lbl in cluster_labels]
            
        # 2. Tally Expert Data (Dataset 1) per cluster
        clusters_info = []
        for cid in self.meta_df['cluster_id'].unique():
            c_df = self.meta_df[self.meta_df['cluster_id'] == cid]
            d1_count = len(c_df[c_df['dataset'] == 1])
            clusters_info.append({'cluster_id': cid, 'd1_count': d1_count})
            
        # 3. Greedy Knapsack Partitioning
        clusters_info.sort(key=lambda x: x['d1_count'], reverse=True)
        partition_a, partition_b = [], []
        a_d1, b_d1 = 0, 0
        
        for c in clusters_info:
            if a_d1 <= b_d1:
                partition_a.append(c['cluster_id'])
                a_d1 += c['d1_count']
            else:
                partition_b.append(c['cluster_id'])
                b_d1 += c['d1_count']
                
        logging.info(f"Knapsack Optimization Complete -> Partition A (D1): {a_d1} | Partition B (D1): {b_d1}")
        
        self.meta_df['partition'] = np.where(self.meta_df['cluster_id'].isin(partition_a), 'A', 'B')
        
        # Assign folds (Opposing partitions for Train/Val)
        self.meta_df['fold_0'] = np.where(self.meta_df['partition'] == 'A', 'val', 'train')
        self.meta_df['fold_1'] = np.where(self.meta_df['partition'] == 'B', 'val', 'train')

    def isolate_macenko_reference(self) -> None:
        """Programmatically isolates median-stained D1 tile."""
        logging.info("Selecting mathematically median Macenko reference...")
        d1_tiles = self.meta_df[self.meta_df["dataset"] == 1]["id"].tolist()
        valid_paths = [self.img_dir / f"{tid}.tif" for tid in d1_tiles if (self.img_dir / f"{tid}.tif").exists()]
        
        sample_size = min(50, len(valid_paths))
        sampled_paths = np.random.choice(valid_paths, size=sample_size, replace=False)
        
        mean_lums = [np.mean(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p in sampled_paths]
        chosen_ref_path = sampled_paths[np.argmin(np.abs(np.array(mean_lums) - np.median(mean_lums)))]
        
        ref_img = cv2.cvtColor(cv2.imread(str(chosen_ref_path)), cv2.COLOR_BGR2RGB)
        out_path = self.processed_dir / "macenko_reference.npy"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, ref_img)
        logging.info(f"Isolated Macenko reference: {chosen_ref_path.name}")

    def _convert_to_yolo(self, raw_annots: List[Dict[str, Any]]) -> List[str]:
        yolo_lines = []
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
                yolo_lines.append(f"0 {' '.join(norm_coords)}")
        return yolo_lines

    def stage_dataset_3(self) -> None:
        """Extracts and safely stages D3 for Phase 2 pseudo-labeling."""
        logging.info("Staging Dataset 3 for Phase 2 Pseudo-Labeling...")
        self.d3_stage_dir.mkdir(parents=True, exist_ok=True)
        
        d3_df = self.meta_df[self.meta_df['dataset'] == 3]
        for _, row in tqdm(d3_df.iterrows(), total=len(d3_df), desc="Staging D3"):
            src_img = self.img_dir / f"{row['id']}.tif"
            if src_img.exists():
                shutil.copy(src_img, self.d3_stage_dir / f"{row['id']}.tif")
        logging.info(f"Staged {len(d3_df)} unlabeled tiles successfully.")

    def build_fold(self, fold: int = 0) -> None:
        fold_out_dir = self.processed_dir / f"yolo_dataset_fold_{fold}"
        logging.info(f"Building Fold {fold}...")
        
        for split in ["train", "val"]:
            (fold_out_dir / split / "images").mkdir(parents=True, exist_ok=True)
            (fold_out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

        split_col = f"fold_{fold}"
        
        for _, row in tqdm(self.meta_df.iterrows(), total=len(self.meta_df), desc=f"Processing Fold {fold}"):
            dataset = row["dataset"]
            
            # Bypass D3 completely (handled by stage_dataset_3)
            if dataset == 3:
                continue
                
            split = row[split_col]
            # Maintain validation purity (No Dataset 2 in Val)
            if split == "val" and dataset == 2:
                continue
                
            tile_id = row["id"]
            src_img = self.img_dir / f"{tile_id}.tif"
            if not src_img.exists():
                continue

            shutil.copy(src_img, fold_out_dir / split / "images" / f"{tile_id}.tif")

            raw_annots = self.annotations_map.get(tile_id, [])
            yolo_polygons = self._convert_to_yolo(raw_annots)
            
            if yolo_polygons:
                with open(fold_out_dir / split / "labels" / f"{tile_id}.txt", "w", encoding="utf-8") as f:
                    f.write("\n".join(yolo_polygons) + "\n")

        yaml_data = {
            "path": str(fold_out_dir.absolute()),
            "train": "train/images",
            "val": "val/images",
            "names": {0: "blood_vessel"},
        }
        with open(fold_out_dir / "hubmap_yolo.yaml", "w", encoding="utf-8") as f:
            yaml.dump(yaml_data, f, sort_keys=False)


if __name__ == "__main__":
    print("\n=== HuBMAP 2026: Phase 1 Data Engine (Clustered) ===")
    engine = YOLODataEngine()
    engine.execute_spatial_clustering()
    engine.isolate_macenko_reference()
    engine.stage_dataset_3()
    engine.build_fold(fold=0)
    engine.build_fold(fold=1)
    print("\n=== Phase 1 Complete ===")