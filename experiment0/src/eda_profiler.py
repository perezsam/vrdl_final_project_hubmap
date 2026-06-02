"""HuBMAP Vasculature - Deep EDA, Visual Profiling, and Split Engine."""

import os
import cv2
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
# Add this to your imports at the top:
from sklearn.model_selection import StratifiedGroupKFold


class HuBMAPDataProfiler:
    def __init__(self, data_root: str = "data"):
        self.data_root = data_root
        self.hubmap_dir = os.path.join(data_root, "hubmap")
        
        self.train_img_dir = os.path.join(self.hubmap_dir, "train")
        self.tile_meta_path = os.path.join(self.hubmap_dir, "tile_meta.csv")
        self.polygons_path = os.path.join(self.hubmap_dir, "polygons.jsonl")
        
        self.stats = []
        self.bboxes = []
        
        # Load polygons into memory mapped by tile ID
        print("Loading polygon annotations into memory...")
        self.annotations_map = {}
        with open(self.polygons_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                self.annotations_map[data['id']] = data['annotations']

    def extract_tile_metrics(self) -> None:
        print(f"Reading metadata from: {self.tile_meta_path}")
        df = pd.read_csv(self.tile_meta_path)
        
        for _, row in df.iterrows():
            tile_id = row['id']
            img_path = os.path.join(self.train_img_dir, f"{tile_id}.tif")
            if not os.path.exists(img_path):
                continue

            img = cv2.imread(img_path)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mean_val, std_val = cv2.meanStdDev(hsv)

            # Retrieve actual annotations
            raw_annots = self.annotations_map.get(tile_id, [])
            instances = self._parse_annotations(raw_annots)
            num_instances = len(instances)

            # Blueprint Density Tiers
            if num_instances == 0:
                density_tier = "Zero"
            elif num_instances < 30:
                density_tier = "Low"
            else:
                density_tier = "High"

            self.stats.append({
                'id': tile_id,
                'source_wsi': row['source_wsi'],
                'h_mean': mean_val[0][0],
                's_mean': mean_val[1][0],
                'v_mean': mean_val[2][0],
                'contrast_std': std_val[2][0],
                'instance_count': num_instances,
                'density_tier': density_tier
            })

            for inst in instances:
                self.bboxes.append(inst)

        self.stats_df = pd.DataFrame(self.stats)
        self.bbox_df = pd.DataFrame(self.bboxes)

    def _parse_annotations(self, raw_annots: list) -> list:
        """Converts Kaggle JSONL polygon coordinates into bounding boxes."""
        parsed = []
        for annot in raw_annots:
            label = annot['type']
            # Coordinates are lists of [coords], usually [0] is the main outer polygon
            coords = np.array(annot['coordinates'][0]) 
            
            # Extract bounding box from polygon extremes
            min_x, min_y = coords.min(axis=0)
            max_x, max_y = coords.max(axis=0)
            w = max_x - min_x
            h = max_y - min_y
            
            area = w * h
            if area > 0:
                parsed.append({
                    'class': label,
                    'w': w,
                    'h': h,
                    'area': area,
                    'log_area': np.log1p(area),
                    'aspect_ratio': max(w / h, h / w)
                })
        return parsed

    def cluster_stains(self, n_clusters: int = 3) -> None:
        features = self.stats_df[['h_mean', 's_mean', 'v_mean', 'contrast_std']]
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.stats_df['stain_cluster'] = kmeans.fit_predict(features)

    def generate_visual_reports(self) -> None:
        """Generates the visual EDA artifacts required by the blueprint."""
        reports_dir = os.path.join(self.data_root, "processed", "reports")
        os.makedirs(reports_dir, exist_ok=True)
        print(f"Generating visual reports in: {reports_dir}")

        # 1. Bounding Box Area Distribution (Log Scale)
        plt.figure(figsize=(10, 6))
        sns.histplot(data=self.bbox_df, x='log_area', hue='class', element='step', common_norm=False)
        plt.title('Bounding Box Area Distribution (Log Scale)')
        plt.xlabel('Log Area')
        plt.ylabel('Count')
        plt.savefig(os.path.join(reports_dir, 'bbox_area_distribution.png'))
        plt.close()

        # 2. Instance Density Histogram
        plt.figure(figsize=(10, 6))
        sns.histplot(data=self.stats_df, x='instance_count', bins=50)
        plt.title('Instances Per Tile (Density Gradient)')
        plt.xlabel('Number of Vessels/Glomeruli')
        plt.ylabel('Number of Tiles')
        plt.savefig(os.path.join(reports_dir, 'density_distribution.png'))
        plt.close()

    def calculate_anchor_scales(self) -> None:
        vessels = self.bbox_df[self.bbox_df['class'] == 'blood_vessel']
        p5 = np.percentile(vessels['w'], 5)
        p95 = np.percentile(vessels['w'], 95)
        
        print("\n" + "=" * 40)
        print("   ANCHOR OPTIMIZATION FOUNDATION")
        print("=" * 40)
        print(f"5th Percentile Width:  {p5:.2f} px")
        print(f"95th Percentile Width: {p95:.2f} px")
        print("=" * 40 + "\n")

    
    # Replace the existing generate_compound_split function:
    def generate_compound_split(self, n_splits: int = 4) -> None:
        print("\n[INFO] Executing Stratified GroupKFold (SOTA Blueprint)...")
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        self.stats_df['fold'] = -1

        # We stratify by 'density_tier' while grouping by 'source_wsi' to prevent leakage
        split_gen = sgkf.split(
            X=self.stats_df, 
            y=self.stats_df['density_tier'], 
            groups=self.stats_df['source_wsi']
        )
        
        for fold, (_, val_idx) in enumerate(split_gen):
            self.stats_df.loc[val_idx, 'fold'] = fold

        processed_dir = os.path.join(self.data_root, "processed")
        os.makedirs(processed_dir, exist_ok=True)
        self.stats_df.to_csv(os.path.join(processed_dir, "hubmap_compound_split.csv"), index=False)
        print("[INFO] Stratified Split Generated Successfully.")


if __name__ == "__main__":
    profiler = HuBMAPDataProfiler(data_root="data")
    profiler.extract_tile_metrics()
    profiler.cluster_stains(n_clusters=3)
    profiler.generate_visual_reports()
    profiler.calculate_anchor_scales()
    profiler.generate_compound_split(n_splits=4)