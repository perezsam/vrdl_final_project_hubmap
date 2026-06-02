"""HuBMAP to COCO Converter with Hard Negative Mining & Strict Int Mapping.
"""

import os
import json
import pandas as pd
from tqdm import tqdm

MAX_EMPTY_TILE_RATIO = 0.20  

class HuBMAPtoCOCO:
    def __init__(self, data_root="data"):
        self.data_root = data_root
        self.split_csv = os.path.join(data_root, "processed", "hubmap_compound_split.csv")
        self.polygons_path = os.path.join(data_root, "hubmap", "polygons.jsonl")
        self.output_dir = os.path.join(data_root, "processed", "coco_folds")
        
        os.makedirs(self.output_dir, exist_ok=True)
        self.categories = [{"id": 1, "name": "blood_vessel", "supercategory": "anatomy"}]
        
        # --- THE PATCH: Strict Integer Mapping ---
        self.img_id_map = {}
        self.current_int_id = 1
        
        print("Loading polygon annotations into memory...")
        self.annotations_map = {}
        with open(self.polygons_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                self.annotations_map[data['id']] = data['annotations']

    def _get_int_id(self, hash_id):
        """Forces Kaggle string IDs into COCO-compliant integers."""
        if hash_id not in self.img_id_map:
            self.img_id_map[hash_id] = self.current_int_id
            self.current_int_id += 1
        return self.img_id_map[hash_id]

    def generate_folds(self, n_splits=4):
        df = pd.read_csv(self.split_csv)
        
        for fold in range(n_splits):
            print(f"\n--- Generating COCO format for Fold {fold} ---")
            train_df = df[df['fold'] != fold].copy()
            val_df = df[df['fold'] == fold].copy()
            
            train_df = self._apply_hard_negative_mining(train_df)
            
            self._build_coco_json(train_df, fold, is_train=True)
            self._build_coco_json(val_df, fold, is_train=False)
            
        # Save the map in case we need to reverse-lookup for Kaggle submission later
        with open(os.path.join(self.output_dir, "kaggle_id_map.json"), 'w') as f:
            json.dump(self.img_id_map, f)

    def _apply_hard_negative_mining(self, df):
        empty_tiles = df[df['instance_count'] == 0]
        positive_tiles = df[df['instance_count'] > 0]
        num_positives = len(positive_tiles)
        allowed_empties = int((num_positives * MAX_EMPTY_TILE_RATIO) / (1 - MAX_EMPTY_TILE_RATIO))
        
        if len(empty_tiles) > allowed_empties:
            empty_tiles = empty_tiles.sample(n=allowed_empties, random_state=42)
            
        return pd.concat([positive_tiles, empty_tiles]).sample(frac=1, random_state=42)

    def _build_coco_json(self, df, fold, is_train):
        images = []
        annotations = []
        annot_id = 1
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {'Train' if is_train else 'Val'}"):
            tile_id = row['id']
            int_tile_id = self._get_int_id(tile_id) # Patched ID
            
            images.append({
                "id": int_tile_id, 
                "file_name": f"{tile_id}.tif",
                "width": 512,
                "height": 512
            })
            
            raw_annots = self.annotations_map.get(tile_id, [])
            for annot in raw_annots:
                if annot['type'] != 'blood_vessel':
                    continue
                    
                coords = annot['coordinates'][0]
                segmentation = [coord for pt in coords for coord in pt]
                
                xs = [pt[0] for pt in coords]
                ys = [pt[1] for pt in coords]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                width = max_x - min_x
                height = max_y - min_y
                area = width * height
                
                annotations.append({
                    "id": annot_id,
                    "image_id": int_tile_id, # Patched Reference
                    "category_id": 1,
                    "segmentation": [segmentation],
                    "bbox": [min_x, min_y, width, height],
                    "area": area,
                    "iscrowd": 0
                })
                annot_id += 1
                
        coco_format = {
            "images": images,
            "annotations": annotations,
            "categories": self.categories
        }
        
        split_type = "train" if is_train else "val"
        out_file = os.path.join(self.output_dir, f"fold_{fold}_{split_type}.json")
        with open(out_file, 'w') as f:
            json.dump(coco_format, f)

if __name__ == "__main__":
    converter = HuBMAPtoCOCO()
    converter.generate_folds(n_splits=4)