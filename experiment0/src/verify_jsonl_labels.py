"""Telemetry script to verify category distribution across folds."""
import os
import json
import pandas as pd

split_csv = "data/processed/hubmap_compound_split.csv"
polygons_path = "data/hubmap/polygons.jsonl"

print("="*50)
print("FOLDS LABEL DISTRIBUTION SURVEY")
print("="*50)

# Load annotations map to see what is inside
annotations_map = {}
with open(polygons_path, 'r') as f:
    for line in f:
        data = json.loads(line)
        annotations_map[data['id']] = data['annotations']

df = pd.read_csv(split_csv)

for fold in sorted(df['fold'].unique()):
    val_tiles = df[df['fold'] == fold]['id'].tolist()
    
    label_counts = {}
    for tile_id in val_tiles:
        annots = annotations_map.get(tile_id, [])
        for a in annots:
            l_type = a['type']
            label_counts[l_type] = label_counts.get(l_type, 0) + 1
            
    print(f"Fold {fold} Validation Split Labels found: {label_counts}")