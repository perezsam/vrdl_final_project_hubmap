"""Inspect the exact structure of the raw polygons file."""
import json

polygons_path = "data/hubmap/polygons.jsonl"

print("="*50)
print("RAW POLYGONS.JSONL HEAD PRINT")
print("="*50)

with open(polygons_path, 'r') as f:
    for i in range(3):
        line = f.readline()
        if not line:
            break
        data = json.loads(line)
        print(f"\n--- Entry {i} ---")
        print(f"Keys available: {list(data.keys())}")
        print(f"ID: {data.get('id')}")
        
        annotations = data.get('annotations', [])
        print(f"Number of annotation objects: {len(annotations)}")
        if len(annotations) > 0:
            print(f"First annotation keys: {list(annotations[0].keys())}")
            print(f"First annotation type: {annotations[0].get('type')}")