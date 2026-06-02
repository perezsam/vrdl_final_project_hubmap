"""Surgical telemetry to probe raw annotation dictionary keys."""
import json

polygons_path = "data/hubmap/polygons.jsonl"

print("\n" + "="*50)
print("POLYJSONL DICTIONARY SCHEMA PROBE")
print("="*50)

with open(polygons_path, 'r') as f:
    for i in range(2):
        line = f.readline()
        if not line:
            break
        data = json.loads(line)
        print(f"\n[ENTRY {i}] Raw Top-Level Schema:")
        print(json.dumps(data, indent=2)[:600]) # Print first 600 chars to see key nesting