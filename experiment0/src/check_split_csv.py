"""Check how many annotations and tiles are assigned to each fold."""
import pandas as pd

split_csv = "data/processed/hubmap_compound_split.csv"

print("="*50)
print("COMPOUND SPLIT CSV TELEMETRY")
print("="*50)

df = pd.read_csv(split_csv)
print(f"Total tiles in CSV: {len(df)}")
print(f"Available columns: {list(df.columns)}")

print("\n--- Summary Per Fold ---")
fold_summary = df.groupby('fold').agg(
    total_tiles=('id', 'count'),
    total_instances=('instance_count', 'sum'),
    zero_instance_tiles=('instance_count', lambda x: (x == 0).sum())
).reset_index()

print(fold_summary)