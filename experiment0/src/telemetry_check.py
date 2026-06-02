"""Pipeline Telemetry & Diagnostics Script."""
import os
import sys
sys.path.append('.')

from pycocotools.coco import COCO

def check_evaluation_data():
    print("\n" + "="*50)
    print(" PYCOCOTOOLS JSON INTEGRITY CHECK")
    print("="*50)
    
    val_json = 'data/processed/coco_folds/fold_0_val.json'
    
    if not os.path.exists(val_json):
        print(f"[FATAL] Validation JSON not found at: {val_json}")
        return
        
    print(f"[INFO] Loading {val_json} into evaluator...")
    try:
        # This is the exact engine MMDetection uses to calculate mAP
        coco = COCO(val_json)
    except Exception as e:
        print(f"[FATAL] pycocotools crashed: {e}")
        return
        
    # Check 1: Categories
    cats = coco.loadCats(coco.getCatIds())
    print(f"\n[DIAGNOSTIC] Categories in JSON: {cats}")
    
    # Check 2: Images
    img_ids = coco.getImgIds()
    print(f"[DIAGNOSTIC] Total Validation Images: {len(img_ids)}")
    
    # Check 3: Ground Truths
    ann_ids = coco.getAnnIds()
    print(f"[DIAGNOSTIC] Total Ground Truth Annotations: {len(ann_ids)}")
    
    if len(ann_ids) == 0:
        print("\n[CRITICAL ERROR DETECTED]")
        print("The JSON file has exactly ZERO annotations.")
        print("When pycocotools evaluates a model but has no ground truths to compare against, it mathematically returns -1.000.")
        print("Root Cause: The GroupKFold split in eda_profiler.py or the filter in coco_converter.py failed and assigned 100% empty tiles to Fold 0.")
        return
        
    # Check 4: Mathematical Integrity (Negative Areas)
    anns = coco.loadAnns(ann_ids)
    bad_areas = [a for a in anns if a.get('area', 0) <= 0]
    
    if len(bad_areas) > 0:
        print(f"\n[WARNING] Found {len(bad_areas)} annotations with area <= 0.")
        print("PyCOCOTools silently deletes boxes with negative or zero areas! This could cause -1.000 scores.")
    else:
        print("\n[PASS] All annotation areas are mathematically valid (> 0).")
        
    print("\n[INFO] Run complete. Awaiting your analysis.")

if __name__ == '__main__':
    check_evaluation_data()