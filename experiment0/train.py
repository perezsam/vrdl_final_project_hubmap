"""HuBMAP 2026: Universal Training Entrypoint.
Includes custom TIFF loaders and OpenCV safety patches.
"""

import os
import argparse
import tifffile
import numpy as np
import cv2
from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.registry import TRANSFORMS
from mmcv.transforms import BaseTransform
import ast

# ====================================================================
# HOTFIX: OpenCV Ultimate Compatibility Patch
# ====================================================================
original_cv2_resize = cv2.resize

def patched_cv2_resize(src, dsize, *args, **kwargs):
    if src is None or not isinstance(src, np.ndarray) or src.size == 0:
        return original_cv2_resize(src, dsize, *args, **kwargs)

    orig_dtype = src.dtype
    supported_dtypes = (np.uint8, np.int8, np.uint16, np.int16, np.float32, np.float64)
    
    if orig_dtype not in supported_dtypes:
        src = src.astype(np.float32)

    if len(src.shape) == 3 and src.shape[2] > 32:
        chunks = []
        for i in range(0, src.shape[2], 32):
            chunk = src[:, :, i:i+32]
            resized = original_cv2_resize(chunk, dsize, *args, **kwargs)
            if len(resized.shape) == 2:
                resized = resized[:, :, np.newaxis]
            chunks.append(resized)
        res = np.concatenate(chunks, axis=-1)
    else:
        res = original_cv2_resize(src, dsize, *args, **kwargs)

    if orig_dtype not in supported_dtypes:
        if orig_dtype == bool:
            res = res > 0.5
        else:
            res = np.round(res).astype(orig_dtype)

    return res

cv2.resize = patched_cv2_resize
# ====================================================================

# DEFENSIVE DATA INGESTION: With Divide-By-Zero Protection
@TRANSFORMS.register_module(force=True)
class LoadTiffFromFile(BaseTransform):
    """Custom transform to load multi-channel TIFFs for HuBMAP."""
    def transform(self, results):
        img = tifffile.imread(results['img_path'])
        
        # Drop 4th channel (Alpha/Extra) if it exists
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
            
        # Normalize to uint8 SAFELY
        if img.dtype != np.uint8:
            min_val = np.min(img)
            max_val = np.max(img)
            if max_val > min_val:
                img = (255 * (img - min_val) / (max_val - min_val)).astype(np.uint8)
            else:
                # If the tile is perfectly blank, safely zero it out to prevent NaN corruption
                img = np.zeros_like(img, dtype=np.uint8)
            
        # MMDetection expects BGR format internally. 
        img = img[:, :, ::-1]
        
        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        return results

def parse_args():
    parser = argparse.ArgumentParser(description='Train a standard segmentor')
    parser.add_argument('--config', required=True, help='train config file path')
    parser.add_argument('--work-dir', required=True, help='the dir to save logs and models')

    # Add support for dynamic config overrides
    parser.add_argument('--cfg-options', nargs='+', help='override config settings (e.g. key=value)')
    return parser.parse_args()

def main():
    args = parse_args()
    print(f"[INFO] Loading configuration from {args.config}")
    cfg = Config.fromfile(args.config)

    # Merge CLI options if provided
    if args.cfg_options is not None:
        for opt in args.cfg_options:
            key, value = opt.split('=', 1)
            # Try to convert string to literal (int/bool/list)
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
            cfg.merge_from_dict({key: value})
            print(f"[INFO] Override: {key} -> {value}")

    cfg.work_dir = args.work_dir
    
    print("[INFO] Initializing MMEngine Runner...")
    runner = Runner.from_cfg(cfg)
    
    print("[INFO] Commencing Training Loop...")
    runner.train()

if __name__ == '__main__':
    main()