"""
HuBMAP 2026: Intermediate Model Visualizer & Sanity Check
Tests the Swin-Mask R-CNN forward pass, FPN hookups, and loss generation.
"""

import sys
from pathlib import Path

import torch

# Ensure the src directory is in the path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.models.mask_rcnn import build_swin_mask_rcnn


def test_model_architecture():
    print("Initializing Native Swin-Mask R-CNN...")
    # Instantiate the model
    model = build_swin_mask_rcnn(num_classes=4, pretrained=False)
    
    # Move to GPU if available to test CUDA compatibility
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model successfully loaded to {device}!\n")

    # 1. Create a dummy Batch (e.g., Batch Size 2, 3 Channels, 512x512)
    print("Creating dummy tensor data...")
    dummy_images = [torch.rand(3, 512, 512).to(device) for _ in range(2)]

    # 2. Create dummy Targets for the training pass
    dummy_targets = []
    for _ in range(2):
        target = {}
        # Dummy boxes [x1, y1, x2, y2]
        target["boxes"] = torch.tensor([[50.0, 50.0, 150.0, 150.0], 
                                        [200.0, 200.0, 250.0, 250.0]]).to(device)
        # Dummy labels (1=vessel, 2=glomerulus)
        target["labels"] = torch.tensor([2, 1], dtype=torch.int64).to(device)
        # Dummy masks (binary)
        target["masks"] = torch.zeros((2, 512, 512), dtype=torch.uint8).to(device)
        target["masks"][0, 50:150, 50:150] = 1
        target["masks"][1, 200:250, 200:250] = 1
        dummy_targets.append(target)

    # 3. TEST 1: Forward Pass (Training Mode)
    print("TEST 1: Forward Pass (Training Mode) - Checking Loss Generation...")
    model.train()
    loss_dict = model(dummy_images, dummy_targets)
    
    assert isinstance(loss_dict, dict), "Model did not return a loss dictionary!"
    print(f"Success! Loss Dictionary Output:")
    for k, v in loss_dict.items():
        print(f"  - {k}: {v.item():.4f}")
        
    # Check if backprop works
    total_loss = sum(loss for loss in loss_dict.values())
    total_loss.backward()
    print("Backpropagation check passed! Gradients successfully computed.\n")

    # 4. TEST 2: Forward Pass (Eval Mode)
    print("TEST 2: Forward Pass (Inference Mode) - Checking Prediction Output...")
    model.eval()
    with torch.no_grad():
        predictions = model(dummy_images)
        
    assert isinstance(predictions, list) and len(predictions) == 2, "Invalid prediction format!"
    print(f"Success! Prediction Output (Image 1):")
    print(f"  - Boxes Shape: {predictions[0]['boxes'].shape}")
    print(f"  - Labels Shape: {predictions[0]['labels'].shape}")
    print(f"  - Scores Shape: {predictions[0]['scores'].shape}")
    print(f"  - Masks Shape: {predictions[0]['masks'].shape}")
    
    print("\n==================================================")
    print("=== MODEL ARCHITECTURE VERIFICATION COMPLETE ===")
    print("==================================================")

if __name__ == "__main__":
    test_model_architecture()