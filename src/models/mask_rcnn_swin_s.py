"""
HuBMAP 2026: Swin-Small Mask R-CNN Builder.
100% Native PyTorch (Offline-Safe). Replaces YOLO ProtoNet with FCN Mask Head.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.swin_transformer import Swin_S_Weights
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool


class SwinFPNBackbone(nn.Module):
    """
    Custom Backbone that integrates Swin-Small, permutes dimensions to [B, C, H, W],
    and applies a Feature Pyramid Network (FPN) natively.
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        # 1. Load native Swin-Small
        weights = Swin_S_Weights.DEFAULT if pretrained else None
        swin = torchvision.models.swin_s(weights=weights)
        self.features = swin.features
        
        # MaskRCNN strictly requires the backbone to have an 'out_channels' attribute
        self.out_channels = 256
        
        # 2. Define the FPN to standardize Swin's output channels to 256
        # We add LastLevelMaxPool() to generate a 5th feature map level for large Glomeruli
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[96, 192, 384, 768],
            out_channels=self.out_channels,
            extra_blocks=LastLevelMaxPool()
        )

    def forward(self, x: torch.Tensor):
        # Extract features and permute from [B, H, W, C] to [B, C, H, W]
        extracted_features = OrderedDict()
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 1:
                extracted_features['0'] = x.permute(0, 3, 1, 2).contiguous()
            elif i == 3:
                extracted_features['1'] = x.permute(0, 3, 1, 2).contiguous()
            elif i == 5:
                extracted_features['2'] = x.permute(0, 3, 1, 2).contiguous()
            elif i == 7:
                extracted_features['3'] = x.permute(0, 3, 1, 2).contiguous()
                
        # Pass the permuted features through the FPN
        # This will now output 5 maps: '0', '1', '2', '3', and 'pool'
        fpn_features = self.fpn(extracted_features)
        return fpn_features


def build_swin_mask_rcnn(num_classes: int = 4, pretrained: bool = True) -> MaskRCNN:
    """
    Constructs the Native Swin-Mask R-CNN.
    Classes: 0 (Background), 1 (blood_vessel), 2 (glomerulus), 3 (unsure)
    """
    # 1. Initialize our custom Swin + FPN backbone
    backbone = SwinFPNBackbone(pretrained=pretrained)
    
    # 2. Define Anchor Generator
    # CRITICAL FIX: Exactly 1 tuple per level ensures uniform anchor counts (3 per location)
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=tuple([(0.5, 1.0, 2.0) for _ in range(5)])
    )

    # 3. Define Multi-Scale RoI Align
    # RoI poolers only pull from the high-resolution feature maps ('0', '1', '2', '3')
    box_roi_pool = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0', '1', '2', '3'],
        output_size=7,
        sampling_ratio=2
    )
    
    mask_roi_pool = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0', '1', '2', '3'],
        output_size=14,
        sampling_ratio=2
    )

    # 4. Assemble the Mask R-CNN 
    model = MaskRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=box_roi_pool,
        mask_roi_pool=mask_roi_pool,
        # Allow up to 500 instances per image to prevent truncation in dense capillary fields
        box_detections_per_img=500 
    )
    
    return model