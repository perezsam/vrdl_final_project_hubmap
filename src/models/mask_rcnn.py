"""
HuBMAP 2026: Swin-Base (ImageNet-22K) Mask R-CNN Builder.
100% Native PyTorch (Offline-Safe).
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
# CRITICAL FIX 1: Import Swin-B weights and model
from torchvision.models.swin_transformer import Swin_B_Weights, swin_b
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool


class SwinFPNBackbone(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        # Load native Swin-Base (uses DEFAULT which pulls the best available 22K/1K weights)
        weights = Swin_B_Weights.DEFAULT if pretrained else None
        swin = swin_b(weights=weights)
        self.features = swin.features
        
        self.out_channels = 256
        
        # CRITICAL FIX 2: Swin-B is wider. Channels MUST be [128, 256, 512, 1024]
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[128, 256, 512, 1024],
            out_channels=self.out_channels,
            extra_blocks=LastLevelMaxPool()
        )

    def forward(self, x: torch.Tensor):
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
                
        fpn_features = self.fpn(extracted_features)
        return fpn_features


def build_swin_mask_rcnn(num_classes: int = 4, pretrained: bool = True) -> MaskRCNN:
    backbone = SwinFPNBackbone(pretrained=pretrained)
    
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=tuple([(0.5, 1.0, 2.0) for _ in range(5)])
    )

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

    model = MaskRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=box_roi_pool,
        mask_roi_pool=mask_roi_pool,
        box_detections_per_img=500 
    )
    
    return model