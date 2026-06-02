"""HuBMAP 2026: Cascade Mask R-CNN + Swin-Small (Fold 0)
Configured for RTX A4000 (16GB VRAM) via Gradient Accumulation.
"""
# Add this at the absolute top of configs/cascade_swin_s.py
custom_imports = dict(
    imports=['train'],  # Forcefully loads train.py to trigger @TRANSFORMS.register_module()
    allow_failed_imports=False
)

_base_ = [
    'mmdet::_base_/models/cascade-mask-rcnn_r50_fpn.py',
    'mmdet::_base_/default_runtime.py'
]

# --- THE FIX: Pre-train the Cascade Heads ---
load_from = 'https://download.openmmlab.com/mmdetection/v2.0/cascade_rcnn/cascade_mask_rcnn_r50_fpn_1x_coco/cascade_mask_rcnn_r50_fpn_1x_coco_20200203-9d4dcb24.pth'


# --- 1. ARCHITECTURE & BACKBONE ---
pretrained = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_small_patch4_window7_224.pth'

model = dict(
    backbone=dict(
        _delete_=True,
        type='SwinTransformer',
        embed_dims=96,
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.3, 
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        with_cp=True,       # Gradient Checkpointing: Mandatory for 16GB VRAM
        convert_weights=True,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)),
    
    neck=dict(in_channels=[96, 192, 384, 768]),
    
    # --- 2. THE RPN & ANCHOR REDESIGN (FROM EDA) ---
    # EDA found widths from 11.00px to 85.00px.
    # Base strides (4,8,16,32,64) combined with scales [2, 4, 8] perfectly brackets this.
    rpn_head=dict(
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[2, 4, 8], 
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64])),

    # --- 3. CASCADE HEADS (BINARY CLASS + TUNED GIOU) ---
    # Blueprint: "num_classes=1 (blood_vessel only), GIoU weight backed down to 5.0"
    roi_head=dict(
        bbox_head=[
            dict(type='Shared2FCBBoxHead', num_classes=1, 
                 reg_decoded_bbox=True, loss_bbox=dict(type='GIoULoss', loss_weight=5.0)),
            dict(type='Shared2FCBBoxHead', num_classes=1, 
                 reg_decoded_bbox=True, loss_bbox=dict(type='GIoULoss', loss_weight=5.0)),
            dict(type='Shared2FCBBoxHead', num_classes=1, 
                 reg_decoded_bbox=True, loss_bbox=dict(type='GIoULoss', loss_weight=5.0))
        ],
        mask_head=dict(num_classes=1)
    ),
    
    # --- 4. HARDWARE-SAFE DENSITY CAPS ---
    # Blueprint limits to prevent NMS out-of-memory crashes on dense tiles
    train_cfg=dict(
        rpn=dict(
            nms_pre=3000,      
            max_per_img=2000,  
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        rcnn=[
            dict(assigner=dict(type='MaxIoUAssigner', pos_iou_thr=0.5, neg_iou_thr=0.5, min_pos_iou=0.5, match_low_quality=False, ignore_iof_thr=-1), sampler=dict(type='RandomSampler', num=512, pos_fraction=0.25, neg_pos_ub=-1, add_gt_as_proposals=True), mask_size=28, pos_weight=-1, debug=False),
            dict(assigner=dict(type='MaxIoUAssigner', pos_iou_thr=0.6, neg_iou_thr=0.6, min_pos_iou=0.6, match_low_quality=False, ignore_iof_thr=-1), sampler=dict(type='RandomSampler', num=512, pos_fraction=0.25, neg_pos_ub=-1, add_gt_as_proposals=True), mask_size=28, pos_weight=-1, debug=False),
            dict(assigner=dict(type='MaxIoUAssigner', pos_iou_thr=0.7, neg_iou_thr=0.7, min_pos_iou=0.7, match_low_quality=False, ignore_iof_thr=-1), sampler=dict(type='RandomSampler', num=512, pos_fraction=0.25, neg_pos_ub=-1, add_gt_as_proposals=True), mask_size=28, pos_weight=-1, debug=False)
        ]
    ),
    test_cfg=dict(
        rpn=dict(
            nms_pre=2000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        rcnn=dict(
            score_thr=0.05, # Blueprint: Lower pre-NMS threshold for TTA merge    
            max_per_img=800))  
)

# --- 5. DATA PIPELINE & AUGMENTATION ---
dataset_type = 'CocoDataset'
data_root = 'data/'
metainfo = {
    'classes': ('blood_vessel',),
    'palette': [(220, 20, 60)]
}

# Surgical Augmentations for PAS Stain
train_pipeline = [
    dict(type='LoadTiffFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    # dict(type='RandomResize', scale=[(512, 512)], keep_ratio=True),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5, direction=['horizontal', 'vertical', 'diagonal']),
    dict(type='PhotoMetricDistortion', 
         brightness_delta=15, contrast_range=(0.85, 1.15), 
         saturation_range=(0.8, 1.2), hue_delta=10), # Tight bounds for PAS stain
    dict(type='Pad', size_divisor=32),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadTiffFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    dict(type='Pad', size_divisor=32),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    dataset=dict(
        type=dataset_type, 
        data_root=data_root, 
        ann_file='processed/coco_folds/fold_0_train.json', # <-- Changed to fold_1
        data_prefix=dict(img='hubmap/train/'), 
        metainfo=metainfo, 
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1, 
    num_workers=2,
    dataset=dict(
        type=dataset_type, 
        data_root=data_root, 
        ann_file='processed/coco_folds/fold_0_val.json', # <-- Changed to fold_1
        data_prefix=dict(img='hubmap/train/'), 
        metainfo=metainfo, 
        pipeline=test_pipeline))

test_dataloader = val_dataloader
val_evaluator = dict(
    type='CocoMetric', 
    ann_file=data_root + 'processed/coco_folds/fold_0_val.json', # <-- Changed to fold_1
    metric=['bbox', 'segm'])

test_evaluator = val_evaluator

# --- 6. OPTIMIZATION SCHEDULER ---
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.05), 
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1, decay_mult=1.0)}),
    accumulative_counts=4) # Simulates batch_size=4 to maintain stable gradients

# param_scheduler = [
#     dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
#     dict(type='CosineAnnealingLR', T_max=12, eta_min=1e-6, begin=0, end=12, by_epoch=True)
# ]

# Compressed to 50 Epochs to prevent overfitting on clean data
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', T_max=50, eta_min=1e-6, begin=0, end=50, by_epoch=True)
]

# train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=12, val_interval=1)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=50, val_interval=5)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2, save_best='coco/segm_mAP_50'))

# --- 7. TELEMETRY & LOGGING ---
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50), # Prints to terminal every 50 steps
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2, save_best='coco/segm_mAP_50'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))

vis_backends = [
    dict(type='LocalVisBackend'),       # Saves standard JSON logs for plotting
    dict(type='TensorboardVisBackend')  # Generates Tensorboard event files
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')