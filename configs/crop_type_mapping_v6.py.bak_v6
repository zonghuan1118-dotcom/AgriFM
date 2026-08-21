custom_imports = dict(
    allow_failed_imports=False, imports=[
        'AgriFM',
        'mmseg.visualization',
    ])
data_list_path = '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/data_lists'
data_path = '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/h5_samples'
default_hooks = dict(
    checkpoint=dict(
        by_epoch=True,
        interval=5,
        max_keep_ckpts=1,
        rule='greater',
        save_best='mFscore',
        type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=True, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'))
default_scope = 'mmseg'
embed_dim = 1024
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
img_size = 256
launcher = 'none'
log_level = 'INFO'
log_processor = dict(by_epoch=True)
mean = dict(S2=[
    248.124725,
    360.986603,
    328.250916,
    548.779419,
    1122.933472,
    1374.783936,
    1403.895874,
    1445.71167,
    834.039185,
    540.444702,
])
model = dict(
    encoders=dict(
        encoders_cfg=dict(
            S2=dict(
                backbone_cfg=dict(
                    attn_drop_rate=0.0,
                    depths=[
                        2,
                        2,
                        18,
                        2,
                    ],
                    downsample_steps=(
                        (
                            2,
                            2,
                            2,
                        ),
                        (
                            2,
                            2,
                            2,
                        ),
                        (
                            2,
                            2,
                            2,
                        ),
                        (
                            2,
                            2,
                            2,
                        ),
                    ),
                    drop_path_rate=0.2,
                    drop_rate=0.0,
                    embed_dim=128,
                    feature_fusion='cat',
                    frozen_stages=-1,
                    mean_frame_down=True,
                    mlp_ratio=4.0,
                    num_heads=[
                        4,
                        8,
                        16,
                        32,
                    ],
                    out_indices=(
                        0,
                        1,
                        2,
                        3,
                    ),
                    patch_norm=False,
                    patch_size=(
                        4,
                        2,
                        2,
                    ),
                    pretrained=None,
                    pretrained2d=False,
                    qk_scale=None,
                    qkv_bias=True,
                    type='SwinTransformer3D',
                    use_checkpoint=False,
                    window_size=(
                        8,
                        7,
                        7,
                    )),
                init_cfg=dict(
                    checkpoint=
                    '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/AgriFM.pth',
                    revise_keys=[
                        (
                            'encoder.',
                            '',
                        ),
                        (
                            'S2_patch_emd',
                            'patch_emd',
                        ),
                    ],
                    type='pretrained'),
                patch_emd_cfg=dict(
                    embed_dim=128,
                    in_chans=10,
                    patch_size=(
                        4,
                        2,
                        2,
                    ),
                    type='SwinPatchEmbed3D'),
                type='PretrainingSwinTransformer3DEncoder')),
        type='MultiModalEncoder'),
    head=dict(
        embed_dim=1024,
        loss_model=dict(type='CropCEloss'),
        num_classes=4,
        type='CropFCNHead'),
    neck=dict(
        embed_dim=1024,
        feature_size=(
            16,
            16,
        ),
        in_feature_key=('S2', ),
        in_fusion_key_list=(
            dict(S2=512),
            dict(S2=256),
            dict(S2=256),
        ),
        out_size=(
            256,
            256,
        ),
        type='MultiFusionNeck'),
    type='MultiUnifiedModel')
num_classes = 4
num_frames = 32
optim_wrapper = dict(
    clip_grad=None,
    loss_scale='dynamic',
    optimizer=dict(lr=6e-05, type='AdamW', weight_decay=0.0005),
    type='AmpOptimWrapper')
optimizer = dict(lr=6e-05, type='AdamW', weight_decay=0.0005)
param_scheduler = [
    dict(begin=0, by_epoch=True, end=5, start_factor=0.01, type='LinearLR'),
    dict(
        begin=5,
        by_epoch=True,
        end=50,
        eta_min=1e-06,
        type='CosineAnnealingLR'),
]
pretrained_weights_path = '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/AgriFM.pth'
resume = True
std = dict(S2=[
    359.243774,
    468.285461,
    473.718048,
    679.76178,
    1358.818359,
    1697.480225,
    1739.311646,
    1775.141846,
    1010.490051,
    700.523499,
])
swin_in_embed_dim = 128
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=8,
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        data_keys=('S2', ),
        data_list_file=
        '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/data_lists/test.txt',
        data_pipelines=[
            dict(
                mean=dict(S2=[
                    248.124725,
                    360.986603,
                    328.250916,
                    548.779419,
                    1122.933472,
                    1374.783936,
                    1403.895874,
                    1445.71167,
                    834.039185,
                    540.444702,
                ]),
                std=dict(S2=[
                    359.243774,
                    468.285461,
                    473.718048,
                    679.76178,
                    1358.818359,
                    1697.480225,
                    1739.311646,
                    1775.141846,
                    1010.490051,
                    700.523499,
                ]),
                type='MapNormalize'),
            dict(
                size=dict(S2=(
                    256,
                    256,
                ), label=(
                    256,
                    256,
                )),
                type='MapResize'),
        ],
        data_toot_path=
        '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/h5_samples',
        label_key='label',
        type='MappingDataset'),
    num_workers=8,
    persistent_workers=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    ignore_index=-1,
    iou_metrics=[
        'mFscore',
        'mIoU',
    ],
    num_classes=4,
    type='CropIoUMetric')
train_cfg = dict(max_epochs=50, type='EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_size=4,
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        data_keys=('S2', ),
        data_list_file=
        '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/data_lists/train.txt',
        data_pipelines=[
            dict(
                mean=dict(S2=[
                    248.124725,
                    360.986603,
                    328.250916,
                    548.779419,
                    1122.933472,
                    1374.783936,
                    1403.895874,
                    1445.71167,
                    834.039185,
                    540.444702,
                ]),
                std=dict(S2=[
                    359.243774,
                    468.285461,
                    473.718048,
                    679.76178,
                    1358.818359,
                    1697.480225,
                    1739.311646,
                    1775.141846,
                    1010.490051,
                    700.523499,
                ]),
                type='MapNormalize'),
            dict(
                size=dict(S2=(
                    256,
                    256,
                ), label=(
                    256,
                    256,
                )),
                type='MapResize'),
        ],
        data_toot_path=
        '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/h5_samples',
        label_key='label',
        type='MappingDataset'),
    num_workers=6,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_pipelines = [
    dict(
        mean=dict(S2=[
            248.124725,
            360.986603,
            328.250916,
            548.779419,
            1122.933472,
            1374.783936,
            1403.895874,
            1445.71167,
            834.039185,
            540.444702,
        ]),
        std=dict(S2=[
            359.243774,
            468.285461,
            473.718048,
            679.76178,
            1358.818359,
            1697.480225,
            1739.311646,
            1775.141846,
            1010.490051,
            700.523499,
        ]),
        type='MapNormalize'),
    dict(size=dict(S2=(
        256,
        256,
    ), label=(
        256,
        256,
    )), type='MapResize'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=4,
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        data_keys=('S2', ),
        data_list_file=
        '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/data_lists/val.txt',
        data_pipelines=[
            dict(
                mean=dict(S2=[
                    248.124725,
                    360.986603,
                    328.250916,
                    548.779419,
                    1122.933472,
                    1374.783936,
                    1403.895874,
                    1445.71167,
                    834.039185,
                    540.444702,
                ]),
                std=dict(S2=[
                    359.243774,
                    468.285461,
                    473.718048,
                    679.76178,
                    1358.818359,
                    1697.480225,
                    1739.311646,
                    1775.141846,
                    1010.490051,
                    700.523499,
                ]),
                type='MapNormalize'),
            dict(
                size=dict(S2=(
                    256,
                    256,
                ), label=(
                    256,
                    256,
                )),
                type='MapResize'),
        ],
        data_toot_path=
        '/data/rs_data/projects/Yproject/projects/AgriFM-main/data/h5_dataset/h5_samples',
        label_key='label',
        type='MappingDataset'),
    num_workers=6,
    persistent_workers=False,
    sampler=dict(shuffle=True, type='DefaultSampler'))
val_evaluator = dict(
    ignore_index=-1,
    iou_metrics=[
        'mFscore',
        'mIoU',
    ],
    num_classes=4,
    type='CropIoUMetric')
valid_pipelines = [
    dict(
        mean=dict(S2=[
            248.124725,
            360.986603,
            328.250916,
            548.779419,
            1122.933472,
            1374.783936,
            1403.895874,
            1445.71167,
            834.039185,
            540.444702,
        ]),
        std=dict(S2=[
            359.243774,
            468.285461,
            473.718048,
            679.76178,
            1358.818359,
            1697.480225,
            1739.311646,
            1775.141846,
            1010.490051,
            700.523499,
        ]),
        type='MapNormalize'),
    dict(size=dict(S2=(
        256,
        256,
    ), label=(
        256,
        256,
    )), type='MapResize'),
]
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend'),
    ])
work_dir = './work_dirs/crop_type_mapping_v5'
