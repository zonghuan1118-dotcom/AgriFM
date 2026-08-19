# -*- coding: utf-8 -*-
import os
import copy
import argparse
import tqdm
import torch
import numpy as np
from mmseg.registry import MODELS, DATASETS
from mmengine.config import Config
from mmengine.runner import load_checkpoint
import torch.utils.data as data_utils
from skimage import io

def parse_args():
    parser = argparse.ArgumentParser(description='AgriFM inference with class masking')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('result_path', help='directory to save prediction pngs')
    parser.add_argument('--keep-classes', nargs='+', type=int, default=None,
                        help='only these class ids participate, e.g. --keep-classes 0 1 3')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()

    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    dataset_cfg = cfg.test_dataloader.dataset
    dataset = DATASETS.build(dataset_cfg)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, num_workers=4)

    if not os.path.exists(args.result_path):
        os.makedirs(args.result_path)

    load_checkpoint(model, args.checkpoint, strict=True)
    model.eval()
    model.to('cuda')

    keep = sorted(set(args.keep_classes)) if args.keep_classes is not None else None
    if keep is not None:
        print('only these classes participate:', keep)

    for data, label in tqdm.tqdm(dataloader):
        file_path = data.pop('file_name')
        data = model.data_preprocessor(data)
        with torch.no_grad():
            logits = model(data, mode='tensor')   # [B, num_classes, H, W]

        if keep is not None:
            mask = torch.full_like(logits, float('-inf'))
            mask[:, keep] = 0.0
            logits = logits + mask

        for i in range(len(file_path)):
            cls_pred = torch.argmax(logits[i], dim=0).cpu().numpy()
            pred_mask_path = os.path.join(args.result_path, '%s_pred.png' % file_path[i])
            io.imsave(pred_mask_path, cls_pred.astype(np.uint8), check_contrast=False)

    print('inference done:', args.result_path)
