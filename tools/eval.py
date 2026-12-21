from __future__ import print_function

import os
import sys

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.insert(0, root_path)

import logging
import torch
import torch.nn as nn
import torch.utils.data as data
import torch.nn.functional as F

from tabulate import tabulate
from torchvision import transforms
from PIL import Image
from segmentron.data.dataloader import get_segmentation_dataset, get_eval_splits, BINARY_DATASETS
from segmentron.models.model_zoo import get_segmentation_model
from segmentron.utils.score import SegmentationMetric
from segmentron.utils.binary_metrics import BinaryMetrics
from segmentron.utils.visualize import get_color_pallete
from segmentron.utils.distributed import synchronize, make_data_sampler, make_batch_data_sampler
from segmentron.config import cfg
from segmentron.utils.options import parse_args
from segmentron.utils.default_setup import default_setup


class Evaluator(object):
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)

        # image transform
        input_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cfg.DATASET.MEAN, cfg.DATASET.STD),
        ])  

        # dataset and dataloader, at the test resolution used by tools/train.py
        _, self.split = get_eval_splits(cfg.DATASET.NAME)
        val_dataset = get_segmentation_dataset(cfg.DATASET.NAME, split=self.split, mode='testval',
                                               transform=input_transform, base_size=cfg.TRAIN.BASE_SIZE,
                                               crop_size=cfg.TEST.RESIZE or cfg.TEST.CROP_SIZE)
        val_sampler = make_data_sampler(val_dataset, False, args.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=cfg.TEST.BATCH_SIZE, drop_last=False)
        self.val_loader = data.DataLoader(dataset=val_dataset,
                                          batch_sampler=val_batch_sampler,
                                          num_workers=cfg.DATASET.WORKERS,
                                          pin_memory=True)
        self.classes = val_dataset.classes
        # create network
        self.model = get_segmentation_model().to(self.device)

        if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'named_modules') and \
            cfg.MODEL.BN_EPS_FOR_ENCODER:
            logging.info('set bn custom eps for bn in encoder: {}'.format(cfg.MODEL.BN_EPS_FOR_ENCODER))
            self.set_batch_norm_attr(self.model.encoder.named_modules(), 'eps', cfg.MODEL.BN_EPS_FOR_ENCODER)

        if args.distributed:
            self.model = nn.parallel.DistributedDataParallel(self.model,
                device_ids=[args.local_rank], output_device=args.local_rank, find_unused_parameters=True)
        self.model.to(self.device)

        self.metric = SegmentationMetric(val_dataset.num_class, args.distributed)
        # the glass/mirror benchmarks are also evaluated with their per-image metrics (supp. Sec. 2.3)
        self.binary_metric = BinaryMetrics(args.distributed) if cfg.DATASET.NAME in BINARY_DATASETS else None

    def set_batch_norm_attr(self, named_modules, attr, value):
        for m in named_modules:
            if isinstance(m[1], nn.BatchNorm2d) or isinstance(m[1], nn.SyncBatchNorm):
                setattr(m[1], attr, value)

    def save_vis(self, output, filenames):
        """Saves the colour-coded predictions, and for the binary benchmarks the foreground probability
        (0-255 PNG, for tools/eval_gsds.py), under TRAIN.MODEL_SAVE_DIR, named after the input images."""
        vis_dir = os.path.join(cfg.TRAIN.MODEL_SAVE_DIR, 'vis_' + self.split)
        prob_dir = vis_dir + '_prob'
        os.makedirs(vis_dir, exist_ok=True)
        pred = output.argmax(1).cpu().numpy()
        if self.binary_metric is not None:
            os.makedirs(prob_dir, exist_ok=True)
            prob = F.softmax(output.float(), dim=1)[:, 1].cpu().numpy()
        for j, filename in enumerate(filenames):
            # Stanford2D3D file names repeat across areas, so its loader returns full paths
            name = os.path.splitext(os.path.basename(filename))[0]
            if cfg.DATASET.NAME == 'stanford2d3d':
                name = filename.split('/')[-4] + '_' + name
            get_color_pallete(pred[j], dataset=cfg.DATASET.NAME).save(os.path.join(vis_dir, name + '.png'))
            if self.binary_metric is not None:
                Image.fromarray((prob[j] * 255).round().astype('uint8')).save(os.path.join(prob_dir, name + '.png'))

    def eval(self):
        self.metric.reset()
        if self.binary_metric is not None:
            self.binary_metric.reset()
        self.model.eval()
        if self.args.distributed:
            model = self.model.module
        else:
            model = self.model

        logging.info("Start validation, Total sample: {:d}".format(len(self.val_loader)))
        import time
        time_start = time.time()
        for i, (image, target, filename) in enumerate(self.val_loader):
            image = image.to(self.device)
            target = target.to(self.device)

            with torch.no_grad():
                output = model.evaluate(image)

            if self.args.vis:
                self.save_vis(output, filename)

            self.metric.update(output, target)
            if self.binary_metric is not None:
                self.binary_metric.update(F.softmax(output.float(), dim=1)[:, 1], target)
            pixAcc, mIoU = self.metric.get(local=True)
            logging.info("Sample: {:d}, validation pixAcc: {:.3f}, mIoU: {:.3f}".format(
                i + 1, pixAcc * 100, mIoU * 100))

        synchronize()
        pixAcc, mIoU, category_iou = self.metric.get(return_category_iou=True)
        mAcc, category_acc = self.metric.get_class_accuracy()
        logging.info('Eval use time: {:.3f} second'.format(time.time() - time_start))
        logging.info('End validation pixAcc: {:.3f}, mIoU: {:.3f}, mAcc: {:.3f}'.format(
                pixAcc * 100, mIoU * 100, mAcc * 100))
        # the Trans10K-v2 'Acc' columns of earlier papers probably come from SegmenTron's pixAcc formula,
        # which truncates logits to integers; a flip or multi-scale test returns log-probabilities, which it
        # cannot score
        if not cfg.TEST.FLIP and list(cfg.TEST.SCALES) == [1.0]:
            logging.info('pixAcc as computed by the original SegmenTron code: {:.3f}'.format(
                self.metric.get_legacy_pixacc() * 100))

        headers = ['class id', 'class name', 'iou', 'acc']
        table = []
        for i, cls_name in enumerate(self.classes):
            table.append([cls_name, category_iou[i], category_acc[i]])
        logging.info('Category iou: \n {}'.format(tabulate(table, headers, tablefmt='grid', showindex="always",
                                                           numalign='center', stralign='center')))
        if self.binary_metric is not None:
            result = self.binary_metric.get()
            logging.info('{} images: IoU: {:.2f}, F_beta^w: {:.3f} (beta^2 = 1: {:.3f}), max F_beta: {:.3f}, '
                         'MAE: {:.3f}, BER: {:.2f}; alternative definitions: MAE {:.3f}, f1 {:.3f}'.format(
                             result['count'], result['iou'] * 100, result['fbw'], result['fbw_beta1'],
                             result['max_fb'], result['mae'], result['ber'], result['mae_legacy'], result['fb_legacy']))


if __name__ == '__main__':
    args = parse_args()
    cfg.update_from_file(args.config_file)
    cfg.update_from_list(args.opts)
    cfg.PHASE = 'test'
    cfg.ROOT_PATH = root_path
    cfg.check_and_freeze()

    default_setup(args)

    evaluator = Evaluator(args)
    evaluator.eval()
