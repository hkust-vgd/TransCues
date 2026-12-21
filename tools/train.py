import time
import copy
import contextlib
import datetime
import math
import os
import sys

# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.insert(0, root_path)

import logging
import torch
import torch.nn as nn
import torch.utils.data as data
import torch.nn.functional as F

from torchvision import transforms
from segmentron.data.dataloader import get_segmentation_dataset, get_eval_splits, BINARY_DATASETS
from segmentron.models.model_zoo import get_segmentation_model
from segmentron.solver.loss import get_segmentation_loss
from segmentron.solver.optimizer import get_optimizer
from segmentron.solver.lr_scheduler import get_scheduler
from segmentron.utils.distributed import *
from segmentron.utils.score import SegmentationMetric
from segmentron.utils.binary_metrics import BinaryMetrics
from segmentron.utils.filesystem import save_checkpoint
from segmentron.utils.options import parse_args
from segmentron.utils.default_setup import default_setup
from segmentron.utils.env import seed_all_rng
from segmentron.utils.visualize import show_flops_params, get_color_pallete
from segmentron.config import cfg
from tabulate import tabulate
from PIL import Image
# try:
#     import apex
# except:
#     print('apex is not installed')

def full_res_test():
    """Whether validation and test go through SegBaseModel.evaluate, as tools/eval.py always does: for the test
    resize or sliding window of ADE20K and Cityscapes (TEST.IMG_SCALE, TEST.SLIDE_CROP, scored at the label
    resolution) and for flip or multi-scale testing (TEST.FLIP, TEST.SCALES). Otherwise one forward pass gives
    the same result."""
    return bool(cfg.TEST.IMG_SCALE or cfg.TEST.SLIDE_CROP or cfg.TEST.FLIP or list(cfg.TEST.SCALES) != [1.0])


class Trainer(object):
    def __init__(self, args):
        self.args = args
        self.accum_steps = int(cfg.TRAIN.ACCUM_STEPS)
        if self.accum_steps < 1:
            raise ValueError('TRAIN.ACCUM_STEPS must be >= 1, got {}'.format(cfg.TRAIN.ACCUM_STEPS))
        total_batch = cfg.TRAIN.BATCH_SIZE * args.num_gpus * self.accum_steps
        if cfg.TRAIN.TOTAL_BATCH_SIZE and total_batch != cfg.TRAIN.TOTAL_BATCH_SIZE:
            raise ValueError('This config is for a total batch of {} and this run has {} ({} per GPU x {} GPUs x {} '
                             'accumulation steps). Set TRAIN.BATCH_SIZE (or TRAIN.ACCUM_STEPS) so that BATCH_SIZE x '
                             'GPUs x ACCUM_STEPS = {}, or set TRAIN.TOTAL_BATCH_SIZE {} to train with this '
                             'batch'.format(cfg.TRAIN.TOTAL_BATCH_SIZE, total_batch, cfg.TRAIN.BATCH_SIZE,
                                            args.num_gpus, self.accum_steps, cfg.TRAIN.TOTAL_BATCH_SIZE, total_batch))
        self.device = torch.device(args.device)
        self.use_amp = cfg.TRAIN.AMP and self.device.type == 'cuda'
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        # image transform
        input_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cfg.DATASET.MEAN, cfg.DATASET.STD),
        ])
        # dataset and dataloader
        data_kwargs = {'transform': input_transform,
                       'base_size': cfg.TRAIN.BASE_SIZE,
                       'crop_size': cfg.TRAIN.CROP_SIZE}

        data_kwargs_testval = {'transform': input_transform,
                       'base_size': cfg.TRAIN.BASE_SIZE,
                       'crop_size': cfg.TEST.CROP_SIZE}

        train_dataset = get_segmentation_dataset(cfg.DATASET.NAME, split='train', mode='train', **data_kwargs)
        val_split, test_split = get_eval_splits(cfg.DATASET.NAME)
        test_dataset = get_segmentation_dataset(cfg.DATASET.NAME, split=test_split, mode='testval', **data_kwargs_testval)
        if val_split is not None:
            val_dataset = get_segmentation_dataset(cfg.DATASET.NAME, split=val_split, mode='testval', **data_kwargs_testval)
        elif cfg.DATASET.HOLDOUT_VAL > 0:
            # a fixed random subset of the training images, with the deterministic test transform
            holdout = get_segmentation_dataset(cfg.DATASET.NAME, split='train', mode='testval', **data_kwargs_testval)
            perm = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(0)).tolist()
            num_val = max(1, int(round(cfg.DATASET.HOLDOUT_VAL * len(perm))))
            val_dataset = data.Subset(holdout, sorted(perm[:num_val]))
            train_dataset = data.Subset(train_dataset, sorted(perm[num_val:]))
            logging.info('Holding out {} of the {} training images for model selection'.format(num_val, len(perm)))
        else:
            val_dataset = test_dataset
            if args.skip_val:
                logging.info('--skip-val: the model of the last epoch is tested on the {} split'.format(test_split))
            else:
                logging.warning('{} has no validation split, so the best epoch is selected on the test split; '
                                'set DATASET.HOLDOUT_VAL to hold out training images '
                                'instead, or test the last epoch with --skip-val'.format(cfg.DATASET.NAME))

        self.num_class = test_dataset.num_class
        self.classes = test_dataset.classes
        # binary glass/mirror benchmarks report and select on the per-image IoU of supp. Eq. 1
        self.binary = cfg.DATASET.NAME in BINARY_DATASETS

        # optimizer steps of one pass of the train sampler, which pads the images to a multiple of the number of
        # GPUs; with gradient accumulation a step takes ACCUM_STEPS batches
        self.iters_per_epoch = math.ceil(len(train_dataset) / args.num_gpus) // (cfg.TRAIN.BATCH_SIZE * self.accum_steps)
        self.max_iters = cfg.TRAIN.EPOCHS * self.iters_per_epoch
        if self.accum_steps > 1:
            logging.info('Total batch size {} ({} per GPU x {} GPUs x {} accumulation steps), {} iterations per '
                         'epoch'.format(total_batch, cfg.TRAIN.BATCH_SIZE, args.num_gpus, self.accum_steps,
                                        self.iters_per_epoch))
        else:
            logging.info('Total batch size {} ({} per GPU x {} GPUs), {} iterations per epoch'.format(
                total_batch, cfg.TRAIN.BATCH_SIZE, args.num_gpus, self.iters_per_epoch))
        self.train_dataset = train_dataset

        val_sampler = make_data_sampler(val_dataset, False, args.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, cfg.TEST.BATCH_SIZE, drop_last=False)

        test_sampler = make_data_sampler(test_dataset, False, args.distributed)
        test_batch_sampler = make_batch_data_sampler(test_sampler, cfg.TEST.BATCH_SIZE, drop_last=False)

        self.val_loader = data.DataLoader(dataset=val_dataset,
                                          batch_sampler=val_batch_sampler,
                                          num_workers=cfg.DATASET.WORKERS,
                                          pin_memory=True)
        self.test_loader = data.DataLoader(dataset=test_dataset,
                                          batch_sampler=test_batch_sampler,
                                          num_workers=cfg.DATASET.WORKERS,
                                          pin_memory=True)

        # create network
        self.model = get_segmentation_model().to(self.device)
        
        # print params and flops
        if get_rank() == 0:
            try:
                show_flops_params(copy.deepcopy(self.model), args.device)
            except Exception as e:
                logging.warning('get flops and params error: {}'.format(e))
        if cfg.MODEL.BN_TYPE not in ['BN']:
            logging.info('Batch norm type is {}, convert_sync_batchnorm is not effective'.format(cfg.MODEL.BN_TYPE))
        elif args.distributed and cfg.TRAIN.SYNC_BATCH_NORM:
            self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            logging.info('SyncBatchNorm is effective!')
        else:
            logging.info('Not use SyncBatchNorm!')
        # create criterion
        self.criterion = get_segmentation_loss(cfg.MODEL.MODEL_NAME, use_ohem=cfg.SOLVER.OHEM,
                                               aux=cfg.SOLVER.AUX, aux_weight=cfg.SOLVER.AUX_WEIGHT,
                                               ignore_index=cfg.DATASET.IGNORE_INDEX).to(self.device)
        # optimizer, for model just includes encoder, decoder(head and auxlayer).
        self.optimizer = get_optimizer(self.model)
        # apex
        # if self.use_fp16:
        #     self.model, self.optimizer = apex.amp.initialize(self.model.cuda(), self.optimizer, opt_level="O1")
        #     logging.info('**** Initializing mixed precision done. ****')

        # lr scheduling
        self.lr_scheduler = get_scheduler(self.optimizer, max_iters=self.max_iters, iters_per_epoch=self.iters_per_epoch)
        # resume checkpoint if needed
        self.start_epoch = 0
        # below any score, so that the first validation always writes best_model.pth
        self.best_val_score = -1.
        self.best_epoch = 0
        # (mIoU, epoch, pixAcc) of the best [TEST-LOG] line (TRAIN.TEST_LOG_EPOCHS); its weights are kept in
        # best_test_model.pth, the checkpoint behind a number reported as the best test epoch
        self.test_log_best = (-1., 0, 0.)
        if args.resume:
            if not os.path.isfile(args.resume):
                raise FileNotFoundError('--resume {} does not exist'.format(args.resume))
            logging.info('Resuming training, loading {}...'.format(args.resume))
            resume_sate = torch.load(args.resume, map_location='cpu')
            self.model.load_state_dict(resume_sate['state_dict'])
            self.start_epoch = resume_sate['epoch']
            logging.info('resume train from epoch: {}'.format(self.start_epoch))
            if resume_sate['optimizer'] is not None and resume_sate['lr_scheduler'] is not None:
                logging.info('resume optimizer and lr scheduler from resume state..')
                self.optimizer.load_state_dict(resume_sate['optimizer'])
                # the schedule is rebuilt from this run's config and set to the resumed iteration rather than
                # loaded: the checkpoint's length, warmup and position differ from this run's when TRAIN.EPOCHS,
                # the per-GPU batch, the number of GPUs or DATASET.HOLDOUT_VAL changed
                saved = resume_sate['lr_scheduler']
                resume_iter = self.start_epoch * self.iters_per_epoch
                saved_iters = saved.get('max_iters', self.max_iters)
                if (saved_iters, saved.get('last_epoch')) != (self.max_iters, resume_iter):
                    logging.warning('The checkpoint stopped at iteration {} of a {}-iteration schedule; this run '
                                    'resumes at iteration {} of {}'.format(saved.get('last_epoch'), saved_iters,
                                                                           resume_iter, self.max_iters))
                self.lr_scheduler.last_epoch = resume_iter
                lrs = self.lr_scheduler.get_lr()
                for group, lr in zip(self.optimizer.param_groups, lrs):
                    group['lr'] = lr
                self.lr_scheduler._last_lr = lrs
            # keeps best_model.pth from being overwritten by a worse epoch after the restart
            self.best_val_score = resume_sate.get('best_val_score', -1.)
            self.best_epoch = resume_sate.get('best_epoch', self.start_epoch)
            # likewise for best_test_model.pth
            self.test_log_best = tuple(resume_sate.get('test_log_best', self.test_log_best))
            if resume_sate.get('scaler') is not None:
                self.scaler.load_state_dict(resume_sate['scaler'])
            # without a new seed a resumed run would repeat the data order and augmentations of the first epochs
            if cfg.SEED >= 0:
                seed_all_rng(cfg.SEED + get_rank() + 10000 * self.start_epoch)

        # the train sampler continues from the resumed iteration so that training stops at max_iters; it counts
        # batches, ACCUM_STEPS of them per optimizer step
        train_sampler = make_data_sampler(train_dataset, shuffle=True, distributed=args.distributed)
        train_batch_sampler = make_batch_data_sampler(train_sampler, cfg.TRAIN.BATCH_SIZE,
                                                      self.max_iters * self.accum_steps,
                                                      start_iter=self.start_epoch * self.iters_per_epoch * self.accum_steps,
                                                      drop_last=True)
        self.train_loader = data.DataLoader(dataset=train_dataset,
                                            batch_sampler=train_batch_sampler,
                                            num_workers=cfg.DATASET.WORKERS,
                                            pin_memory=True)

        if args.distributed:
            self.model = nn.parallel.DistributedDataParallel(self.model,
                                                             device_ids=[args.local_rank],
                                                             output_device=args.local_rank,
                                                             find_unused_parameters=True)
        # evaluation metrics
        self.metric = SegmentationMetric(self.num_class, args.distributed)

        self.cur_test_mIoU = 0.


    def train(self):
        self.save_to_disk = get_rank() == 0
        epochs, max_iters, iters_per_epoch = cfg.TRAIN.EPOCHS, self.max_iters, self.iters_per_epoch
        log_per_iters, val_per_iters = self.args.log_iter, self.args.val_epoch * self.iters_per_epoch

        patience = cfg.TRAIN.EARLY_STOP_PATIENCE
        if patience and self.args.skip_val:
            logging.warning('TRAIN.EARLY_STOP_PATIENCE needs validation; with --skip-val all {} epochs are '
                            'trained'.format(epochs))
            patience = 0

        start_time = time.time()
        logging.info('Start training, Total Epochs: {:d} = Total Iterations {:d}'.format(epochs, max_iters))
        if patience:
            logging.info('Stopping early once the best validation score is {} epochs old'.format(patience))

        self.model.train()
        iteration = self.start_epoch * iters_per_epoch if self.start_epoch > 0 else 0
        start_iteration = iteration
        accum_steps, num_batches, loss_sums = self.accum_steps, 0, None
        self.optimizer.zero_grad()
        for (images, targets, _) in self.train_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)

            # ACCUM_STEPS batches per optimizer step; their mean loss is backpropagated and logged
            num_batches += 1
            step_now = num_batches % accum_steps == 0
            # under DDP the gradients are all-reduced only on the last batch of a step
            no_sync = self.args.distributed and not step_now
            with (self.model.no_sync() if no_sync else contextlib.nullcontext()):
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    outputs = self.model(images)
                    loss_dict = self.criterion(outputs, targets)
                losses = sum(loss for loss in loss_dict.values())
                self.scaler.scale(losses / accum_steps).backward()
            batch_losses = dict((k, v.detach() / accum_steps) for k, v in loss_dict.items())
            loss_sums = batch_losses if loss_sums is None else dict(
                (k, loss_sums[k] + v) for k, v in batch_losses.items())
            if not step_now:
                continue

            epoch = iteration // iters_per_epoch + 1
            iteration += 1
            loss_dict_reduced = reduce_loss_dict(loss_sums)
            losses_reduced = sum(loss for loss in loss_dict_reduced.values())
            loss_sums = None

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            self.lr_scheduler.step()

            # a resumed run times only the iterations it ran itself
            eta_seconds = ((time.time() - start_time) / (iteration - start_iteration)) * (max_iters - iteration)
            eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
            if iteration % log_per_iters == 0 and self.save_to_disk:
                loss_terms = ' '.join('{}: {:.4f}'.format(k, v.item()) for k, v in loss_dict_reduced.items())
                logging.info(
                    "Epoch: {:d}/{:d} || Iters: {:d}/{:d} || Lr: {:.8f} || "
                    "Loss: {:.4f} ({}) || Cost Time: {} || Estimated Time: {}".format(
                        epoch, epochs, iteration % iters_per_epoch, iters_per_epoch,
                        self.optimizer.param_groups[0]['lr'], losses_reduced.item(), loss_terms,
                        str(datetime.timedelta(seconds=int(time.time() - start_time))),
                        eta_string))

            # model selection on the validation split (supp. Sec. 2.2), after which the best model is tested once.
            # Datasets without a validation split select on the test split unless
            # DATASET.HOLDOUT_VAL holds out training images
            if not self.args.skip_val and iteration % val_per_iters == 0:
                val_score = self.validation(epoch)
                self.model.train()
                if val_score > self.best_val_score:
                    self.best_val_score = val_score
                    self.best_epoch = epoch
                    if self.save_to_disk:
                        save_checkpoint(self.model, epoch, is_best=True)
                    logging.info("Best val {} at epoch {} is {:.4f}".format(
                        'IoU' if self.binary else 'mIoU', epoch, self.best_val_score))

            test_log_epochs = cfg.TRAIN.TEST_LOG_EPOCHS
            if test_log_epochs and iteration % self.iters_per_epoch == 0 and epoch % test_log_epochs == 0:
                self.log_test_curve(epoch)
                self.model.train()

            # saved after validation so that a resumed run knows the best score so far
            if iteration % self.iters_per_epoch == 0 and self.save_to_disk:
                save_checkpoint(self.model, epoch, self.optimizer, self.lr_scheduler, is_best=False,
                                extra_state={'best_val_score': self.best_val_score, 'best_epoch': self.best_epoch,
                                             'test_log_best': self.test_log_best,
                                             'scaler': self.scaler.state_dict()})

            if patience and iteration % val_per_iters == 0 and epoch - self.best_epoch >= patience:
                # every rank validates on the same reduced metric, so all of them stop at the same iteration
                logging.info('No improvement for {} epochs (best {:.4f} at epoch {}): stopping at epoch {}'.format(
                    epoch - self.best_epoch, self.best_val_score, self.best_epoch, epoch))
                break

        total_training_time = time.time() - start_time
        total_training_str = str(datetime.timedelta(seconds=total_training_time))
        logging.info("Total training time: {} ({:.4f}s / it)".format(
            total_training_str, total_training_time / max(1, iteration - start_iteration)))
        if self.test_log_best[1]:
            logging.info("[TEST-LOG] Best logged test mIoU: {:.3f} (pixAcc {:.3f}) at epoch {:d} (the epoch is "
                         "selected on the test split)".format(
                             self.test_log_best[0] * 100, self.test_log_best[2] * 100, self.test_log_best[1]))

        if not self.args.skip_val:
            synchronize()
            best_path = os.path.join(cfg.TRAIN.MODEL_SAVE_DIR, 'best_model.pth')
            if os.path.isfile(best_path):
                model = self.model.module if self.args.distributed else self.model
                model.load_state_dict(torch.load(best_path, map_location=self.device))
                logging.info('Loaded best validation model from {} for testing'.format(best_path))

    def validation(self, epoch):
        """Returns the model-selection score: mIoU, or the per-image IoU for the binary benchmarks."""
        self.metric.reset()
        binary_metric = BinaryMetrics(self.args.distributed, weighted_f=False) if self.binary else None
        if self.args.distributed:
            model = self.model.module
        else:
            model = self.model
        # no torch.cuda.empty_cache() here: on a shared GPU, releasing the training cache every epoch let other
        # jobs take that memory, and the next training step then ran out of memory (it does not change results)
        model.eval()
        for i, (image, target, filename) in enumerate(self.val_loader):
            image = image.to(self.device)
            target = target.to(self.device)

            with torch.no_grad():
                if full_res_test():
                    output = model.evaluate(image)
                elif cfg.DATASET.MODE == 'val' or cfg.TEST.CROP_SIZE is None:
                    output = model(image)[0]
                else:
                    size = image.size()[2:]
                    assert cfg.TEST.CROP_SIZE[0] == size[0]
                    assert cfg.TEST.CROP_SIZE[1] == size[1]
                    output = model(image)[0]

            self.metric.update(output, target)
            if binary_metric is not None:
                binary_metric.update(F.softmax(output.float(), dim=1)[:, 1], target)
        pixAcc, mIoU = self.metric.get()
        logging.info("[EVAL END] Epoch: {:d}, pixAcc: {:.3f}, mIoU: {:.3f}".format(epoch, pixAcc * 100, mIoU * 100))
        score = mIoU
        if binary_metric is not None:
            result = binary_metric.get()
            logging.info("[EVAL END] Epoch: {:d}, IoU: {:.3f}, MAE: {:.4f}, BER: {:.3f}".format(
                epoch, result['iou'] * 100, result['mae'], result['ber']))
            score = result['iou']
        synchronize()
        return score

    def log_test_curve(self, epoch):
        """Logs the test-split scores of the current weights as a [TEST-LOG] line (TRAIN.TEST_LOG_EPOCHS).
        Nothing here feeds model selection or early stopping."""
        self.metric.reset()
        model = self.model.module if self.args.distributed else self.model
        # the training cache is kept, as in validation()
        model.eval()
        for image, target, _ in self.test_loader:
            image = image.to(self.device)
            target = target.to(self.device)
            with torch.no_grad():
                output = model.evaluate(image) if full_res_test() else model(image)[0]
            self.metric.update(output, target)
        pixAcc, mIoU = self.metric.get()
        self.metric.reset()
        logging.info("[TEST-LOG] Epoch: {:d}, pixAcc: {:.3f}, mIoU: {:.3f} (not used for selection)".format(
            epoch, pixAcc * 100, mIoU * 100))
        if mIoU > self.test_log_best[0]:
            self.test_log_best = (mIoU, epoch, pixAcc)
            if self.save_to_disk:
                path = os.path.join(os.path.expanduser(cfg.TRAIN.MODEL_SAVE_DIR), 'best_test_model.pth')
                os.makedirs(os.path.dirname(path), exist_ok=True)
                torch.save(model.state_dict(), path, _use_new_zipfile_serialization=False)
                logging.info("[TEST-LOG] Best logged test model (epoch {:d}, mIoU {:.3f}) saved in: {}".format(
                    epoch, mIoU * 100, path))
        synchronize()

    def test(self, vis=False):
        self.metric.reset()
        binary_metric = BinaryMetrics(self.args.distributed) if self.binary else None
        if self.args.distributed:
            model = self.model.module
        else:
            model = self.model
        torch.cuda.empty_cache()
        model.eval()
        for i, (image, target, filename) in enumerate(self.test_loader):
            image = image.to(self.device)
            target = target.to(self.device)

            with torch.no_grad():
                if full_res_test():
                    output = model.evaluate(image)
                elif cfg.DATASET.MODE == 'test' or cfg.TEST.CROP_SIZE is None:
                    output = model(image)[0]
                else:
                    size = image.size()[2:]
                    assert cfg.TEST.CROP_SIZE[0] == size[0]
                    assert cfg.TEST.CROP_SIZE[1] == size[1]
                    output = model(image)[0]

            if vis:
                save_gt = False
                if save_gt:
                    test_path = 'datasets/transparent/Trans10K_cls12/test/images'
                    save_path = 'workdirs/trans10kv2/gt_img'
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                    gt_img = Image.open(os.path.join(test_path, filename[0])).resize((512,512))
                    gt_img.save(os.path.join(save_path, str(i) + '.png'))

                    gt_mask = target[0].data.cpu().numpy()
                    vis_gt = get_color_pallete(gt_mask, dataset='trans10kv2')
                    save_path = 'workdirs/trans10kv2/gt_mask'
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                    vis_gt.save(os.path.join(save_path, str(i) + '.png'))
                else:
                    vis_pred = output[0].permute(1,2,0).argmax(-1).data.cpu().numpy()
                    vis_pred = get_color_pallete(vis_pred, dataset='trans10kv2')
                    save_path = os.path.join(cfg.TRAIN.MODEL_SAVE_DIR, 'vis')
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                    vis_pred.save(os.path.join(save_path, str(i)+'.png'))
                print("[VIS TEST] Sample: {:d}".format(i+1))
                continue

            self.metric.update(output, target)
            if binary_metric is not None:
                binary_metric.update(F.softmax(output.float(), dim=1)[:, 1], target)

        synchronize()
        pixAcc, mIoU, category_iou = self.metric.get(return_category_iou=True)
        mAcc, category_acc = self.metric.get_class_accuracy()
        logging.info("[TEST END]  pixAcc: {:.3f}, mIoU: {:.3f}, mAcc: {:.3f}".format(pixAcc * 100, mIoU * 100, mAcc * 100))
        # the Trans10K-v2 'Acc' columns of earlier papers probably come from SegmenTron's pixAcc formula,
        # which truncates logits to integers; a flip or multi-scale test returns log-probabilities, which it
        # cannot score
        if not cfg.TEST.FLIP and list(cfg.TEST.SCALES) == [1.0]:
            logging.info("[TEST END]  pixAcc as computed by the original SegmenTron code: {:.3f}".format(
                self.metric.get_legacy_pixacc() * 100))

        headers = ['class id', 'class name', 'iou', 'acc']
        table = []
        for i, cls_name in enumerate(self.classes):
            table.append([cls_name, category_iou[i], category_acc[i]])
        logging.info('Category iou: \n {}'.format(tabulate(table, headers, tablefmt='grid',
                                                           showindex="always", numalign='center', stralign='center')))
        if binary_metric is not None:
            result = binary_metric.get()
            logging.info('[TEST END]  {} images: IoU: {:.2f}, F_beta^w: {:.3f} (beta^2 = 1: {:.3f}), max F_beta: {:.3f}, '
                         'MAE: {:.3f}, BER: {:.2f}; alternative definitions: MAE {:.3f}, f1 {:.3f}'.format(
                             result['count'], result['iou'] * 100, result['fbw'], result['fbw_beta1'],
                             result['max_fb'], result['mae'], result['ber'], result['mae_legacy'], result['fb_legacy']))
        self.cur_test_mIoU = mIoU


if __name__ == '__main__':
    args = parse_args()
    # get config
    cfg.update_from_file(args.config_file)
    cfg.update_from_list(args.opts)
    cfg.PHASE = 'train' if not args.test else 'test'
    cfg.ROOT_PATH = root_path
    if args.resume:
        # the resumed weights replace the ImageNet ones, which need not be present
        cfg.TRAIN.BACKBONE_PRETRAINED = False
    cfg.check_and_freeze()

    # setup python train environment, logger, seed..
    default_setup(args)

    # create a trainer and start train
    trainer = Trainer(args)
    if args.test:
        assert 'pth' in cfg.TEST.TEST_MODEL_PATH, 'please provide test model pth!'
        logging.info('test model......')
        trainer.test(args.vis)
    else:
        trainer.train()
        trainer.test()
