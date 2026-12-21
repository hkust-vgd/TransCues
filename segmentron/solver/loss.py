"""Custom losses."""
import logging
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint
from ..config import cfg

__all__ = ['get_segmentation_loss']


class MixSoftmaxCrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(self, aux=True, aux_weight=0.2, ignore_index=-1, **kwargs):
        super(MixSoftmaxCrossEntropyLoss, self).__init__(ignore_index=ignore_index)
        self.aux = aux
        self.aux_weight = aux_weight

    def _aux_forward(self, *inputs, **kwargs):
        *preds, target = tuple(inputs)

        loss = super(MixSoftmaxCrossEntropyLoss, self).forward(preds[0], target)
        for i in range(1, len(preds)):
            aux_loss = super(MixSoftmaxCrossEntropyLoss, self).forward(preds[i], target)
            loss += self.aux_weight * aux_loss
        return loss

    def _multiple_forward(self, *inputs):
        *preds, target = tuple(inputs)
        loss = super(MixSoftmaxCrossEntropyLoss, self).forward(preds[0], target)
        for i in range(1, len(preds)):
            loss += super(MixSoftmaxCrossEntropyLoss, self).forward(preds[i], target)
        return loss

    def forward(self, *inputs, **kwargs):
        preds, target = tuple(inputs)
        inputs = tuple(list(preds) + [target])
        if self.aux:
            return dict(loss=self._aux_forward(*inputs))
        elif len(preds) > 1:
            return dict(loss=self._multiple_forward(*inputs))
        else:
            return dict(loss=super(MixSoftmaxCrossEntropyLoss, self).forward(*inputs))


# Reflection pseudo-GT classes used when SOLVER.TRANSCUES.REFLECTIVE_CLASSES is empty.
# Glass and mirror datasets use every foreground class; Stanford2D3D uses door and window.
# The paper gives no phi for ADE20K and Cityscapes (supp. Table 11). ADE20K uses windowpane and door, as for
# Stanford2D3D, plus mirror and glass. Cityscapes has no glass class, so its glazed vehicles are used
# (car, truck, bus, train); set SOLVER.GAMMA 0 to train without the reflection loss instead.
_DEFAULT_REFLECTIVE_CLASSES = {
    'stanford2d3d': [7, 12],
    'ade20k': [8, 14, 27, 147],
    'cityscape': [13, 14, 15, 16],
    'cityscapes': [13, 14, 15, 16],
}
# glass and mirror datasets: class 0 is background and every other class is transparent or reflective
_GLASS_MIRROR_DATASETS = ('transparent11', 'trosd', 'gsds', 'rgbp', 'msd', 'pmd', 'rgbdm')
# ignore value of the reflection target, independent of the dataset's ignore index (which may be 0 or 1)
_REFLECTION_IGNORE = -100
# with more classes than this (ADE20K: 150) the boundary Dice runs over chunks of classes whose Sobel maps are
# recomputed in the backward pass. Measured for B3 at 512x512 in fp32 on the GPU: 3.2 GiB peak training memory
# at batch 1 instead of 4.7 GiB, 5.8 GiB at batch 2 instead of out of memory on 8 GiB
_BOUNDARY_CHUNK = 32


class TransCuesLoss(nn.Module):
    """TransCues objective (paper Eq. 8): alpha * L_s + beta * L_b + gamma * L_r.

    L_s: softmax cross-entropy on the prediction (Eq. 6).
    L_b: Dice loss between Sobel boundaries of the prediction and of the GT (Eqs. 2-3).
    L_r: softmax cross-entropy between the RFE reflection mask and the eroded GT of
         reflective classes (Eq. 7).
    """
    def __init__(self, ignore_index=-1, **kwargs):
        super(TransCuesLoss, self).__init__()
        tc = cfg.SOLVER.TRANSCUES
        assert tc.BOUNDARY_INPUT in ('pred', 'pred_fg', 'bfe', 'bfe_mask')
        assert tc.REFLECTION_EROSION <= 1 or tc.REFLECTION_EROSION % 2 == 1, 'erosion kernel must be odd'
        self.ignore_index = ignore_index
        self.alpha, self.beta, self.gamma = cfg.SOLVER.ALPHA, cfg.SOLVER.BETA, cfg.SOLVER.GAMMA
        # the boundary loss is part of the BFE module, so the Table 6 ablations drop it with BFE
        if not cfg.MODEL.TRANSCUES.USE_BFE:
            self.beta = 0.
        self.boundary_input = tc.BOUNDARY_INPUT
        self.tau = tc.BOUNDARY_TAU
        self.erosion = tc.REFLECTION_EROSION
        name = cfg.DATASET.NAME.lower()
        if self.boundary_input == 'pred_fg' and name not in _GLASS_MIRROR_DATASETS:
            raise ValueError("BOUNDARY_INPUT 'pred_fg' needs class 0 to be background; {} has no background "
                             "class".format(name))
        self.reflective_classes = list(tc.REFLECTIVE_CLASSES)
        if not self.reflective_classes:
            if name in _DEFAULT_REFLECTIVE_CLASSES:
                self.reflective_classes = _DEFAULT_REFLECTIVE_CLASSES[name]
            elif name not in _GLASS_MIRROR_DATASETS and self.gamma > 0 and cfg.MODEL.TRANSCUES.USE_RFE:
                raise ValueError('No reflective classes are defined for dataset {}; set '
                                 'SOLVER.TRANSCUES.REFLECTIVE_CLASSES (phi in Eq. 7) or SOLVER.GAMMA 0'.format(name))
        self.sobel_scale = tc.SOBEL_SCALE
        self.sobel_abs = tc.SOBEL_ABS
        if self.beta > 0 and self.boundary_input in ('bfe', 'bfe_mask') and \
                cfg.MODEL.MODEL_NAME.lower() != 'pvtv2_mit_fpt':
            raise ValueError("BOUNDARY_INPUT '{}' needs the BFE boundary head of PVTV2_MIT_FPT; {} has none"
                             .format(self.boundary_input, cfg.MODEL.MODEL_NAME))
        sobel_x = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]]) * tc.SOBEL_SCALE
        self.register_buffer('sobel', torch.stack([sobel_x, sobel_x.t()]).unsqueeze(1))

    def _boundary(self, x):
        """Eq. 3 per channel: max((|grad_x| + |grad_y|) / 2, tau), or max((grad_x + grad_y) / 2, tau) with
        SOBEL_ABS False."""
        b, c, h, w = x.shape
        x = F.pad(x.reshape(b * c, 1, h, w), (1, 1, 1, 1), mode='replicate')
        grad = F.conv2d(x, self.sobel)
        if self.sobel_abs:
            grad = grad.abs()
        return grad.mean(dim=1).reshape(b, c, h, w).clamp(min=self.tau)

    def _class_boundary_dice(self, prob, target, valid):
        """Eq. 2 for per-class probabilities: Dice between their Sobel boundaries and those of the one-hot GT."""
        num_class = prob.shape[1]
        if num_class <= _BOUNDARY_CHUNK or not prob.requires_grad:
            gt = self._boundary(F.one_hot(target, num_class).permute(0, 3, 1, 2).float())
            return self._dice(self._boundary(prob), gt, valid)
        inter = union = 0.
        for c0 in range(0, num_class, _BOUNDARY_CHUNK):
            sums = partial(self._dice_sums, c0=c0)
            i, u = checkpoint(sums, prob[:, c0:c0 + _BOUNDARY_CHUNK], target, valid)
            inter, union = inter + i, union + u
        return (1 - (2 * inter + 1e-6) / (union + 1e-6)).mean()

    def _dice_sums(self, prob, target, valid, c0):
        """Per-sample sums of _dice for the classes c0 .. c0 + C - 1 (C = channels of prob)."""
        classes = torch.arange(c0, c0 + prob.shape[1], device=target.device).view(1, -1, 1, 1)
        gt = self._boundary((target.unsqueeze(1) == classes).float()) * valid
        pred = self._boundary(prob) * valid
        return (pred * gt).flatten(1).sum(1), (pred.pow(2) + gt.pow(2)).flatten(1).sum(1)

    @staticmethod
    def _dice(pred, gt, valid):
        """V-Net Dice loss [31] per sample over valid pixels. The squared denominator matters:
        with the tau floor of Eq. 3 the linear form cannot reach 0 even for identical maps."""
        pred = (pred * valid).flatten(1)
        gt = (gt * valid).flatten(1)
        inter = (pred * gt).sum(1)
        union = pred.pow(2).sum(1) + gt.pow(2).sum(1)
        return (1 - (2 * inter + 1e-6) / (union + 1e-6)).mean()

    def _reflection_target(self, target, valid, num_class):
        """phi(M_GT) in Eq. 7: eroded mask of the reflective categories."""
        mask = torch.zeros_like(target, dtype=torch.bool)
        for c in self.reflective_classes or range(1, num_class):
            mask |= target == c
        unknown = ~valid
        uncertain = unknown
        if self.erosion > 1:
            # Ignored pixels count as reflective during the erosion; a pixel whose erosion window contains
            # an ignored pixel and that survives the erosion is then unknown rather than a positive.
            pool = partial(F.max_pool2d, kernel_size=self.erosion, stride=1, padding=self.erosion // 2)
            mask = -pool(-(mask | unknown).float().unsqueeze(1)).squeeze(1) > 0
            uncertain = unknown | (mask & (pool(unknown.float().unsqueeze(1)).squeeze(1) > 0))
        mask = mask.long()
        mask[uncertain] = _REFLECTION_IGNORE
        return mask

    def forward(self, outputs, target):
        pred = outputs[0]
        extras = outputs[-1] if isinstance(outputs[-1], dict) else {}
        target = target.long()
        num_class = pred.shape[1]
        size = target.shape[-2:]
        valid = target != self.ignore_index
        bad = valid & ((target < 0) | (target >= num_class))
        if bad.any():
            # e.g. 0/255 masks read as class ids: training on them as ignored pixels would fail silently
            raise ValueError('{} labels are {}, outside [0, {}) and not DATASET.IGNORE_INDEX ({}); check the mask '
                             'encoding'.format(cfg.DATASET.NAME, torch.unique(target[bad])[:10].tolist(), num_class,
                                               self.ignore_index))
        target_clean = torch.where(valid, target, torch.zeros_like(target))

        losses = dict(seg_loss=self.alpha * F.cross_entropy(pred, target, ignore_index=self.ignore_index))

        if self.beta > 0:
            # Ignored pixels count as class 0 in the one-hot GT, which draws edges around ignored regions. The
            # boundaries are therefore compared only at least 2 pixels away from any ignored pixel (5x5 erosion of
            # the valid mask): the 3x3 Sobel window of such a pixel holds no ignored pixel, with one to spare.
            valid_b = -F.max_pool2d(-valid.unsqueeze(1).float(), 5, stride=1, padding=2)
            if self.boundary_input == 'pred_fg':
                fg = 1 - F.softmax(pred, dim=1)[:, :1]
                gt_fg = (target_clean > 0).unsqueeze(1).float()
                losses['boundary_loss'] = self.beta * self._dice(self._boundary(fg), self._boundary(gt_fg), valid_b)
            elif self.boundary_input == 'pred':
                losses['boundary_loss'] = self.beta * self._class_boundary_dice(
                    F.softmax(pred, dim=1), target_clean, valid_b)
            elif extras.get('boundary') is not None:
                b_map = F.interpolate(extras['boundary'], size, mode='bilinear', align_corners=True)
                if self.boundary_input == 'bfe_mask':
                    losses['boundary_loss'] = self.beta * self._class_boundary_dice(
                        F.softmax(b_map, dim=1), target_clean, valid_b)
                else:
                    # the sigmoid output is compared with the binary GT edge map: pixels where some class's
                    # Sobel boundary rises above the tau floor
                    gt_boundary = self._boundary(F.one_hot(target_clean, num_class).permute(0, 3, 1, 2).float())
                    gt_edge = (gt_boundary.max(dim=1, keepdim=True)[0] > self.tau).float()
                    losses['boundary_loss'] = self.beta * self._dice(torch.sigmoid(b_map), gt_edge, valid_b)

        if self.gamma > 0 and extras.get('reflection') is not None:
            ref = F.interpolate(extras['reflection'], size, mode='bilinear', align_corners=True)
            ref_target = self._reflection_target(target_clean, valid, num_class)
            losses['reflection_loss'] = self.gamma * F.cross_entropy(ref, ref_target,
                                                                     ignore_index=_REFLECTION_IGNORE)

        return losses


def get_segmentation_loss(model, **kwargs):
    if cfg.SOLVER.LOSS_NAME not in ('', 'transcues'):
        raise ValueError("SOLVER.LOSS_NAME must be '' or 'transcues', got '{}'".format(cfg.SOLVER.LOSS_NAME))
    # LOSS_NAME 'transcues' selects the TransCues objective for another model, e.g. PVT_FPT: the terms whose side
    # output the model does not produce (BFE head, reflection mask) are skipped
    if cfg.SOLVER.LOSS_NAME == 'transcues' or model.lower() == 'pvtv2_mit_fpt':
        logging.info('Use TransCues loss!')
        return TransCuesLoss(**kwargs)
    return MixSoftmaxCrossEntropyLoss(**kwargs)
