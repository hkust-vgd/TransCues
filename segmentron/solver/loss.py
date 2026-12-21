"""Custom losses."""
import logging
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.autograd import Variable
from torch.utils.checkpoint import checkpoint
from .lovasz_losses import lovasz_softmax
from ..data.dataloader import datasets
from ..config import cfg

__all__ = ['get_segmentation_loss']


class BoundaryAwareLoss(nn.CrossEntropyLoss):
    def __init__(self, aux=True, aux_weight=0.2, ignore_index=-1, alpha=1.0, beta=1.0, gamma=1.0):
        super(BoundaryAwareLoss, self).__init__(ignore_index=ignore_index)
        self.alpha = cfg.SOLVER.ALPHA
        self.beta = cfg.SOLVER.BETA
        self.gamma = cfg.SOLVER.GAMMA

    def forward(self, *inputs):
        prediction, mask = tuple(inputs)
        # b_map = list(b_map)
        inputs = tuple(list(prediction) + [mask])
        bce_loss = super(BoundaryAwareLoss, self).forward(*inputs)

        loss = bce_loss
        return dict(loss=loss)
    


class TranslabLoss(nn.CrossEntropyLoss):
    def __init__(self, aux=True, aux_weight=0.2, ignore_index=-1, **kwargs):
        super(TranslabLoss, self).__init__(ignore_index=ignore_index)
        self.aux = aux
        self.aux_weight = aux_weight

    def _aux_forward(self, *inputs, **kwargs):
        *preds, target = tuple(inputs)

        loss = super(TranslabLoss, self).forward(preds[0], target)
        for i in range(1, len(preds)):
            aux_loss = super(TranslabLoss, self).forward(preds[i], target)
            loss += self.aux_weight * aux_loss
        return loss

    def _multiple_forward(self, *inputs):
        *preds, target = tuple(inputs)
        loss = super(TranslabLoss, self).forward(preds[0], target)
        for i in range(1, len(preds)):
            loss += super(TranslabLoss, self).forward(preds[i], target)
        return loss

    def forward(self, *inputs, **kwargs):
        preds, target = tuple(inputs)
        inputs = tuple(list(preds) + [target])

        loss = dict(loss=super(TranslabLoss, self).forward(*inputs))
        return loss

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
        # print("preds, target: ", preds[0].shape, target[0].shape)
        # print(len(preds), len(target))
        # for i in range(len(preds)):
        #     print("preds: ", i, torch.unique(preds[i]))
        #     print("target: ", i, torch.unique(target[i]))
        # a=1/0
        inputs = tuple(list(preds) + [target])
        if self.aux:
            return dict(loss=self._aux_forward(*inputs))
        elif len(preds) > 1:
            # print("multiple MixSoftmaxCrossEntropyLoss")
            # a=1/0
            return dict(loss=self._multiple_forward(*inputs))
        else:
            # print("MixSoftmaxCrossEntropyLoss")
            return dict(loss=super(MixSoftmaxCrossEntropyLoss, self).forward(*inputs))


class ICNetLoss(nn.CrossEntropyLoss):
    """Cross Entropy Loss for ICNet"""
    def __init__(self, aux_weight=0.4, ignore_index=-1, **kwargs):
        super(ICNetLoss, self).__init__(ignore_index=ignore_index)
        self.aux_weight = aux_weight

    def forward(self, *inputs):
        preds, target = tuple(inputs)
        inputs = tuple(list(preds) + [target])

        pred, pred_sub4, pred_sub8, pred_sub16, target = tuple(inputs)
        target = target.unsqueeze(1).float()
        target_sub4 = F.interpolate(target, pred_sub4.size()[2:], mode='bilinear', align_corners=True).squeeze(1).long()
        target_sub8 = F.interpolate(target, pred_sub8.size()[2:], mode='bilinear', align_corners=True).squeeze(1).long()
        target_sub16 = F.interpolate(target, pred_sub16.size()[2:], mode='bilinear', align_corners=True).squeeze(
            1).long()
        loss1 = super(ICNetLoss, self).forward(pred_sub4, target_sub4)
        loss2 = super(ICNetLoss, self).forward(pred_sub8, target_sub8)
        loss3 = super(ICNetLoss, self).forward(pred_sub16, target_sub16)
        return dict(loss=loss1 + loss2 * self.aux_weight + loss3 * self.aux_weight)


class OhemCrossEntropy2d(nn.Module):
    def __init__(self, ignore_index=-1, thresh=0.7, min_kept=100000, use_weight=True, **kwargs):
        super(OhemCrossEntropy2d, self).__init__()
        self.ignore_index = ignore_index
        self.thresh = float(thresh)
        self.min_kept = int(min_kept)
        if use_weight:
            weight = torch.FloatTensor([0.8373, 0.918, 0.866, 1.0345, 1.0166, 0.9969, 0.9754,
                                        1.0489, 0.8786, 1.0023, 0.9539, 0.9843, 1.1116, 0.9037, 1.0865, 1.0955,
                                        1.0865, 1.1529, 1.0507])
            self.criterion = torch.nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)
        else:
            self.criterion = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, pred, target):
        n, c, h, w = pred.size()
        target = target.view(-1)
        valid_mask = target.ne(self.ignore_index)
        target = target * valid_mask.long()
        num_valid = valid_mask.sum()

        prob = F.softmax(pred, dim=1)
        prob = prob.transpose(0, 1).reshape(c, -1)

        if self.min_kept > num_valid:
            print("Lables: {}".format(num_valid))
        elif num_valid > 0:
            prob = prob.masked_fill_(~valid_mask, 1)
            mask_prob = prob[target, torch.arange(len(target), dtype=torch.long)]
            threshold = self.thresh
            if self.min_kept > 0:
                index = mask_prob.argsort()
                threshold_index = index[min(len(index), self.min_kept) - 1]
                if mask_prob[threshold_index] > self.thresh:
                    threshold = mask_prob[threshold_index]
            kept_mask = mask_prob.le(threshold)
            valid_mask = valid_mask * kept_mask
            target = target * kept_mask.long()

        target = target.masked_fill_(~valid_mask, self.ignore_index)
        target = target.view(n, h, w)

        return self.criterion(pred, target)


class EncNetLoss(nn.CrossEntropyLoss):
    """2D Cross Entropy Loss with SE Loss"""

    def __init__(self, aux=False, aux_weight=0.4, weight=None, ignore_index=-1, **kwargs):
        super(EncNetLoss, self).__init__(weight, None, ignore_index)
        self.se_loss = cfg.MODEL.ENCNET.SE_LOSS
        self.se_weight = cfg.MODEL.ENCNET.SE_WEIGHT
        self.nclass = datasets[cfg.DATASET.NAME].NUM_CLASS
        self.aux = aux
        self.aux_weight = aux_weight
        self.bceloss = nn.BCELoss(weight)

    def forward(self, *inputs):
        preds, target = tuple(inputs)
        inputs = tuple(list(preds) + [target])
        if not self.se_loss and not self.aux:
            return super(EncNetLoss, self).forward(*inputs)
        elif not self.se_loss:
            pred1, pred2, target = tuple(inputs)
            loss1 = super(EncNetLoss, self).forward(pred1, target)
            loss2 = super(EncNetLoss, self).forward(pred2, target)
            return dict(loss=loss1 + self.aux_weight * loss2)
        elif not self.aux:
            pred, se_pred, target = tuple(inputs)
            se_target = self._get_batch_label_vector(target, nclass=self.nclass).type_as(pred)
            loss1 = super(EncNetLoss, self).forward(pred, target)
            loss2 = self.bceloss(torch.sigmoid(se_pred), se_target)
            return dict(loss=loss1 + self.se_weight * loss2)
        else:
            pred1, se_pred, pred2, target = tuple(inputs)
            se_target = self._get_batch_label_vector(target, nclass=self.nclass).type_as(pred1)
            loss1 = super(EncNetLoss, self).forward(pred1, target)
            loss2 = super(EncNetLoss, self).forward(pred2, target)
            loss3 = self.bceloss(torch.sigmoid(se_pred), se_target)
            return dict(loss=loss1 + self.aux_weight * loss2 + self.se_weight * loss3)

    @staticmethod
    def _get_batch_label_vector(target, nclass):
        batch = target.size(0)
        tvect = Variable(torch.zeros(batch, nclass))
        for i in range(batch):
            hist = torch.histc(target[i].cpu().data.float(),
                               bins=nclass, min=0,
                               max=nclass - 1)
            vect = hist > 0
            tvect[i] = vect
        return tvect


class MixSoftmaxCrossEntropyOHEMLoss(OhemCrossEntropy2d):
    def __init__(self, aux=False, aux_weight=0.4, weight=None, ignore_index=-1, **kwargs):
        super(MixSoftmaxCrossEntropyOHEMLoss, self).__init__(ignore_index=ignore_index)
        self.aux = aux
        self.aux_weight = aux_weight
        self.bceloss = nn.BCELoss(weight)

    def _aux_forward(self, *inputs, **kwargs):
        *preds, target = tuple(inputs)

        loss = super(MixSoftmaxCrossEntropyOHEMLoss, self).forward(preds[0], target)
        for i in range(1, len(preds)):
            aux_loss = super(MixSoftmaxCrossEntropyOHEMLoss, self).forward(preds[i], target)
            loss += self.aux_weight * aux_loss
        return loss

    def forward(self, *inputs):
        preds, target = tuple(inputs)
        inputs = tuple(list(preds) + [target])
        if self.aux:
            return dict(loss=self._aux_forward(*inputs))
        else:
            return dict(loss=super(MixSoftmaxCrossEntropyOHEMLoss, self).forward(*inputs))


class LovaszSoftmax(nn.Module):
    def __init__(self, aux=True, aux_weight=0.2, ignore_index=-1, **kwargs):
        super(LovaszSoftmax, self).__init__()
        self.aux = aux
        self.aux_weight = aux_weight
        self.ignore_index = ignore_index

    def _aux_forward(self, *inputs, **kwargs):
        *preds, target = tuple(inputs)

        loss = lovasz_softmax(F.softmax(preds[0], dim=1), target, ignore=self.ignore_index)
        for i in range(1, len(preds)):
            aux_loss = lovasz_softmax(F.softmax(preds[i], dim=1), target, ignore=self.ignore_index)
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


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2, weight=None, aux=True, aux_weight=0.2, ignore_index=-1,
                 size_average=True):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index
        self.aux = aux
        self.aux_weight = aux_weight
        self.size_average = size_average
        self.ce_fn = nn.CrossEntropyLoss(weight=self.weight, ignore_index=self.ignore_index)

    def _aux_forward(self, *inputs, **kwargs):
        *preds, target = tuple(inputs)

        loss = self._base_forward(preds[0], target)
        for i in range(1, len(preds)):
            aux_loss = self._base_forward(preds[i], target)
            loss += self.aux_weight * aux_loss
        return loss

    def _base_forward(self, output, target):

        if output.dim() > 2:
            output = output.contiguous().view(output.size(0), output.size(1), -1)
            output = output.transpose(1, 2)
            output = output.contiguous().view(-1, output.size(2)).squeeze()
        if target.dim() == 4:
            target = target.contiguous().view(target.size(0), target.size(1), -1)
            target = target.transpose(1, 2)
            target = target.contiguous().view(-1, target.size(2)).squeeze()
        elif target.dim() == 3:
            target = target.view(-1)
        else:
            target = target.view(-1, 1)

        logpt = self.ce_fn(output, target)
        pt = torch.exp(-logpt)
        loss = ((1 - pt) ** self.gamma) * self.alpha * logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()

    def forward(self, *inputs, **kwargs):
        preds, target = tuple(inputs)
        inputs = tuple(list(preds) + [target])
        return dict(loss=self._aux_forward(*inputs))


class BinaryDiceLoss(nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth=1, p=2, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction

    def forward(self, predict, target, valid_mask):
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)
        valid_mask = valid_mask.contiguous().view(valid_mask.shape[0], -1)

        num = torch.sum(torch.mul(predict, target) * valid_mask, dim=1) * 2 + self.smooth
        den = torch.sum((predict.pow(self.p) + target.pow(self.p)) * valid_mask, dim=1) + self.smooth

        loss = 1 - num / den

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))


class DiceLoss(nn.Module):
    """Dice loss, need one hot encode input"""

    def __init__(self, weight=None, aux=True, aux_weight=0.4, ignore_index=-1, **kwargs):
        super(DiceLoss, self).__init__()
        self.kwargs = kwargs
        self.weight = weight
        self.ignore_index = ignore_index
        self.aux = aux
        self.aux_weight = aux_weight

    def _base_forward(self, predict, target, valid_mask):

        dice = BinaryDiceLoss(**self.kwargs)
        total_loss = 0
        predict = F.softmax(predict, dim=1)

        for i in range(target.shape[-1]):
            if i != self.ignore_index:
                dice_loss = dice(predict[:, i], target[..., i], valid_mask)
                if self.weight is not None:
                    assert self.weight.shape[0] == target.shape[1], \
                        'Expect weight shape [{}], get[{}]'.format(target.shape[1], self.weight.shape[0])
                    dice_loss *= self.weights[i]
                total_loss += dice_loss

        return total_loss / target.shape[-1]

    def _aux_forward(self, *inputs, **kwargs):
        *preds, target = tuple(inputs)
        valid_mask = (target != self.ignore_index).long()
        target_one_hot = F.one_hot(torch.clamp_min(target, 0))
        loss = self._base_forward(preds[0], target_one_hot, valid_mask)
        for i in range(1, len(preds)):
            aux_loss = self._base_forward(preds[i], target_one_hot, valid_mask)
            loss += self.aux_weight * aux_loss
        return loss

    def forward(self, *inputs):
        preds, target = tuple(inputs)
        inputs = tuple(list(preds) + [target])
        return dict(loss=self._aux_forward(*inputs))


class PointRendLoss(nn.CrossEntropyLoss):
    def __init__(self, aux=True, aux_weight=0.2, ignore_index=-1, **kwargs):
        super(PointRendLoss, self).__init__(ignore_index=ignore_index)
        self.aux = aux
        self.aux_weight = aux_weight
        self.ignore_index = ignore_index

    def forward(self, *inputs, **kwargs):
        result, gt = tuple(inputs)
        
        pred = F.interpolate(result["coarse"], gt.shape[-2:], mode="bilinear", align_corners=True)
        seg_loss = F.cross_entropy(pred, gt, ignore_index=self.ignore_index)

        gt_points = point_sample(
            gt.float().unsqueeze(1),
            result["points"],
            mode="nearest",
            align_corners=False
        ).squeeze_(1).long()
        points_loss = F.cross_entropy(result["rend"], gt_points, ignore_index=self.ignore_index)

        loss = seg_loss + points_loss

        return dict(loss=loss)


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


def get_segmentation_loss(model, use_ohem=False, **kwargs):
    if model.lower() == 'pvtv2_mit_fpt' and (use_ohem or cfg.SOLVER.LOSS_NAME not in ('', 'transcues')):
        raise ValueError('PVTV2_MIT_FPT trains with TransCuesLoss; unset SOLVER.OHEM and SOLVER.LOSS_NAME')
    if cfg.SOLVER.LOSS_NAME == 'transcues':
        # the TransCues objective for another model, e.g. PVT_FPT: the terms whose side output the model
        # does not produce (BFE head, reflection mask) are skipped
        logging.info('Use TransCues loss!')
        return TransCuesLoss(**kwargs)
    if use_ohem:
        return MixSoftmaxCrossEntropyOHEMLoss(**kwargs)
    elif cfg.SOLVER.LOSS_NAME == 'lovasz':
        logging.info('Use lovasz loss!')
        return LovaszSoftmax(**kwargs)
    elif cfg.SOLVER.LOSS_NAME == 'focal':
        logging.info('Use focal loss!')
        return FocalLoss(**kwargs)
    elif cfg.SOLVER.LOSS_NAME == 'dice':
        logging.info('Use dice loss!')
        return DiceLoss(**kwargs)
    elif cfg.SOLVER.LOSS_NAME == 'binary_dice':
        logging.info('Use binary_dice loss!')
        return BinaryDiceLoss(**kwargs)

    model = model.lower()
    if model == 'icnet':
        return ICNetLoss(**kwargs)
    elif model == 'encnet':
        return EncNetLoss(**kwargs)
    elif model == 'pointrend':
        logging.info('Use pointrend loss!')
        return PointRendLoss(**kwargs)
    elif model == 'translab':
        return TranslabLoss(**kwargs)
    elif model == 'pvtv2_mit_fpt':
        logging.info('Use TransCues loss!')
        return TransCuesLoss(**kwargs)
    else:
        # print("MixSoftmaxCrossEntropyLoss")
        # a=1/0
        return MixSoftmaxCrossEntropyLoss(**kwargs)
    # return MixSoftmaxCrossEntropyLoss(**kwargs)
