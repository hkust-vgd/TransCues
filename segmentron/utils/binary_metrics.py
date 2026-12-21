"""Metrics of the binary glass and mirror benchmarks (GSD-S, RGB-P, MSD, PMD, RGBD-Mirror; supp. Sec. 2.3).

Every metric is computed per image and averaged over the images, as in the glass/mirror detection
literature:
    iou        IoU of the prediction binarised at 0.5 (supp. Eq. 1), the 'IoU'/'mIoU' columns
    fbw        weighted F-measure F_beta^w of Margolin et al. (CVPR 2014), beta^2 = 0.3 (the supplement's
               "beta = 0.3", read as the beta^2 = 0.3 of salient-object detection)
    fbw_beta1  the same with beta^2 = 1, the default of the original WFb.m
    max_fb     max F-measure (beta^2 = 0.3) of the mean precision/recall curves over 256 thresholds
    mae        mean absolute error of the foreground probability (supp. Eq. 2)
    ber        balance error rate in percent (supp. Eq. 3)
    mae_legacy an alternative MAE, whose uint8 arithmetic gives (255 * FN + FP) / (H * W) / 100 per image;
               only for comparison with numbers computed that way
    fb_legacy  an alternative 'f1': max F-measure (beta^2 = 0.3) of the 0/1 prediction maps, i.e. of the
               prediction binarised at 0.5
"""
import numpy as np
import torch
from scipy.ndimage import convolve, distance_transform_edt

from .distributed import all_reduce_sum

__all__ = ['BinaryMetrics', 'weighted_fmeasure']

_EPS = np.finfo(np.float64).eps
_KEYS = ('iou', 'mae', 'ber', 'fbw', 'fbw_beta1', 'mae_legacy')
_LEGACY_EPS = 1e-4


def _matlab_gaussian(shape=(7, 7), sigma=5):
    """fspecial('gaussian', shape, sigma)"""
    m, n = [(s - 1) / 2. for s in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2. * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h / h.sum()


_GAUSSIAN = _matlab_gaussian()


def weighted_fmeasure(pred, gt, beta2=1.0):
    """F_beta^w (port of WFb.m by Margolin et al.). pred: float array in [0, 1], gt: bool array."""
    if not gt.any():
        return 0.
    # distance from every pixel to its nearest GT pixel, and that pixel's index
    dst, idx = distance_transform_edt(~gt, return_indices=True)
    # pixel dependency
    e = np.abs(pred - gt)
    et = e.copy()
    et[~gt] = et[idx[0][~gt], idx[1][~gt]]
    ea = convolve(et, _GAUSSIAN, mode='constant', cval=0.)
    min_e_ea = np.where(gt & (ea < e), ea, e)
    # pixel importance
    b = np.where(gt, 1., 2. - np.exp(np.log(0.5) / 5. * dst))
    ew = min_e_ea * b
    tpw = gt.sum() - ew[gt].sum()
    fpw = ew[~gt].sum()
    r = 1. - ew[gt].mean()
    p = tpw / (tpw + fpw + _EPS)
    return (1. + beta2) * r * p / (r + beta2 * p + _EPS)


class BinaryMetrics(object):
    """Accumulates the per-image binary metrics; with distributed=True, get() sums over all processes."""

    def __init__(self, distributed=False, weighted_f=True):
        self.distributed = distributed
        self.weighted_f = weighted_f
        self.reset()

    def reset(self):
        self.count = 0
        self.sums = dict((k, 0.) for k in _KEYS)
        self.precision = np.zeros(256)
        self.recall = np.zeros(256)
        # precision/recall of the binarised map at threshold 0 (everything positive) and above 0
        self.pr_legacy = np.zeros(4)

    def update(self, prob, target):
        """prob: (B, H, W) foreground probabilities; target: (B, H, W) labels (1 = glass/mirror)."""
        prob = prob.detach().float().cpu().numpy().astype(np.float64)
        target = target.detach().cpu().numpy()
        for p, t in zip(prob, target):
            self.update_numpy(p, t == 1)

    def update_numpy(self, prob, gt):
        """prob: (H, W) foreground probabilities; gt: (H, W) bool mask."""
        self._update_one(np.clip(prob.astype(np.float64), 0., 1.), gt.astype(bool))

    def _update_one(self, p, g):
        n = float(g.size)
        b = p >= 0.5
        tp = float((b & g).sum())
        fp = float((b & ~g).sum())
        fn = float((~b & g).sum())
        tn = n - tp - fp - fn
        num_p, num_n = tp + fn, tn + fp
        self.sums['iou'] += tp / (tp + fp + fn) if tp + fp + fn > 0 else 1.
        self.sums['mae'] += float(np.abs(p - g).mean())
        if num_p > 0 and num_n > 0:
            ber = 1. - 0.5 * (tp / num_p + tn / num_n)
        else:
            ber = 1. - (tp / num_p if num_p > 0 else tn / num_n)
        self.sums['ber'] += 100. * ber
        self.sums['mae_legacy'] += (255. * fn + fp) / n / 100.
        if self.weighted_f:
            self.sums['fbw'] += weighted_fmeasure(p, g, beta2=0.3)
            self.sums['fbw_beta1'] += weighted_fmeasure(p, g, beta2=1.0)
        # precision/recall at the 256 thresholds t/255 (prediction >= threshold)
        q = np.round(p * 255).astype(np.int64)
        tps = np.bincount(q[g], minlength=256)[::-1].cumsum()[::-1]
        fps = np.bincount(q[~g], minlength=256)[::-1].cumsum()[::-1]
        self.precision += tps / np.maximum(tps + fps, 1)
        self.recall += tps / max(num_p, 1.)
        e = _LEGACY_EPS
        self.pr_legacy += [(num_p + e) / (n + e), (num_p + e) / (num_p + e),
                           (tp + e) / (tp + fp + e), (tp + e) / (num_p + e)]
        self.count += 1

    def merge(self, other):
        """Adds the images accumulated by another BinaryMetrics (e.g. from a worker process)."""
        self.count += other.count
        for k in _KEYS:
            self.sums[k] += other.sums[k]
        self.precision += other.precision
        self.recall += other.recall
        self.pr_legacy += other.pr_legacy

    def get(self):
        stats = np.concatenate([[self.count], [self.sums[k] for k in _KEYS], self.precision, self.recall,
                                self.pr_legacy])
        if self.distributed:
            stats = all_reduce_sum(torch.from_numpy(stats)).numpy()
        count = max(stats[0], 1.)
        result = dict((k, stats[1 + i] / count) for i, k in enumerate(_KEYS))
        if not self.weighted_f:
            result.pop('fbw')
            result.pop('fbw_beta1')
        precision = stats[1 + len(_KEYS):1 + len(_KEYS) + 256] / count
        recall = stats[1 + len(_KEYS) + 256:1 + len(_KEYS) + 512] / count
        result['max_fb'] = float(np.max(1.3 * precision * recall / (0.3 * precision + recall + _EPS)))
        p0, r0, p1, r1 = stats[1 + len(_KEYS) + 512:] / count
        result['fb_legacy'] = float(max(1.3 * p0 * r0 / (0.3 * p0 + r0), 1.3 * p1 * r1 / (0.3 * p1 + r1)))
        result['count'] = int(stats[0])
        return result
