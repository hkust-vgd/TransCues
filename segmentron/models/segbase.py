"""Base Model for Semantic Segmentation"""
import math
import numbers
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import get_segmentation_backbone
from ..data.dataloader import datasets
from ..modules import get_norm
from ..config import cfg
__all__ = ['SegBaseModel']


class SegBaseModel(nn.Module):
    r"""Base Model for Semantic Segmentation
    """
    def __init__(self, need_backbone=True):
        super(SegBaseModel, self).__init__()
        self.nclass = datasets[cfg.DATASET.NAME].NUM_CLASS
        self.aux = cfg.SOLVER.AUX
        self.norm_layer = get_norm(cfg.MODEL.BN_TYPE)
        self.backbone = None
        self.encoder = None
        if need_backbone:
            self.get_backbone()

    def get_backbone(self):
        self.backbone = cfg.MODEL.BACKBONE.lower()
        self.encoder = get_segmentation_backbone(self.backbone, self.norm_layer)

    def base_forward(self, x):
        """forwarding backbone network"""
        c1, c2, c3, c4 = self.encoder(x)
        return c1, c2, c3, c4

    def demo(self, x):
        pred = self.forward(x)
        if self.aux:
            pred = pred[0]
        return pred

    def evaluate(self, image):
        """Test-time scores at the input resolution: the input is resized (TEST.IMG_SCALE, TEST.SCALES),
        optionally flipped (TEST.FLIP), and processed whole (zero-padded to TEST.CROP_SIZE if set) or with a
        sliding window (TEST.SLIDE_CROP), and each pass is resized back. One pass returns its logits. Several
        passes average their softmax probabilities, as mmseg's aug_test does, and return the log of the average,
        whose argmax and softmax are those of the averaged probabilities."""
        scales = cfg.TEST.SCALES
        flip = cfg.TEST.FLIP
        crop_size = _to_tuple(cfg.TEST.CROP_SIZE) if cfg.TEST.CROP_SIZE else None
        batch, _, h, w = image.shape
        base_size = max(h, w)
        if cfg.TEST.IMG_SCALE:
            # mmseg's Resize(img_scale=(long, short), keep_ratio=True), e.g. (2048, 512) for ADE20K
            long_edge, short_edge = cfg.TEST.IMG_SCALE
            base_size *= min(long_edge / max(h, w), short_edge / min(h, w))
        logits, prob_sum, passes = None, 0., 0
        for scale in scales:
            long_size = int(math.ceil(base_size * scale))
            if h > w:
                height = long_size
                width = int(1.0 * w * long_size / h + 0.5)
            else:
                width = long_size
                height = int(1.0 * h * long_size / w + 0.5)
            if cfg.TEST.SIZE_DIVISOR:
                # PVTv2-Seg's AlignResize: stretch each side up to a multiple of the divisor
                d = cfg.TEST.SIZE_DIVISOR
                height, width = int(math.ceil(height / d)) * d, int(math.ceil(width / d)) * d

            # resize image to current size
            cur_img = _resize_image(image, height, width)
            if cfg.TEST.SLIDE_CROP:
                outputs = [self.slide_inference(cur_img)]
                if flip:
                    outputs.append(_flip_image(self.slide_inference(_flip_image(cur_img))))
            else:
                if crop_size is not None:
                    assert crop_size[0] >= h and crop_size[1] >= w
                    crop_size_scaled = (int(math.ceil(crop_size[0] * scale)),
                                        int(math.ceil(crop_size[1] * scale)))
                    cur_img = _pad_image(cur_img, crop_size_scaled)
                outputs = [self.forward(cur_img)[0][..., :height, :width]]
                if flip:
                    outputs.append(_flip_image(self.forward(_flip_image(cur_img))[0])[..., :height, :width])
            for o in outputs:
                # one full-resolution map at a time: a running sum of the probabilities, plus the first logits
                o = _resize_image(o, h, w)
                logits = o if logits is None else logits
                prob_sum = prob_sum + F.softmax(o.float(), dim=1)
                passes += 1

        if passes == 1:
            return logits
        return (prob_sum / passes).clamp(min=1e-12).log()

    def slide_inference(self, image):
        """Logits of overlapping TEST.SLIDE_CROP windows every TEST.SLIDE_STRIDE pixels (default: the crop
        size), averaged where they overlap, as mmseg's 'slide' test mode. Windows are clipped to the image."""
        crop_h, crop_w = _to_tuple(cfg.TEST.SLIDE_CROP)
        stride_h, stride_w = _to_tuple(cfg.TEST.SLIDE_STRIDE or cfg.TEST.SLIDE_CROP)
        batch, _, h, w = image.shape
        rows = max(h - crop_h + stride_h - 1, 0) // stride_h + 1
        cols = max(w - crop_w + stride_w - 1, 0) // stride_w + 1
        logits = image.new_zeros((batch, self.nclass, h, w))
        count = image.new_zeros((1, 1, h, w))
        for row in range(rows):
            for col in range(cols):
                y2 = min(row * stride_h + crop_h, h)
                x2 = min(col * stride_w + crop_w, w)
                y1 = max(y2 - crop_h, 0)
                x1 = max(x2 - crop_w, 0)
                logits[:, :, y1:y2, x1:x2] += self.forward(image[:, :, y1:y2, x1:x2])[0]
                count[:, :, y1:y2, x1:x2] += 1
        return logits / count


def _resize_image(img, h, w):
    # align_corners=False as mmseg, whose ADE20K/Cityscapes test protocol TEST.IMG_SCALE reproduces; a resize to
    # the same size is the identity either way
    if tuple(img.shape[2:]) == (h, w):
        return img
    return F.interpolate(img, size=[h, w], mode='bilinear', align_corners=False)


def _pad_image(img, crop_size):
    b, c, h, w = img.shape
    assert(c == 3)
    padh = crop_size[0] - h if h < crop_size[0] else 0
    padw = crop_size[1] - w if w < crop_size[1] else 0
    if padh == 0 and padw == 0:
        return img
    # F.pad lists the last dimension (width) first
    img_pad = F.pad(img, (0, padw, 0, padh))

    # TODO clean this code
    # mean = cfg.DATASET.MEAN
    # std = cfg.DATASET.STD
    # pad_values = -np.array(mean) / np.array(std)
    # img_pad = torch.zeros((b, c, h + padh, w + padw)).to(img.device)
    # for i in range(c):
    #     # print(img[:, i, :, :].unsqueeze(1).shape)
    #     img_pad[:, i, :, :] = torch.squeeze(
    #         F.pad(img[:, i, :, :].unsqueeze(1), (0, padh, 0, padw),
    #               'constant', value=pad_values[i]), 1)
    # assert(img_pad.shape[2] >= crop_size[0] and img_pad.shape[3] >= crop_size[1])

    return img_pad


def _crop_image(img, h0, h1, w0, w1):
    return img[:, :, h0:h1, w0:w1]


def _flip_image(img):
    assert(img.ndim == 4)
    return img.flip((3))


def _to_tuple(size):
    if isinstance(size, (list, tuple)):
        assert len(size), 'Expect eval crop size contains two element, ' \
                          'but received {}'.format(len(size))
        return tuple(size)
    elif isinstance(size, numbers.Number):
        return tuple((size, size))
    else:
        raise ValueError('Unsupport datatype: {}'.format(type(size)))
