"""Base segmentation dataset"""
import os
import random
import numpy as np
import torchvision

from PIL import Image, ImageOps, ImageFilter
from ...config import cfg

__all__ = ['SegmentationDataset', 'photometric_distortion']


def photometric_distortion(img, brightness_delta=32, contrast_range=(0.5, 1.5), saturation_range=(0.5, 1.5),
                           hue_delta=18):
    """mmseg's PhotoMetricDistortion on an RGB PIL image, with the same draws and order (mmseg works on BGR
    arrays; brightness and contrast act on every channel alike and the HSV values are the same)."""
    import cv2
    a = np.array(img, dtype=np.uint8)

    def convert(x, alpha=1., beta=0.):
        return np.clip(x.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    def contrast(x):
        return convert(x, alpha=random.uniform(*contrast_range)) if random.randint(0, 1) else x

    if random.randint(0, 1):
        a = convert(a, beta=random.uniform(-brightness_delta, brightness_delta))
    mode = random.randint(0, 1)
    if mode == 1:
        a = contrast(a)
    if random.randint(0, 1):
        hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
        hsv[:, :, 1] = convert(hsv[:, :, 1], alpha=random.uniform(*saturation_range))
        a = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if random.randint(0, 1):
        hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
        # numpy's randint(-18, 18) in mmseg excludes 18
        hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + random.randint(-hue_delta, hue_delta - 1)) % 180
        a = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if mode == 0:
        a = contrast(a)
    return Image.fromarray(a)


class SegmentationDataset(object):
    """Segmentation Base Dataset"""
    # label of the padding added by the training crop. The original -1 becomes 0 in an L or P mask (Pillow clips
    # it), so the padding of most datasets is class 0: background for Trans10K-v2 and the glass/mirror datasets,
    # ignored for ADE20K and Cityscapes, whose class 0 is unlabelled.
    MASK_PAD = -1

    def __init__(self, root, split, mode, transform, base_size=520, crop_size=480):
        super(SegmentationDataset, self).__init__()
        self.root = os.path.join(cfg.ROOT_PATH, root)
        self.transform = transform
        self.split = split
        self.mode = mode if mode is not None else split
        self.base_size = base_size
        self.crop_size = self.to_tuple(crop_size)
        self.color_jitter = self._get_color_jitter()

    def to_tuple(self, size):
        # None: the loader keeps the image size (the ADE20K and Cityscapes 'testval' images)
        if size is None:
            return None
        if isinstance(size, (list, tuple)):
            return tuple(size)
        elif isinstance(size, (int, float)):
            return tuple((size, size))
        else:
            raise ValueError('Unsupport datatype: {}'.format(type(size)))

    def _get_color_jitter(self):
        color_jitter = cfg.AUG.COLOR_JITTER
        if color_jitter is None:
            return None
        if isinstance(color_jitter, (list, tuple)):
            # color jitter should be a 3-tuple/list if spec brightness/contrast/saturation
            # or 4 if also augmenting hue
            assert len(color_jitter) in (3, 4)
        else:
            # if it's a scalar, duplicate for brightness, contrast, and saturation, no hue
            color_jitter = (float(color_jitter),) * 3
        return torchvision.transforms.ColorJitter(*color_jitter)

    def _val_sync_transform(self, img, mask):
        outsize = self.crop_size
        short_size = min(outsize)
        w, h = img.size
        if w > h:
            oh = short_size
            ow = int(1.0 * w * oh / h)
        else:
            ow = short_size
            oh = int(1.0 * h * ow / w)
        img = img.resize((ow, oh), Image.BILINEAR)
        mask = mask.resize((ow, oh), Image.NEAREST)
        # center crop
        w, h = img.size
        x1 = int(round((w - outsize[1]) / 2.))
        y1 = int(round((h - outsize[0]) / 2.))
        img = img.crop((x1, y1, x1 + outsize[1], y1 + outsize[0]))
        mask = mask.crop((x1, y1, x1 + outsize[1], y1 + outsize[0]))

        # final transform
        img, mask = self._img_transform(img), self._mask_transform(mask)
        return img, mask

    def _sync_transform(self, img, mask, resize=False):
        # first resize image to fix size
        if resize:
            img = img.resize(self.crop_size, Image.BILINEAR)
            mask = mask.resize(self.crop_size, Image.NEAREST)

        # random mirror
        if cfg.AUG.MIRROR and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        # random crop
        if cfg.AUG.CROP:
            crop_size = self.crop_size
            # random scale (short edge)
            short_size = random.randint(int(self.base_size * 0.5), int(self.base_size * 2.0))
            w, h = img.size
            if h > w:
                ow = short_size
                oh = int(1.0 * h * ow / w)
            else:
                oh = short_size
                ow = int(1.0 * w * oh / h)
            img = img.resize((ow, oh), Image.BILINEAR)
            mask = mask.resize((ow, oh), Image.NEAREST)
            # pad crop
            if short_size < min(crop_size):
                padh = crop_size[0] - oh if oh < crop_size[0] else 0
                padw = crop_size[1] - ow if ow < crop_size[1] else 0
                img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
                mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=self.MASK_PAD)
            # random crop crop_size; AUG.CAT_MAX_RATIO < 1 re-draws it as mmseg's RandomCrop(cat_max_ratio)
            w, h = img.size
            x1 = random.randint(0, w - crop_size[1])
            y1 = random.randint(0, h - crop_size[0])
            if cfg.AUG.CAT_MAX_RATIO < 1.:
                for _ in range(10):
                    labels = np.asarray(self._mask_transform(
                        mask.crop((x1, y1, x1 + crop_size[1], y1 + crop_size[0]))))
                    _, cnt = np.unique(labels[labels != cfg.DATASET.IGNORE_INDEX], return_counts=True)
                    if len(cnt) > 1 and cnt.max() / cnt.sum() < cfg.AUG.CAT_MAX_RATIO:
                        break
                    x1 = random.randint(0, w - crop_size[1])
                    y1 = random.randint(0, h - crop_size[0])
            img = img.crop((x1, y1, x1 + crop_size[1], y1 + crop_size[0]))
            mask = mask.crop((x1, y1, x1 + crop_size[1], y1 + crop_size[0]))

        if cfg.AUG.PHOTOMETRIC:
            img = photometric_distortion(img)

        # gaussian blur as in PSP
        if cfg.AUG.BLUR_PROB > 0 and random.random() < cfg.AUG.BLUR_PROB:
            radius = cfg.AUG.BLUR_RADIUS if cfg.AUG.BLUR_RADIUS > 0 else random.random()
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        # color jitter
        if self.color_jitter:
            img = self.color_jitter(img)

        # final transform
        img, mask = self._img_transform(img), self._mask_transform(mask)

        return img, mask

    def _img_transform(self, img):
        return np.array(img)

    def _mask_transform(self, mask):
        return np.array(mask).astype('int32')

    @property
    def num_class(self):
        """Number of categories."""
        return self.NUM_CLASS

    @property
    def pred_offset(self):
        return 0
