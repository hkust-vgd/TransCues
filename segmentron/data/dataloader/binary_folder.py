"""Folder datasets of the glass and mirror benchmarks.

Images in <root>/<split>/<image dir>/ are paired with the masks in the sibling <mask dir>/ by name:
<name>.png, <name>_mask.png or <id>_mask.png (RGB-P: 0001_xxx.tiff -> 0001_mask.png). Image folders are
searched recursively, so test sets split into sub-folders per source (e.g. PMD) also work. Each mask must belong
to one image: when several images match a mask, the *_rgb one is kept (RGB-P's polarization images are not used);
otherwise the folder is ambiguous and loading stops.
"""
import os
import logging
import numpy as np

import torch
from PIL import Image
from .seg_data_base import SegmentationDataset

_IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def _match_mask(stem, masks):
    for name in (stem, stem + '_mask', stem.split('_')[0] + '_mask'):
        if name in masks:
            return masks[name]
    return None


def find_pairs(split_root, image_dirs, mask_dirs):
    pairs, unmatched, used_mask_dirs = [], 0, set()
    for dirpath, _, filenames in os.walk(split_root, followlinks=True):
        if os.path.basename(dirpath) not in image_dirs:
            continue
        parent = os.path.dirname(dirpath)
        mask_dir = next((os.path.join(parent, d) for d in mask_dirs if os.path.isdir(os.path.join(parent, d))), None)
        if mask_dir is None:
            continue
        used_mask_dirs.add(os.path.basename(mask_dir))
        masks = dict((os.path.splitext(f)[0], os.path.join(mask_dir, f)) for f in os.listdir(mask_dir))
        for f in filenames:
            stem, ext = os.path.splitext(f)
            if ext.lower() not in _IMAGE_EXTS:
                continue
            mask = _match_mask(stem, masks)
            if mask is None:
                unmatched += 1
            else:
                pairs.append((os.path.join(dirpath, f), mask))
    if unmatched:
        logging.warning('{} images in {} have no mask and are skipped'.format(unmatched, split_root))
    if used_mask_dirs:
        logging.info('Masks of {} are read from the folders named {}'.format(split_root, sorted(used_mask_dirs)))
    return _one_image_per_mask(pairs, split_root)


def _one_image_per_mask(pairs, split_root):
    by_mask = {}
    for img, mask in pairs:
        by_mask.setdefault(mask, []).append(img)
    kept_rgb = 0
    for mask, imgs in by_mask.items():
        if len(imgs) == 1:
            continue
        rgb = [i for i in imgs if os.path.splitext(os.path.basename(i))[0].lower().endswith('_rgb')]
        if len(rgb) != 1:
            raise ValueError('{} images in {} match the mask {} ({}); keep one image per mask'.format(
                len(imgs), split_root, mask, ', '.join(os.path.basename(i) for i in imgs[:4])))
        by_mask[mask] = rgb
        kept_rgb += 1
    if kept_rgb:
        logging.warning('{} masks in {} match several images; only their *_rgb images are used'.format(
            kept_rgb, split_root))
    pairs = sorted((img, mask) for mask, imgs in by_mask.items() for img in imgs)
    # the same file name in two image folders (e.g. an aggregate test folder next to per-source ones)
    names = {}
    for img, _ in pairs:
        names.setdefault(os.path.basename(img), []).append(img)
    repeated = [v for v in names.values() if len(v) > 1]
    if repeated:
        logging.warning('{} image names occur in several folders of {} (e.g. {}); each copy is used'.format(
            len(repeated), split_root, ', '.join(repeated[0][:2])))
    return pairs


def binary_mask(path):
    """0/1 mask from a binary PNG stored as 0/255 or 0/1, in L, P, 1-bit or RGB mode (an alpha channel is
    ignored)."""
    img = Image.open(path)
    m = np.array(img)
    if img.mode in ('LA', 'PA'):
        m = m[..., 0]
    elif m.ndim == 3:
        m = m[..., :3].max(axis=2)
    return Image.fromarray((m > (127 if m.max() > 1 else 0)).astype(np.uint8))


class BinaryFolderSegmentation(SegmentationDataset):
    NUM_CLASS = 2
    IMAGE_DIRS = ('image', 'images', 'img', 'imgs', 'rgb')
    MASK_DIRS = ('mask', 'masks', 'mask_single', 'gt', 'GT', 'label', 'labels')
    CLASSES = ('Background', 'Glass')

    def __init__(self, root, split='test', mode=None, transform=None, **kwargs):
        super(BinaryFolderSegmentation, self).__init__(root, split, mode, transform, **kwargs)
        split_root = os.path.join(self.root, split)
        if not os.path.isdir(split_root):
            raise RuntimeError('{} does not exist; please put the data in {}/<split>/'.format(split_root, self.root))
        self.imgs = find_pairs(split_root, self.IMAGE_DIRS, self.MASK_DIRS)
        if not self.imgs:
            raise RuntimeError('Found no image/mask pairs in {} (expected sub-folders {} and {})'.format(
                split_root, '|'.join(self.IMAGE_DIRS), '|'.join(self.MASK_DIRS)))
        logging.info('Found {} images in the folder {}'.format(len(self.imgs), split_root))

    def _load_mask(self, path):
        return binary_mask(path)

    def _mask_transform(self, mask):
        return torch.LongTensor(np.array(mask).astype('int32'))

    def _val_sync_transform_resize(self, img, mask):
        img = img.resize(self.crop_size, Image.BILINEAR)
        mask = mask.resize(self.crop_size, Image.NEAREST)
        return self._img_transform(img), self._mask_transform(mask)

    def __getitem__(self, index):
        img_path, mask_path = self.imgs[index]
        img = Image.open(img_path).convert('RGB')
        mask = self._load_mask(mask_path)
        if self.mode == 'train':
            img, mask = self._sync_transform(img, mask, resize=True)
        else:
            # validation and test are deterministic (no random flip)
            img, mask = self._val_sync_transform_resize(img, mask)
        if self.transform is not None:
            img = self.transform(img)
        return img, mask, os.path.basename(img_path)

    def __len__(self):
        return len(self.imgs)

    @property
    def pred_offset(self):
        return 1

    @property
    def classes(self):
        """Category names."""
        return self.CLASSES
