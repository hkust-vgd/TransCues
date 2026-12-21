"""ADE20K scene parsing (ADEChallengeData2016), supp. Table 11"""
import os
import torch
import numpy as np
import logging

from PIL import Image
from .seg_data_base import SegmentationDataset


class ADE20KSegmentation(SegmentationDataset):
    """150 classes; label 0 ('other objects') is ignored. Layout:

        datasets/ade/ADEChallengeData2016/images/{training,validation}/*.jpg
        datasets/ade/ADEChallengeData2016/annotations/{training,validation}/*.png

    'testval' returns the full-resolution image and label; SegBaseModel.evaluate applies the test resize
    (TEST.IMG_SCALE) and scores the prediction at the label resolution.
    """
    BASE_DIR = 'ADEChallengeData2016'
    NUM_CLASS = 150

    def __init__(self, root='datasets/ade', split='train', mode=None, transform=None, **kwargs):
        super(ADE20KSegmentation, self).__init__(root, split, mode, transform, **kwargs)
        root = os.path.join(self.root, self.BASE_DIR)
        assert os.path.exists(root), "Please put ADEChallengeData2016 in {}".format(self.root)
        self.images, self.mask_paths = _get_ade20k_pairs(root, self.split)
        assert (len(self.images) == len(self.mask_paths))
        if len(self.images) == 0:
            raise RuntimeError("Found 0 images in subfolders of:" + root + "\n")

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert('RGB')
        if self.mode == 'test':
            img = self._img_transform(img)
            if self.transform is not None:
                img = self.transform(img)
            return img, os.path.basename(self.images[index])
        mask = Image.open(self.mask_paths[index])
        if self.mode == 'train':
            img, mask = self._sync_transform(img, mask)
        elif self.mode == 'val':
            img, mask = self._val_sync_transform(img, mask)
        else:
            assert self.mode == 'testval'
            img, mask = self._img_transform(img), self._mask_transform(mask)
        if self.transform is not None:
            img = self.transform(img)
        return img, mask, os.path.basename(self.images[index])

    def _mask_transform(self, mask):
        # 0 (other objects, and the padding of random crops) -> -1 (ignored); classes 1..150 -> 0..149
        return torch.LongTensor(np.array(mask).astype('int32') - 1)

    def __len__(self):
        return len(self.images)

    @property
    def classes(self):
        """Category names."""
        return ('wall', 'building', 'sky', 'floor', 'tree', 'ceiling', 'road', 'bed', 'windowpane', 'grass',
                'cabinet', 'sidewalk', 'person', 'earth', 'door', 'table', 'mountain', 'plant', 'curtain', 'chair',
                'car', 'water', 'painting', 'sofa', 'shelf', 'house', 'sea', 'mirror', 'rug', 'field', 'armchair',
                'seat', 'fence', 'desk', 'rock', 'wardrobe', 'lamp', 'bathtub', 'railing', 'cushion', 'base', 'box',
                'column', 'signboard', 'chest of drawers', 'counter', 'sand', 'sink', 'skyscraper', 'fireplace',
                'refrigerator', 'grandstand', 'path', 'stairs', 'runway', 'case', 'pool table', 'pillow',
                'screen door', 'stairway', 'river', 'bridge', 'bookcase', 'blind', 'coffee table', 'toilet',
                'flower', 'book', 'hill', 'bench', 'countertop', 'stove', 'palm', 'kitchen island', 'computer',
                'swivel chair', 'boat', 'bar', 'arcade machine', 'hovel', 'bus', 'towel', 'light', 'truck',
                'tower', 'chandelier', 'awning', 'streetlight', 'booth', 'television receiver', 'airplane',
                'dirt track', 'apparel', 'pole', 'land', 'bannister', 'escalator', 'ottoman', 'bottle', 'buffet',
                'poster', 'stage', 'van', 'ship', 'fountain', 'conveyer belt', 'canopy', 'washer', 'plaything',
                'swimming pool', 'stool', 'barrel', 'basket', 'waterfall', 'tent', 'bag', 'minibike', 'cradle',
                'oven', 'ball', 'food', 'step', 'tank', 'trade name', 'microwave', 'pot', 'animal', 'bicycle',
                'lake', 'dishwasher', 'screen', 'blanket', 'sculpture', 'hood', 'sconce', 'vase', 'traffic light',
                'tray', 'ashcan', 'fan', 'pier', 'crt screen', 'plate', 'monitor', 'bulletin board', 'shower',
                'radiator', 'glass', 'clock', 'flag')


def _get_ade20k_pairs(folder, split='train'):
    subsets = {'train': ['training'], 'val': ['validation'], 'trainval': ['training', 'validation']}
    if split not in subsets:
        raise ValueError("ADE20K split must be 'train', 'val' or 'trainval' (the test images have no "
                         "labels), not {}".format(split))
    img_paths = []
    mask_paths = []
    for subset in subsets[split]:
        img_folder = os.path.join(folder, 'images', subset)
        mask_folder = os.path.join(folder, 'annotations', subset)
        for filename in sorted(os.listdir(img_folder)):
            basename, ext = os.path.splitext(filename)
            if ext.lower() != '.jpg':
                continue
            maskpath = os.path.join(mask_folder, basename + '.png')
            if os.path.isfile(maskpath):
                img_paths.append(os.path.join(img_folder, filename))
                mask_paths.append(maskpath)
            else:
                logging.warning('cannot find the mask of {}'.format(os.path.join(img_folder, filename)))
        logging.info('Found {} images in the folder {}'.format(len(img_paths), img_folder))
    return img_paths, mask_paths
