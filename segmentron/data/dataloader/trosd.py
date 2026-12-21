"""TROSD (RGB only): datasets/TROSD/{train,test}/{rgb,mask}/, masks hold the class ids 0/1/2."""
import numpy as np

from PIL import Image
from .binary_folder import BinaryFolderSegmentation


class TROSDDataset(BinaryFolderSegmentation):
    NUM_CLASS = 3
    IMAGE_DIRS = ('rgb', 'image', 'images')
    MASK_DIRS = ('mask', 'masks', 'label', 'labels', 'gt')
    CLASSES = ('Background', 'Glass', 'Mirror')

    def __init__(self, root='datasets/TROSD', split='test', mode=None, transform=None, **kwargs):
        super(TROSDDataset, self).__init__(root, split, mode, transform, **kwargs)

    def _load_mask(self, path):
        m = np.array(Image.open(path))
        if m.ndim != 2 or m.max() >= self.NUM_CLASS:
            raise ValueError('{}: TROSD masks must be single-channel class ids 0/1/2, found values {}; convert the '
                             'release masks first'.format(path, np.unique(m)[:10]))
        return Image.fromarray(m.astype(np.uint8))
