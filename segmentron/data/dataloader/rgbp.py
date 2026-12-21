"""RGBP-Glass dataset (RGB only): datasets/RGB-P/{train,test}/{image,mask}/, NNNN_xxx.tiff -> NNNN_mask.png."""
from .binary_folder import BinaryFolderSegmentation


class RGBPDataset(BinaryFolderSegmentation):
    CLASSES = ('Background', 'Glass')

    def __init__(self, root='datasets/RGB-P', split='test', mode=None, transform=None, **kwargs):
        super(RGBPDataset, self).__init__(root, split, mode, transform, **kwargs)
