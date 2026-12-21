"""GSD-S glass surface dataset (RGB only): datasets/GSD-S/{train,test}/{images,masks}/."""
from .binary_folder import BinaryFolderSegmentation


class GSDSDataset(BinaryFolderSegmentation):
    CLASSES = ('Background', 'Glass')

    def __init__(self, root='datasets/GSD-S', split='test', mode=None, transform=None, **kwargs):
        super(GSDSDataset, self).__init__(root, split, mode, transform, **kwargs)
