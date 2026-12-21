"""Binary mirror datasets (RGB only): datasets/{MSD,PMD,RGBD-Mirror}/{train,test}/{image,mask}/."""
from .binary_folder import BinaryFolderSegmentation


class MSDSegmentation(BinaryFolderSegmentation):
    CLASSES = ('Background', 'Mirror')

    def __init__(self, root='datasets/MSD', split='test', mode=None, transform=None, **kwargs):
        super(MSDSegmentation, self).__init__(root, split, mode, transform, **kwargs)


class PMDSegmentation(BinaryFolderSegmentation):
    CLASSES = ('Background', 'Mirror')

    def __init__(self, root='datasets/PMD', split='test', mode=None, transform=None, **kwargs):
        super(PMDSegmentation, self).__init__(root, split, mode, transform, **kwargs)


class RGBDMirrorSegmentation(BinaryFolderSegmentation):
    CLASSES = ('Background', 'Mirror')
    # the release's masks are in mask_single/; prefer it to any other mask folder next to it
    MASK_DIRS = ('mask_single',) + tuple(d for d in BinaryFolderSegmentation.MASK_DIRS if d != 'mask_single')

    def __init__(self, root='datasets/RGBD-Mirror', split='test', mode=None, transform=None, **kwargs):
        super(RGBDMirrorSegmentation, self).__init__(root, split, mode, transform, **kwargs)
