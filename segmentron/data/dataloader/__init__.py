"""
This module provides data loaders and transformers for popular vision datasets.
"""
from .cityscapes import CitySegmentation
from .ade20k import ADE20KSegmentation
from .transparent11 import TransparentSegmentation
from .stanford2d3d import Stanford2d3dSegmentation
from .rgbp import RGBPDataset
from .gsds import GSDSDataset
from .trosd import TROSDDataset
from .mirror import MSDSegmentation, PMDSegmentation, RGBDMirrorSegmentation

datasets = {
    'cityscape': CitySegmentation,
    'cityscapes': CitySegmentation,
    'ade20k': ADE20KSegmentation,
    'transparent11': TransparentSegmentation,
    'stanford2d3d': Stanford2d3dSegmentation,
    'rgbp': RGBPDataset,
    'gsds': GSDSDataset,
    'trosd': TROSDDataset,
    'msd': MSDSegmentation,
    'pmd': PMDSegmentation,
    'rgbdm': RGBDMirrorSegmentation,
}

# binary glass/mirror benchmarks, evaluated with segmentron.utils.binary_metrics
BINARY_DATASETS = ('gsds', 'rgbp', 'msd', 'pmd', 'rgbdm')

# (validation split, test split) per dataset; the others have no validation split and are tested on 'test'.
# Stanford2D3D fold 1 is evaluated on its 'val' split (area 5a and 5b). ADE20K and Cityscapes report the
# 'val' split (their test labels are not public).
EVAL_SPLITS = {
    'transparent11': ('val', 'test'),
    'stanford2d3d': (None, 'val'),
    'ade20k': (None, 'val'),
    'cityscape': (None, 'val'),
    'cityscapes': (None, 'val'),
}


def get_eval_splits(name):
    return EVAL_SPLITS.get(name.lower(), (None, 'test'))


def get_segmentation_dataset(name, **kwargs):
    """Segmentation Datasets"""
    return datasets[name.lower()](**kwargs)
