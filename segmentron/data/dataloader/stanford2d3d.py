"""Stanford2d3d Dataset."""
import os
import logging
import torch
import numpy as np
import glob
import json
from PIL import Image
from segmentron.data.dataloader.seg_data_base import SegmentationDataset
from segmentron.config import cfg
import torchvision

__FOLD__ = {
    '1_train': ['area_1', 'area_2', 'area_3', 'area_4', 'area_6'],
    '1_val': ['area_5a', 'area_5b'],
    '2_train': ['area_1', 'area_3', 'area_5a', 'area_5b', 'area_6'],
    '2_val': ['area_2', 'area_4'],
    '3_train': ['area_2', 'area_4', 'area_5a', 'area_5b'],
    '3_val': ['area_1', 'area_3', 'area_6']
}

class Stanford2d3dSegmentation(SegmentationDataset):
    # unknown (255, mapped to -1 in __getitem__), as black image pixels are; with the default the padding of the
    # uint8 mask would be class 0 (beam)
    MASK_PAD = 255
    BASE_DIR = ''
    NUM_CLASS = 13
    fold = 1

    def __init__(self, root='datasets/stanford2d3d', split='test', mode=None, transform=None, **kwargs):
        super(Stanford2d3dSegmentation, self).__init__(root, split, mode, transform, **kwargs)
        # print("Modeddddddddddddddddddddddddd: ", mode)
        root = os.path.join(self.root, self.BASE_DIR)
        assert os.path.exists(root), "Please put the data in {SEG_ROOT}/datasets/"
        self.images, self.masks = _get_stanford2d3d_pairs(root, self.fold, split)
        assert (len(self.images) == len(self.masks))
        if len(self.images) == 0:
            raise RuntimeError("Found 0 images in {}".format(os.path.join(root, split)))
        logging.info('Found {} images in the folder {}'.format(len(self.images), os.path.join(root, split)))
        # label files at the repo root
        with open(os.path.join(cfg.ROOT_PATH, 'semantic_labels.json')) as f:
            id2name = [name.split('_')[0] for name in json.load(f)] + ['<UNK>']
        with open(os.path.join(cfg.ROOT_PATH, 'name2label.json')) as f:
            name2id = json.load(f)
        self.colors = np.load(os.path.join(cfg.ROOT_PATH, 'colors.npy'))
        self.id2label = np.array([name2id[name] for name in id2name], np.uint8)

    def _mask_transform(self, mask):
        return torch.LongTensor(np.array(mask).astype('int32'))

    def _val_sync_transform_resize(self, img, mask):
        short_size = self.crop_size
        img = img.resize(short_size, Image.BICUBIC)
        mask = mask.resize(short_size, Image.NEAREST)

        # final transform
        img, mask = self._img_transform(img), self._mask_transform(mask)
        return img, mask

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert('RGB')
        if self.mode == 'test':
            img = self._img_transform(img)
            if self.transform is not None:
                img = self.transform(img)
            return img, os.path.basename(self.images[index])
        mask = Image.open(self.masks[index])
        mask = _color2id(mask, img, self.id2label)
        if self.mode == 'train':
            img, mask = self._sync_transform(img, mask, resize=True)
        elif self.mode == 'val':
            img, mask = self._val_sync_transform_resize(img, mask)
        else:
            assert self.mode == 'testval'
            img, mask = self._val_sync_transform_resize(img, mask)
        if self.transform is not None:
            img = self.transform(img)

        mask[mask == 255] = -1
        # return img, mask, os.path.basename(self.images[index])
        return img, mask, self.images[index] ##################################### get full path for saving vis

    def __len__(self):
        return len(self.images)

    @property
    def pred_offset(self):
        return 1

    @property
    def classes(self):
        """Category names."""
        return ('beam', 'board', 'bookcase', 'ceiling', 'chair',
                'clutter', 'column', 'door', 'floor', 'sofa',
                'table', 'wall', 'window')

def _get_stanford2d3d_pairs(folder, fold, mode='train'):
    '''image is jpg, label is png'''
    img_paths = []
    # print("_get_stanford2d3d_pairs: ", mode)
    if mode == 'train':
        area_ids = __FOLD__['{}_{}'.format(fold, mode)]
    elif mode == 'val':
        area_ids = __FOLD__['{}_{}'.format(fold, mode)]
    else:
        raise NotImplementedError
    for a in area_ids:
        img_paths += glob.glob(os.path.join(folder, '{}/data/rgb/*_rgb.png'.format(a)))
    img_paths = sorted(img_paths)
    # <area>/data/rgb/<name>_rgb.png -> <area>/data/semantic/<name>_semantic.png
    mask_paths = [os.path.join(os.path.dirname(os.path.dirname(p)), 'semantic',
                               os.path.basename(p)[:-len('rgb.png')] + 'semantic.png') for p in img_paths]
    # checked here rather than when a sample is loaded, possibly late in an epoch
    missing = [m for m in mask_paths if not os.path.isfile(m)]
    if missing:
        raise FileNotFoundError('{} of the {} Stanford2D3D images have no semantic mask, e.g. {}; check that every '
                                'area is fully extracted'.format(len(missing), len(mask_paths), missing[0]))
    return img_paths, mask_paths

def _color2id(mask, img, id2label):
    mask = np.array(mask, np.int32)
    unk = (mask[..., 0] != 0)
    mask = id2label[mask[..., 1] * 256 + mask[..., 2]]
    mask[unk] = 0
    # black (missing) image pixels are unknown; int32 so that channel values >= 128 do not wrap
    mask[np.array(img, np.int32).sum(2) == 0] = 0
    mask -= 1
    return Image.fromarray(mask)




if __name__ == '__main__':
    from torchvision import transforms
    import torch.utils.data as data
    import matplotlib.pyplot as plt 
    input_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.485, .456, .406), (.229, .224, .225)),])
    trainset = Stanford2d3dSegmentation(split='train', transform=input_transform)
    train_data = data.DataLoader(trainset, 2, shuffle=True, num_workers=0)
    for i, data in enumerate(train_data):
        imgs, targets, _ = data
        print(imgs.shape, targets.shape)
        if i == 0:
            img = torchvision.utils.make_grid(imgs).numpy()
            img = np.transpose(img, (1, 2, 0))
            img = img[:, :, ::-1]
            plt.imshow(img)
            plt.show()

