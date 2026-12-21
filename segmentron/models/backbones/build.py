import os
import re
import torch
import logging
import torch.utils.model_zoo as model_zoo

from ...utils.download import download
from ...utils.registry import Registry
from ...config import cfg

BACKBONE_REGISTRY = Registry("BACKBONE")
BACKBONE_REGISTRY.__doc__ = """
Registry for backbone, i.e. resnet.

The registered object will be called with `obj()`
and expected to return a `nn.Module` object.
"""

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
    'resnet50c': 'https://github.com/LikeLy-Journey/SegmenTron/releases/download/v0.1.0/resnet50-25c4b509.pth',
    'resnet101c': 'https://github.com/LikeLy-Journey/SegmenTron/releases/download/v0.1.0/resnet101-2a57e44d.pth',
    'resnet152c': 'https://github.com/LikeLy-Journey/SegmenTron/releases/download/v0.1.0/resnet152-0d43d698.pth',
    'xception65': 'https://github.com/LikeLy-Journey/SegmenTron/releases/download/v0.1.0/tf-xception65-270e81cf.pth',
    'hrnet_w18_small_v1': 'https://github.com/LikeLy-Journey/SegmenTron/releases/download/v0.1.0/hrnet-w18-small-v1-08f8ae64.pth',
    'mobilenet_v2': 'https://github.com/LikeLy-Journey/SegmenTron/releases/download/v0.1.0/mobilenetV2-15498621.pth',
}


# backbones whose ImageNet checkpoints must match the model exactly (apart from the tensors below)
_STRICT_BACKBONES = ('mit_', 'pvt_', 'davit_', 'focalnet_')
# the ImageNet classifier and the final norm before it (DaViT 'norms', FocalNet 'norm')
_CLASSIFIER_KEYS = ('head.', 'norm.', 'norms.')


def _expected_unused(backbone, key):
    """Checkpoint tensors that are left out on purpose: the classifier (and PVTv1's class token), and the stage-2
    blocks after the 4th, which the '_paper' PVTv2 variants drop from the official B4/B5 checkpoints."""
    if key.startswith(_CLASSIFIER_KEYS) or key == 'cls_token':
        return True
    return backbone.endswith('_paper') and re.match(r'block2\.([4-9]|\d\d+)\.', key) is not None


def _load_state_dict(path):
    if path.endswith('.safetensors'):
        from safetensors.torch import load_file
        return load_file(path)
    state_dict = torch.load(path, map_location='cpu')
    for key in ('state_dict', 'model'):
        if key in state_dict and isinstance(state_dict[key], dict):
            state_dict = state_dict[key]
    # checkpoints saved from DistributedDataParallel prefix every key with 'module.'
    return dict((k[len('module.'):] if k.startswith('module.') else k, v) for k, v in state_dict.items())


def load_backbone_pretrained(model, backbone):
    if cfg.PHASE == 'train' and cfg.TRAIN.BACKBONE_PRETRAINED and (not cfg.TRAIN.PRETRAINED_MODEL_PATH):
        path = cfg.TRAIN.BACKBONE_PRETRAINED_PATH
        # resolve relative paths against the repo root, like the dataset roots
        if path and not os.path.isabs(path) and cfg.ROOT_PATH:
            path = os.path.join(cfg.ROOT_PATH, path)
        if path and os.path.isfile(path):
            logging.info('Load backbone pretrained model from {}'.format(path))
            state_dict = _load_state_dict(path)
            # DaViT and FocalNet also accept timm checkpoints, which they map to the official key names
            if hasattr(model, 'convert_pretrained'):
                state_dict = model.convert_pretrained(state_dict)
            msg = model.load_state_dict(state_dict, strict=False)
            logging.info(msg)
            # strict=False would silently train from scratch if the checkpoint keys do not match
            model_keys = model.state_dict().keys()
            loaded = len(model_keys) - len(msg.missing_keys)
            logging.info('Loaded {}/{} backbone tensors from {}'.format(loaded, len(model_keys), path))
            if loaded < 0.9 * len(model_keys):
                raise RuntimeError('Backbone checkpoint {} matches only {}/{} tensors; check that it is the '
                                   'ImageNet checkpoint for {}'.format(path, loaded, len(model_keys), backbone))
            # the ImageNet classifier (and PVTv1's class token) is never used; anything else is reported
            unused = [k for k in msg.unexpected_keys if not (k.startswith(_CLASSIFIER_KEYS) or k == 'cls_token')]
            if unused:
                blocks = sorted({'.'.join(k.split('.')[:2]) for k in unused})
                logging.warning('{} checkpoint tensors are not used by {}: {}'.format(
                    len(unused), backbone, ', '.join(blocks)))
            # PVTv2 B1-B4 (like PVTv1, DaViT-T/S and FocalNet-T/S) share their widths, so a deeper variant's checkpoint
            # also loads completely into a shallower model; only the tensors left out on purpose are allowed
            stray = [k for k in unused if not _expected_unused(backbone, k)]
            if backbone.startswith(_STRICT_BACKBONES) and stray:
                raise RuntimeError('Backbone checkpoint {} has {} tensors that {} does not use (e.g. {}); it is '
                                   'probably the checkpoint of another variant'.format(
                                       path, len(stray), backbone, stray[0]))
        elif path:
            raise FileNotFoundError('TRAIN.BACKBONE_PRETRAINED_PATH {} does not exist. Download the ImageNet '
                                    'checkpoint, or set TRAIN.BACKBONE_PRETRAINED False to train from '
                                    'scratch'.format(path))
        elif backbone not in model_urls:
            logging.warning('{} has no pretrained model; the backbone is trained from scratch'.format(backbone))
            return
        else:
            logging.info('load backbone pretrained model from url..')
            try:
                msg = model.load_state_dict(model_zoo.load_url(model_urls[backbone]), strict=False)
            except Exception as e:
                logging.warning(e)
                logging.info('Use torch download failed, try custom method!')
                
                msg = model.load_state_dict(torch.load(download(model_urls[backbone], 
                        path=os.path.join(torch.hub._get_torch_home(), 'checkpoints'))), strict=False)
            logging.info(msg)



def get_segmentation_backbone(backbone, norm_layer=torch.nn.BatchNorm2d):
    """
    Built the backbone model, defined by `cfg.MODEL.BACKBONE`.
    """
    model = BACKBONE_REGISTRY.get(backbone)(norm_layer)
    load_backbone_pretrained(model, backbone)
    if cfg.TRAIN.GRAD_CHECKPOINT:
        if not hasattr(model, 'grad_checkpoint'):
            raise ValueError('TRAIN.GRAD_CHECKPOINT is implemented for the PVTv2/MiT backbones only, not {}'.format(backbone))
        model.grad_checkpoint = True
        logging.info('Gradient checkpointing of the {} blocks is on'.format(backbone))
    return model