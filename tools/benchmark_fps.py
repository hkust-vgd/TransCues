"""Inference speed of the configured models (supp. Fig. 7: 512x512 input, batch size 1).

    python tools/benchmark_fps.py configs/transcues/trans10kv2_pvt_t.yaml configs/transcues/trans10kv2_b1.yaml

The weights are random unless the config's TEST.TEST_MODEL_PATH exists; the speed does not depend on them.
Each model runs --warmup untimed iterations and then --iters timed ones. A forward pass includes the
upsampling of the prediction to the input size, as in evaluation. Options after --opts override every config.
"""
import os
import sys
import copy
import time
import argparse
import logging

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.insert(0, root_path)

import torch
from tabulate import tabulate
from segmentron.config import cfg
from segmentron.models.model_zoo import get_segmentation_model


def _snapshot(d):
    return dict((k, _snapshot(v) if isinstance(v, dict) else copy.deepcopy(v)) for k, v in d.items())


def _sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def gflops(model, size):
    try:
        from thop import profile
    except ImportError:
        return float('nan')
    with torch.no_grad():
        flops, _ = profile(copy.deepcopy(model), inputs=(torch.randn(1, 3, size, size),), verbose=False)
    return flops / 1e9


def measure(model, device, size, batch, warmup, iters, amp):
    x = torch.randn(batch, 3, size, size, device=device)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=amp):
        for _ in range(warmup):
            model(x)
        _sync(device)
        start = time.perf_counter()
        for _ in range(iters):
            model(x)
        _sync(device)
    elapsed = time.perf_counter() - start
    return iters * batch / elapsed, 1000. * elapsed / iters


def main():
    parser = argparse.ArgumentParser(description='Inference speed (FPS) of segmentation configs')
    parser.add_argument('configs', nargs='+', help='config files')
    parser.add_argument('--size', type=int, default=512, help='input height and width')
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--iters', type=int, default=200)
    parser.add_argument('--amp', action='store_true', help='mixed precision (the paper does not use it)')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--opts', nargs=argparse.REMAINDER, default=[], help='config overrides, KEY VALUE ...')
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    device = 'cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu'
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
        print('GPU: {}'.format(torch.cuda.get_device_name(0)))
    else:
        print('CPU ({} threads)'.format(torch.get_num_threads()))
    print('input {0}x{0}, batch {1}, {2} timed iterations after {3} warm-up{4}'.format(
        args.size, args.batch, args.iters, args.warmup, ', mixed precision' if args.amp else ''))

    defaults = _snapshot(cfg)
    rows = []
    for path in args.configs:
        cfg.set_immutable(False)
        cfg.update_from_other_cfg(defaults)
        cfg.update_from_file(path)
        cfg.update_from_list(args.opts)
        cfg.PHASE = 'test'
        cfg.ROOT_PATH = root_path
        cfg.TRAIN.BACKBONE_PRETRAINED = False
        cfg.TRAIN.BASE_SIZE = args.size
        trained = os.path.isfile(cfg.TEST.TEST_MODEL_PATH)
        if not trained:
            cfg.TEST.TEST_MODEL_PATH = ''

        model = get_segmentation_model().eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        flops = gflops(model, args.size)
        model = model.to(device)
        if device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        fps, ms = measure(model, device, args.size, args.batch, args.warmup, args.iters, args.amp)
        memory = torch.cuda.max_memory_allocated() / 2 ** 30 if device == 'cuda' else float('nan')
        rows.append([os.path.basename(path), cfg.MODEL.MODEL_NAME, cfg.MODEL.BACKBONE, flops, params,
                     ms, fps, memory, 'trained' if trained else 'random'])
        del model

    print(tabulate(rows, ['config', 'model', 'backbone', 'GFLOPs', 'MParams', 'ms / batch', 'FPS',
                          'peak GiB', 'weights'], floatfmt='.2f'))


if __name__ == '__main__':
    main()
