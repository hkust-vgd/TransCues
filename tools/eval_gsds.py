"""Glass/mirror metrics (supp. Sec. 2.3) of saved predictions, e.g. the probability maps that
`tools/eval.py --vis` writes to <MODEL_SAVE_DIR>/vis_test_prob/.

    python tools/eval_gsds.py --pred <MODEL_SAVE_DIR>/vis_test_prob --gt datasets/GSD-S/test/masks
    python tools/eval_gsds.py --pred <MODEL_SAVE_DIR>/vis_test_prob --gt datasets/PMD/test

Predictions are matched to the masks by file name (<name>.png, <name>_mask.png or <id>_mask.png). A prediction
is a 0-255 probability map (L mode) or a label map (palette or 1-bit PNGs); pass --labels for label maps saved in
L mode, where any non-zero value is glass. The mode decides, not the values: a probability map of a confident "no
glass" prediction can hold only 0s and 1s. Predictions are resized to the size of the mask, whereas tools/train.py
and tools/eval.py resize the mask to the network resolution (TEST.CROP_SIZE), so the two can differ slightly.
"""
import os
import sys
import argparse

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.insert(0, root_path)

import numpy as np
from joblib import Parallel, delayed
from PIL import Image

from segmentron.data.dataloader.binary_folder import BinaryFolderSegmentation, binary_mask, _match_mask, _IMAGE_EXTS
from segmentron.utils.binary_metrics import BinaryMetrics


def load_prediction(path, size, labels=False):
    pred = Image.open(path)
    labels = labels or pred.mode in ('P', '1')
    pred = np.array(pred.convert('L') if pred.mode not in ('P', 'L', '1') else pred)
    if labels:
        pred = (pred > 0).astype(np.float64)
    else:
        pred = pred.astype(np.float64) / 255.
    if pred.shape != size:
        pred = np.array(Image.fromarray(pred.astype(np.float32)).resize(size[::-1], Image.BILINEAR), np.float64)
    return pred


def evaluate(pairs, labels=False):
    metric = BinaryMetrics()
    for pred_path, gt_path in pairs:
        gt = np.array(binary_mask(gt_path)) > 0
        metric.update_numpy(load_prediction(pred_path, gt.shape, labels), gt)
    return metric


def find_masks(root):
    """{name: path} of the masks directly in root and in its mask folders at any depth (PMD keeps one per source)."""
    masks = {}
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        if dirpath != root and os.path.basename(dirpath) not in BinaryFolderSegmentation.MASK_DIRS:
            continue
        for f in filenames:
            stem, ext = os.path.splitext(f)
            if ext.lower() not in _IMAGE_EXTS:
                continue
            if stem in masks:
                raise ValueError('{} and {} have the same name; score their folders separately'.format(
                    masks[stem], os.path.join(dirpath, f)))
            masks[stem] = os.path.join(dirpath, f)
    return masks


def main():
    parser = argparse.ArgumentParser(description='Glass/mirror metrics of saved predictions')
    parser.add_argument('--pred', type=str, required=True, help='folder of predicted PNGs')
    parser.add_argument('--gt', type=str, required=True,
                        help='folder of ground-truth masks, or a test folder whose mask folders are searched')
    parser.add_argument('--labels', action='store_true',
                        help='the L-mode predictions are label maps (non-zero = glass), not 0-255 probabilities')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()

    masks = find_masks(args.gt)
    pairs, missing = [], []
    for f in sorted(os.listdir(args.pred)):
        stem, ext = os.path.splitext(f)
        if ext.lower() != '.png':
            continue
        gt_path = _match_mask(stem, masks)
        if gt_path is None:
            missing.append(f)
        else:
            pairs.append((os.path.join(args.pred, f), gt_path))
    if missing:
        print('{} predictions have no mask in {}, e.g. {}'.format(len(missing), args.gt, missing[0]))
    if not pairs:
        raise RuntimeError('no prediction in {} matches a mask in {}'.format(args.pred, args.gt))

    chunks = [pairs[i::args.workers] for i in range(args.workers) if pairs[i::args.workers]]
    metric = BinaryMetrics()
    for m in Parallel(n_jobs=len(chunks))(delayed(evaluate)(c, args.labels) for c in chunks):
        metric.merge(m)
    r = metric.get()
    print('Count: {}'.format(r['count']))
    print('IoU: {:.2f}, F_beta^w: {:.3f} (beta^2 = 1: {:.3f}), max F_beta: {:.3f}, MAE: {:.3f}, BER: {:.2f}'.format(
        r['iou'] * 100, r['fbw'], r['fbw_beta1'], r['max_fb'], r['mae'], r['ber']))
    print('Alternative definitions, from label maps: MAE {:.3f}, f1 {:.3f}'.format(
        r['mae_legacy'], r['fb_legacy']))


if __name__ == '__main__':
    main()
