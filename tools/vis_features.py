"""Feature-map figures of the paper (Fig. 3) and the supplement (Figs. 9 and 10) from a trained model.

    python tools/vis_features.py --config-file configs/transcues/trans10kv2_b1.yaml --figure fig3 --num 4
    python tools/vis_features.py --config-file configs/transcues/trans10kv2_b1.yaml --figure fig10 --names 7.jpg
    python tools/vis_features.py --config-file configs/transcues/trans10kv2_b1.yaml \
        --columns input before_rfe reflection_mask prediction --images photo.jpg

The model is the config's TEST.TEST_MODEL_PATH. The images are taken from the split that tools/eval.py tests
(the first --num, or the files named by --names), with their ground truth, or read from files (--images,
resized to TEST.CROP_SIZE). Columns (a --figure preset, or any list with --columns):
  input, gt, prediction         the image, the ground truth and the predicted classes
  stage1 ... stage4             encoder outputs C1-C4 (Fig. 3)
  boundary                      BFE output (Fig. 3 'Boundary')
  before_rfe, after_rfe         RFE input and output (supp. Fig. 9; after_rfe is Fig. 3 'Reflection')
  reflection_mask               reflective-class probability of the RFE reflection head (needs SOLVER.GAMMA > 0)
  before_mlp                    decoder features entering the final classifier (supp. Fig. 10 'Before MLP')
fig10 draws each image twice: with the RFE bypassed at inference (--bypass, see MODEL.TRANSCUES.BYPASS_RFE) and
as trained. In the paper's Fig. 10 both 'Before MLP' maps are on the grid of the RFE output (43 x 43 for 512 x 512
inputs), so its bypass apparently resized the RFE input to that size: --bypass resize (the default).

The paper does not say how its maps were rendered. Here a feature map is reduced over channels (--reduce,
default the mean), min-max normalized per map, coloured with viridis (as the paper's maps look) and upsampled
with nearest neighbour, so that each map shows its own resolution (as Stage 4 does in Fig. 3).
Writes <out-dir>/<figure>.png and every tile as <out-dir>/tiles/<image>_<column>[_bypass].png.
"""
import os
import sys
import argparse
import logging

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.insert(0, root_path)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms

from segmentron.config import cfg
from segmentron.models.model_zoo import get_segmentation_model
from segmentron.data.dataloader import get_segmentation_dataset, get_eval_splits
from segmentron.utils.visualize import get_color_pallete

FIGURES = {
    'fig3': ['input', 'stage1', 'stage2', 'stage3', 'stage4', 'boundary', 'after_rfe', 'prediction', 'gt'],
    'fig9': ['input', 'before_rfe', 'after_rfe', 'prediction', 'gt'],
    'fig10': ['input', 'before_mlp', 'prediction', 'gt'],
}
TITLES = {'input': 'Input', 'gt': 'Ground-truth', 'prediction': 'Prediction', 'stage1': 'Stage 1',
          'stage2': 'Stage 2', 'stage3': 'Stage 3', 'stage4': 'Stage 4', 'boundary': 'Boundary',
          'before_rfe': 'Before RFE module', 'after_rfe': 'After RFE module', 'reflection_mask': 'Reflection mask',
          'before_mlp': 'Before MLP'}
COLUMNS = list(TITLES)
GAP = 2


class FeatureTaps(object):
    """Forward hooks that keep the feature maps of the last forward pass (first image of the batch)."""
    def __init__(self, model):
        self.maps = {}
        head = model.fpt_head
        self.head = head
        model.encoder.register_forward_hook(self._encoder)
        head.pred.register_forward_pre_hook(lambda m, inputs: self._keep('before_mlp', inputs[0]))
        if head.bfa1 is not None:
            head.bfa1.register_forward_hook(lambda m, inputs, output: self._keep('boundary', output[0]))
        if head.rrr is not None:
            head.rrr.register_forward_pre_hook(lambda m, inputs: self._keep('before_rfe', inputs[0]))
            head.rrr.register_forward_hook(lambda m, inputs, output: self._keep('after_rfe', output[0]))
            # the reflection head runs only in training; its input is the last decoder stage of the RFE
            if head.rrr.ref_pred is not None:
                head.rrr.deconv1.register_forward_hook(lambda m, inputs, output: self._keep('rfe_decoder', output))

    def _keep(self, name, x):
        self.maps[name] = x[0].detach()

    def _encoder(self, module, inputs, outputs):
        for i, c in enumerate(outputs):
            self._keep('stage{}'.format(i + 1), c)

    def reflection_mask(self):
        if 'rfe_decoder' not in self.maps:
            return None
        logits = self.head.rrr.ref_pred(self.maps['rfe_decoder'][None])
        return F.softmax(logits, dim=1)[0, 1:]


def get_cmap(name):
    import matplotlib
    try:
        return matplotlib.colormaps[name]
    except AttributeError:  # matplotlib < 3.5
        return matplotlib.cm.get_cmap(name)


def feature_tile(feat, size, reduce, cmap, normalize=True):
    """(C, h, w) feature map -> RGB tile of size (H, W)."""
    if reduce == 'mean':
        m = feat.float().mean(0)
    elif reduce == 'l2':
        m = feat.float().norm(dim=0)
    else:
        m = feat.float().max(0)[0]
    if normalize:
        m = (m - m.min()) / (m.max() - m.min()).clamp(min=1e-12)
    rgb = (cmap(m.clamp(0, 1).cpu().numpy())[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((size[1], size[0]), Image.NEAREST)


def label_tile(label, dataset):
    """Class ids -> colour-coded tile; ignored pixels (< 0) are black."""
    label = np.asarray(label).astype(np.int64)
    rgb = np.array(get_color_pallete(label.copy(), dataset=dataset).convert('RGB'))
    rgb[label < 0] = 0
    return Image.fromarray(rgb)


def blank_tile(size):
    tile = Image.new('RGB', (size[1], size[0]), (255, 255, 255))
    ImageDraw.Draw(tile).text((4, 4), 'n/a', fill=(128, 128, 128))
    return tile


def load_samples(args):
    """[(uint8 HWC image, label or None, name)] at the resolution the model is tested at."""
    if args.images:
        samples = []
        for path in args.images:
            img = Image.open(path).convert('RGB')
            if cfg.TEST.CROP_SIZE:
                h, w = cfg.TEST.CROP_SIZE
                img = img.resize((w, h), Image.BILINEAR)
            samples.append((np.array(img), None, os.path.basename(path)))
        return samples
    _, split = get_eval_splits(cfg.DATASET.NAME)
    dataset = get_segmentation_dataset(cfg.DATASET.NAME, split=split, mode='testval', transform=None,
                                       base_size=cfg.TRAIN.BASE_SIZE, crop_size=cfg.TEST.CROP_SIZE)
    if hasattr(dataset, 'images'):
        paths = list(dataset.images)
    elif hasattr(dataset, 'imgs'):
        paths = [pair[0] for pair in dataset.imgs]
    else:
        paths = [dataset[i][2] for i in range(len(dataset))]
    if args.names:
        def named(path, name):
            return name in (os.path.basename(path), os.path.splitext(os.path.basename(path))[0])
        missing = [n for n in args.names if not any(named(p, n) for p in paths)]
        if missing:
            raise ValueError('not in the {} split of {}: {}'.format(split, cfg.DATASET.NAME, missing))
        indices = [i for i, p in enumerate(paths) if any(named(p, n) for n in args.names)]
    else:
        indices = list(range(min(args.num, len(dataset))))
    samples = []
    for i in indices:
        img, label, _ = dataset[i]
        samples.append((np.asarray(img), np.asarray(label), os.path.basename(paths[i])))
    return samples


def text_size(draw, text):
    if hasattr(draw, 'multiline_textbbox'):  # Pillow >= 8; textsize was removed in Pillow 10
        box = draw.multiline_textbbox((0, 0), text)
        return box[2] - box[0], box[3] - box[1]
    return draw.multiline_textsize(text)


def compose(rows, headers, row_labels):
    """rows: lists of equally high tiles (the first row sets the column titles); row_labels: left labels."""
    draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    header_h = 16
    label_w = max([text_size(draw, t)[0] for t in row_labels if t] + [0])
    label_w = label_w + 8 if label_w else 0
    width = label_w + max(sum(t.size[0] for t in row) + GAP * (len(row) - 1) for row in rows)
    height = header_h + sum(row[0].size[1] for row in rows) + GAP * (len(rows) - 1)
    canvas = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    x = label_w
    for title, tile in zip(headers, rows[0]):
        tw = text_size(draw, title)[0]
        draw.text((x + max(0, (tile.size[0] - tw) // 2), 2), title, fill=(0, 0, 0))
        x += tile.size[0] + GAP
    y = header_h
    for row, label in zip(rows, row_labels):
        if label:
            th = text_size(draw, label)[1]
            draw.multiline_text((2, y + (row[0].size[1] - th) // 2), label, fill=(0, 0, 0), align='center')
        x = label_w
        for tile in row:
            canvas.paste(tile, (x, y))
            x += tile.size[0] + GAP
        y += row[0].size[1] + GAP
    return canvas


def main():
    parser = argparse.ArgumentParser(description='Feature-map figures (paper Fig. 3, supp. Figs. 9 and 10)')
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--figure', choices=sorted(FIGURES), default='fig9')
    parser.add_argument('--columns', nargs='+', choices=COLUMNS, help='columns instead of the --figure preset')
    parser.add_argument('--num', type=int, default=4, help='the first N images of the test split')
    parser.add_argument('--names', nargs='+', help='file names (or stems) of test-split images')
    parser.add_argument('--images', nargs='+', help='image files instead of the test split (no ground truth)')
    parser.add_argument('--reduce', choices=['mean', 'l2', 'max'], default='mean',
                        help='how the channels of a feature map are reduced to one map')
    parser.add_argument('--cmap', default='viridis', help='matplotlib colormap of the feature maps')
    parser.add_argument('--bypass', choices=['resize', 'identity'], default='resize',
                        help='how fig10 bypasses the RFE (MODEL.TRANSCUES.BYPASS_RFE)')
    parser.add_argument('--tile', type=int, default=160, help='tile height in pixels')
    parser.add_argument('--out-dir', help='default: <TRAIN.MODEL_SAVE_DIR>/vis_features')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('opts', nargs=argparse.REMAINDER, help='config overrides, KEY VALUE ...')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    cfg.update_from_file(args.config_file)
    cfg.update_from_list(args.opts)
    cfg.PHASE = 'test'
    cfg.ROOT_PATH = root_path
    cfg.check_and_freeze()
    if cfg.MODEL.MODEL_NAME != 'PVTV2_MIT_FPT':
        raise ValueError('the feature taps are those of the TransCues model (PVTV2_MIT_FPT)')
    if not os.path.isfile(cfg.TEST.TEST_MODEL_PATH):
        raise FileNotFoundError('TEST.TEST_MODEL_PATH {} does not exist: the figures need a trained model'.format(
            cfg.TEST.TEST_MODEL_PATH))

    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    model = get_segmentation_model().to(device).eval()
    taps = FeatureTaps(model)
    head = model.fpt_head
    cmap = get_cmap(args.cmap)
    columns = args.columns or FIGURES[args.figure]
    name = args.figure if not args.columns else 'features'
    titles = dict(TITLES, after_rfe='Reflection') if name == 'fig3' else TITLES
    if name == 'fig10':
        if head.rrr is None:
            raise ValueError('fig10 bypasses the RFE, but this model has none (MODEL.TRANSCUES.USE_RFE False)')
        passes = [(args.bypass, 'Without\nRFE module'), ('', 'With\nRFE module')]
    else:
        passes = [(head.bypass_rfe, '')]

    out_dir = args.out_dir or os.path.join(cfg.TRAIN.MODEL_SAVE_DIR, 'vis_features')
    os.makedirs(os.path.join(out_dir, 'tiles'), exist_ok=True)
    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(cfg.DATASET.MEAN, cfg.DATASET.STD)])
    rows, row_labels = [], []
    for img, label, filename in load_samples(args):
        stem = os.path.splitext(filename)[0]
        h, w = img.shape[:2]
        size = (args.tile, max(1, int(round(args.tile * w / h))))
        x = to_tensor(Image.fromarray(img)).unsqueeze(0).to(device)
        for bypass, row_label in passes:
            head.bypass_rfe = bypass
            taps.maps = {}
            with torch.no_grad():
                pred = model(x)[0].argmax(1)[0].cpu().numpy()
                reflection = taps.reflection_mask()
            tiles = []
            for column in columns:
                if column == 'input':
                    tile = Image.fromarray(img).resize((size[1], size[0]), Image.BILINEAR)
                elif column in ('gt', 'prediction'):
                    lab = label if column == 'gt' else pred
                    tile = blank_tile(size) if lab is None else \
                        label_tile(lab, cfg.DATASET.NAME).resize((size[1], size[0]), Image.NEAREST)
                elif column == 'reflection_mask':
                    tile = blank_tile(size) if reflection is None else \
                        feature_tile(reflection, size, 'mean', cmap, normalize=False)
                elif column in taps.maps:
                    tile = feature_tile(taps.maps[column], size, args.reduce, cmap)
                else:
                    # e.g. before_rfe / after_rfe while the RFE is bypassed
                    tile = blank_tile(size)
                tiles.append(tile)
                if not (bypass and column in ('input', 'gt')):
                    suffix = '_bypass' if bypass else ''
                    tile.save(os.path.join(out_dir, 'tiles', '{}_{}{}.png'.format(stem, column, suffix)))
            rows.append(tiles)
            row_labels.append(row_label)
        logging.info('{}: done'.format(filename))

    path = os.path.join(out_dir, name + '.png')
    compose(rows, [titles[c] for c in columns], row_labels).save(path)
    logging.info('Saved {} ({} images, columns: {})'.format(path, len(rows) // len(passes), ', '.join(columns)))


if __name__ == '__main__':
    main()
