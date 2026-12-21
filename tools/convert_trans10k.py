"""Converts the Hugging Face copy of Trans10K-v2 (rdyzakya/Trans10K-v2: parquet files with colour-coded masks) to the
folder layout and class-id masks that the Trans10K-v2 loader reads.

    pip install pyarrow huggingface_hub
    hf download rdyzakya/Trans10K-v2 --repo-type dataset --local-dir downloads/trans10k
    python tools/convert_trans10k.py --src downloads/trans10k --dst datasets/transparent/Trans10K_cls12

Writes <dst>/{train,validation,test}/{images/<name>.jpg,masks_12/<name>_mask.png}. The images keep their original
bytes. A mask colour outside the 12-class palette stops the conversion.
"""
import argparse
import glob
import io
import os
import sys
from multiprocessing import Pool

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.insert(0, root_path)

import numpy as np
from PIL import Image

from segmentron.utils.visualize import trans10kv2pallete

NUM_CLASS = 12
IMAGES = {'train': 5000, 'validation': 1000, 'test': 4428}
PALETTE = np.array(trans10kv2pallete[:3 * NUM_CLASS], np.int64).reshape(-1, 3)
CODES = PALETTE @ [65536, 256, 1]


def convert(job):
    folder, image, mask = job
    name = os.path.basename(image['path'])
    rgb = np.array(Image.open(io.BytesIO(mask['bytes'])).convert('RGB'), np.int64)
    matches = (rgb @ [65536, 256, 1])[..., None] == CODES
    if not matches.any(-1).all():
        raise ValueError('the mask of {} has colours that are not in the Trans10K-v2 palette'.format(name))
    with open(os.path.join(folder, 'images', name), 'wb') as f:
        f.write(image['bytes'])
    out = Image.fromarray(matches.argmax(-1).astype(np.uint8))
    out.putpalette(trans10kv2pallete)  # makes it a palette image; the indices are the class ids
    out.save(os.path.join(folder, 'masks_12', os.path.splitext(name)[0] + '_mask.png'))


def main():
    parser = argparse.ArgumentParser(description='Convert the Hugging Face copy of Trans10K-v2')
    parser.add_argument('--src', required=True, help='folder of the downloaded parquet files')
    parser.add_argument('--dst', default=os.path.join(root_path, 'datasets/transparent/Trans10K_cls12'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    import pyarrow.parquet as pq

    for split, expected in IMAGES.items():
        files = sorted(glob.glob(os.path.join(args.src, '**', split + '-*.parquet'), recursive=True))
        if not files:
            raise FileNotFoundError('no {}-*.parquet in {}'.format(split, args.src))
        folder = os.path.join(args.dst, split)
        for d in ('images', 'masks_12'):
            os.makedirs(os.path.join(folder, d), exist_ok=True)
        count = 0
        with Pool(args.workers) as pool:
            for f in files:
                for batch in pq.ParquetFile(f).iter_batches(batch_size=256):
                    rows = batch.to_pylist()
                    pool.map(convert, [(folder, r['image'], r['mask']) for r in rows], chunksize=8)
                    count += len(rows)
        print('{}: {} images'.format(split, count))
        if count != expected:
            raise RuntimeError('{} has {} images instead of {}; is the download complete?'.format(split, count, expected))


if __name__ == '__main__':
    main()
