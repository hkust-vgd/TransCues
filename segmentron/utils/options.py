import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser(description='Segmentron')
    parser.add_argument('--config-file' ,metavar="FILE",
                        help='config file path')
    # cuda setting
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    # torch.distributed.launch passes --local-rank from PyTorch 2.0 on; torchrun only sets LOCAL_RANK
    parser.add_argument('--local_rank', '--local-rank', dest='local_rank', type=int,
                        default=int(os.environ.get('LOCAL_RANK', 0)))
    # checkpoint and log
    parser.add_argument('--resume', type=str, default=None,
                        help='put the path to resuming file if needed')
    parser.add_argument('--log-iter', type=int, default=10,
                        help='print log every log-iter')
    # for evaluation
    parser.add_argument('--val-epoch', type=int, default=1,
                        help='run validation every val-epoch')
    parser.add_argument('--skip-val', action='store_true', default=False,
                        help='skip validation during training')
    parser.add_argument('--test', action='store_true', default=False,
                        help='test model')
    parser.add_argument('--vis', action='store_true', default=False,
                        help='with --test or tools/eval.py: save the predictions of the test split as images')
    # config options
    parser.add_argument('opts', help='See config for all options',
                        default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    return args
