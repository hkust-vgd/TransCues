# TransCues: Transparent Object Segmentation with Boundary and Reflection Cues (WACV 2026)

TransCues adds two modules to a Pyramid Vision Transformer for semantic segmentation of transparent objects: a Boundary Feature Enhancement (BFE) module and a Reflection Feature Enhancement (RFE) module.

**Power of Boundary and Reflection: Semantic Transparent Object Segmentation using Pyramid Vision Transformer with Transparent Cues** <br />
[Tuan-Anh Vu](https://tuananh1007.github.io), [Hai Nguyen-Truong](https://itruonghai.com/), [Ziqiang Zheng](https://zhengziqiang.github.io/), [Binh-Son Hua](https://sonhua.github.io/), [Qing Guo](https://tsingqguo.github.io/), [Ivor W. Tsang](https://scholar.google.com.sg/citations?user=rJMOlVsAAAAJ&hl=en), [Sai-Kit Yeung](http://saikit.org/) <br />
IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2026

[[Paper]](https://openaccess.thecvf.com/content/WACV2026/html/Vu_Power_of_Boundary_and_Reflection_Semantic_Transparent_Object_Segmentation_using_WACV_2026_paper.html) [[arXiv]](https://arxiv.org/abs/2512.07034) [[Project page]](https://transcues.hkustvgd.com/)

If you have any questions, please contact Tuan-Anh Vu <tavu@connect.ust.hk>.


**The proposed architecture is shown below:**

![TransCues architecture](images/overview.png)

## About this release

This repository is a reimplementation, built from the paper and its supplement. Every model below was trained again from the ImageNet weights with this code.

Not every result of the paper is reproduced. The table gives, for each released model, the paper's number and the number of the released checkpoint, which reproduces it exactly with the command in [Evaluating a released model](#evaluating-a-released-model). Where a released model falls short of the paper, its Difference column is negative.

## Results

Scores in %, on the test split (ADE20K: validation split). Trans10K-v2 mIoU is over 12 classes (11 transparent-object classes and background). See [Protocol](#protocol) for how the epoch is chosen.

| Dataset | Model | Metric | Paper | This release | Difference |
|---|---|---|---:|---:|---:|
| Trans10K-v2 | Ours-B5 | mIoU | 81.37 | 80.79 | -0.58 |
| GSD-S | Ours-B5 | IoU | 75.2 | 76.14 | +0.94 |
| PMD | Ours-B3 | IoU | 69.61 | 73.40 | +3.79 |
| TROSD | Ours-B3 | mIoU | 77.39 | 76.52 | -0.87 |
| ADE20K (val) | Ours-B3 | mIoU | 47.5 | 47.24 | -0.26 |

The table compares IoU or mIoU only. The other metrics do not all reach the paper:

- **GSD-S, Ours-B5:** F_beta 0.852 (paper 0.859), MAE 0.043 (paper 0.046), BER 7.97 (paper 9.04). F_beta and MAE use the definitions the paper's numbers appear to use, which the evaluation log prints as "alternative definitions".
- **PMD, Ours-B3:** F_beta^w and MAE fall short of the paper's 0.853 and 0.021. With the definitions used for GSD-S above they are 0.831 and 0.036; with this code's own metrics, 0.778 and 0.023.
- **TROSD, Ours-B3:** mAcc 82.51 (paper 87.62).

**B5 backbone depth.** The paper's B5 model size (154.37 GFLOPs, 106.19M parameters) matches a PVTv2-B5 backbone whose second stage has 4 blocks (backbone `mit_b5_paper` in this code). The standard PVTv2-B5 depths are [3, 6, 40, 3] (backbone `mit_b5`). The GSD-S model uses the paper's depth. The Trans10K-v2 model uses the standard depth: at the paper's depth, with BatchNorm over 8 images (two accumulated batches of 8), Trans10K-v2 scored 78.32 and 79.66 mIoU in two runs with different seeds.

**Released models.** The release has B5 models for Trans10K-v2 and GSD-S and B3 models for PMD, TROSD and ADE20K, the backbone the paper reports for those three datasets. The Stanford2D3D, RGB-P, MSD, RGBD-Mirror and Cityscapes results were not trained again for this release, so it has no models for them. No models are released for the other model sizes or for the ablation studies (modules, module placement, embedding channels, other backbones, 768x768 inputs). The configs for all of these are in [configs/transcues/](./configs/transcues/).

### Protocol

- **Trans10K-v2.** The number is the best test-split mIoU among the epochs tested during training, every 5 epochs (`TRAIN.TEST_LOG_EPOCHS 5`). The epoch is not chosen on the validation split. The training log also reports, as `[TEST END]`, the test score of the epoch with the best validation mIoU. For the released model that score is 2.9 mIoU below the released number.
- **GSD-S, PMD and TROSD** have no validation split. The model is tested after every epoch and the best test epoch is kept.
- **ADE20K** reports the last epoch, as is standard for that benchmark: single-scale, on the validation split.
- **Which runs are released.** The Trans10K-v2 model uses `SEED 2`; the others use the default seed.
  - Trans10K-v2: one run. Two other runs of the same model, with BatchNorm over 8 images instead of 16 (two seeds), scored 80.17 and 80.63. Which of these standard-depth runs would be released was fixed before its result was known. The depth was not: the standard depth was chosen after models of both depths had been scored on the test split (see B5 backbone depth above).
  - PMD: one run. GSD-S: a first run at lr 1e-4 diverged at epoch 8 and was stopped; the released run uses lr 5e-5.
  - TROSD and ADE20K: several recipes were trained, and the release keeps the one that scored best on the split it is reported on, so these two numbers were selected on their evaluation data. TROSD, best test epoch: lr 1e-4 as in the supplement, 73.10; lr 5e-5, 76.17; lr 2.5e-5, 76.52 (released); lr 1.25e-5, 75.86; a total batch of 32 at lr 5e-5, 76.11; scale-and-crop augmentation at lr 1e-4, stopped at epoch 214 with test scores of 52 to 58. ADE20K, last epoch: 80k iterations at a total batch of 16 and lr 1e-4 (decoder lr x10), 45.34; the PVTv2-Seg recipe below, 47.24 (released).
  - Training is not bit-for-bit reproducible on GPUs, so a rerun will land near the released number rather than exactly on it. The released checkpoints reproduce their numbers exactly.
- **Training recipes.**
  - Trans10K-v2 B5 does not use the supplement's recipe: lr 5e-5 for 300 epochs with a total batch of 16 on one GPU, all 16 images at once (see Memory under [Training](#training)).
  - PMD B3 uses the supplement's recipe: batch 8, lr 1e-4.
  - GSD-S B5 uses batch 8 and lr 5e-5; TROSD B3 uses batch 8 and lr 2.5e-5.
  - ADE20K B3 follows the Semantic FPN recipe of PVTv2-Seg for PVTv2-B3, the baseline the paper compares against (47.3): a total batch of 32 (four accumulated batches of 8), AdamW at lr 2e-4 for backbone and decoder alike, 40k iterations (64 epochs), MMSegmentation's photometric distortion and crop rule (`cat_max_ratio` 0.75), and at test time each side of the resized image rounded up to a multiple of 32.
  - The TransCues loss is cross-entropy + 0.1 x boundary loss + 0.1 x reflection loss (Eq. 8).
- **Hardware.** Each model was trained on one NVIDIA RTX 6000 Ada (48 GB).

## Installation

Tested with Python 3.9, PyTorch 2.0.1 (CUDA 11.8) and timm 0.5.4:

```bash
conda create -n transcues python=3.9
conda activate transcues
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install timm==0.5.4 "numpy<2" opencv-python pyyaml pillow scipy six tqdm tabulate thop requests
# matplotlib for tools/vis_features.py, joblib for tools/eval_gsds.py
pip install "numpy<2" matplotlib joblib
```

Other versions were not tested.

Installing the repository with `python setup.py develop` is optional: the scripts in `tools/` put the repository first on the Python path.

## Data and ImageNet weights

Put the datasets in `datasets/`. The released models need these:

- **Trans10K-v2:** [Trans2Seg](https://github.com/xieenze/Trans2Seg#data-preparation) describes the official data, but its Google Drive link no longer worked in December 2026 (it also lists a Baidu link). The released model was trained and scored on a [Hugging Face copy](https://huggingface.co/datasets/rdyzakya/Trans10K-v2); [tools/convert_trans10k.py](./tools/convert_trans10k.py) converts it to the layout used here (the commands are at its top).
- **GSD-S:** [project page](https://jiaying.link/neurips2022-gsds/). The released model was trained and scored on a [Hugging Face copy](https://huggingface.co/datasets/garrying/GSD-S).
- **PMD:** [project page](https://jiaying.link/cvpr2020-pgd/). The released model was trained and scored on a [Hugging Face copy](https://huggingface.co/datasets/garrying/PMD).
- **TROSD:** [project page](https://provemj.github.io/trosd.github.io).
- **ADE20K:** [MIT Scene Parsing Benchmark](http://sceneparsing.csail.mit.edu/) (`ADEChallengeData2016`).

The configs for Stanford2D3D use [2D-3D-Semantics](https://github.com/alexsax/2D-3D-Semantics). The folder layout of every dataset is in [configs/transcues/README.md](./configs/transcues/README.md#setup).

Training also needs the [ImageNet checkpoints of the backbones](https://github.com/whai362/PVT#image-classification) in `pretrained/`, under their release names (`pvt_v2_b3.pth` and `pvt_v2_b5.pth` for the released models). Evaluating a released model does not. Each training log prints `Loaded N/M backbone tensors`; N equals M for the released models. The GSD-S B5 model, whose backbone has 4 stage-2 blocks, also warns that the checkpoint's stage-2 blocks from the fifth on are unused, which is expected.

## Evaluating a released model

Download the checkpoints from the [v1.0 release](https://github.com/hkust-vgd/TransCues/releases/tag/v1.0), where `SHA256SUMS` lists their checksums. To re-score one, run its config and options from the table with `--test`, and add the checkpoint path:

```bash
python tools/train.py --test --config-file configs/transcues/variants/trans10kv2_b5_bs16.yaml \
    MODEL.BACKBONE mit_b5 TRAIN.AMP False SEED 2 TRAIN.BATCH_SIZE 16 TRAIN.ACCUM_STEPS 1 TRAIN.GRAD_CHECKPOINT True \
    TEST.TEST_MODEL_PATH <path to trans10kv2_b5.pth>
```

The `[TEST END]` line gives the score. GSD-S and PMD print two such lines: the released number is the `IoU` of the second, not the `mIoU` of the first. Flags such as `--test`, `--skip-val`, `--resume` and `--vis` must come before the `KEY VALUE` options, which take up the rest of the command line.

| Model | Config (in `configs/transcues/`) | Options | Checkpoint |
|---|---|---|---|
| Trans10K-v2 Ours-B5 | `variants/trans10kv2_b5_bs16.yaml` | `MODEL.BACKBONE mit_b5 TRAIN.AMP False SEED 2 TRAIN.BATCH_SIZE 16 TRAIN.ACCUM_STEPS 1 TRAIN.GRAD_CHECKPOINT True` | `trans10kv2_b5.pth` |
| GSD-S Ours-B5 | `gsds_b5.yaml` | `TRAIN.BATCH_SIZE 8 TRAIN.TOTAL_BATCH_SIZE 8 SOLVER.LR 0.00005` | `gsds_b5.pth` |
| PMD Ours-B3 | `pmd_b3.yaml` | | `pmd_b3.pth` |
| TROSD Ours-B3 | `trosd_b3.yaml` | `SOLVER.LR 0.000025` | `trosd_b3.pth` |
| ADE20K Ours-B3 | `variants/ade20k_b3_mmseg.yaml` | `--skip-val` | `ade20k_b3.pth` |

Scoring needs only the test split on disk (the validation split for ADE20K). `tools/eval.py` takes the same config, options and checkpoint path and prints the same scores. With either script, `--vis` also saves the predictions as images in `<MODEL_SAVE_DIR>/vis_test/` (`vis_val/` for ADE20K).

For the binary datasets (GSD-S, PMD), `--vis` also saves the predicted probability maps in `<MODEL_SAVE_DIR>/vis_test_prob/`, which `python tools/eval_gsds.py --pred <that folder> --gt <mask folder>` scores offline. For PMD, `--gt` can be the whole test folder. The offline scores can differ slightly: the maps are 8-bit PNGs, and they are scored at the size of each mask instead of 512x512.

## Training

Run the same config and options without `--test`:

```bash
python tools/train.py --config-file configs/transcues/variants/trans10kv2_b5_bs16.yaml \
    MODEL.BACKBONE mit_b5 TRAIN.AMP False SEED 2 TRAIN.BATCH_SIZE 16 TRAIN.ACCUM_STEPS 1 TRAIN.GRAD_CHECKPOINT True
```

`tools/train.py` handles every dataset. It validates after every epoch and keeps `best_model.pth`. The Trans10K-v2 command above also tests every 5 epochs (`TRAIN.TEST_LOG_EPOCHS 5`, set in its config) and keeps the best test epoch as `best_test_model.pth`, the file released for that model. For GSD-S, PMD and TROSD, which have no validation split, `best_model.pth` is the best test epoch. For ADE20K the released file holds the weights of the last epoch, 64; `64.pth` holds the same weights plus the optimizer state, for resuming. On Trans10K-v2 the log ends with `[TEST-LOG] Best logged test mIoU`, which is the number reported above.

To continue an interrupted run, add `--resume <MODEL_SAVE_DIR>/<epoch>.pth` to the same command, before the options.

Approximate training time on one RTX 6000 Ada:

| Model | Hours |
|---|---:|
| Trans10K-v2 Ours-B5 | 48 |
| GSD-S Ours-B5 | 28 |
| PMD / TROSD / ADE20K Ours-B3 | 24 / 38 / 34 |

**Memory.** The Trans10K-v2 B5 command fits its batch of 16 into about 34 GB of GPU memory by recomputing the backbone activations in the backward pass (`TRAIN.GRAD_CHECKPOINT True`). That way BatchNorm sees the whole batch of 16 at once. On a smaller GPU, halve `TRAIN.BATCH_SIZE` and double `TRAIN.ACCUM_STEPS`. The total batch stays the same, but BatchNorm then sees fewer images per batch, so the result can differ from the released one.

`TRAIN.BATCH_SIZE` is per GPU, and each config states the total batch it was written for (`TRAIN.TOTAL_BATCH_SIZE`). `tools/train.py` stops if BATCH_SIZE x GPUs x ACCUM_STEPS differs from it, so to train with another total batch, change `TRAIN.TOTAL_BATCH_SIZE` too.

All configs are in `configs/transcues/`. [configs/transcues/README.md](./configs/transcues/README.md) documents each of them, including the choices the paper leaves open, the metrics and the test resolution.

## References
* [SegmenTron](https://github.com/LikeLy-Journey/SegmenTron)
* [Trans2Seg](https://github.com/xieenze/Trans2Seg)
* [Trans4Trans](https://github.com/jamycheung/Trans4Trans)
* [PVT](https://github.com/whai362/PVT)
* [mmsegmentation](https://github.com/open-mmlab/mmsegmentation)

## License

Copyright (c) 2026 The Hong Kong University of Science and Technology (HKUST).

The TransCues code and the released model weights are for non-commercial research and educational use only, under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Commercial use requires prior written permission from HKUST. The full text is in [LICENSE](LICENSE).

Parts of the code come from other projects and keep their own licenses (Apache License 2.0 or MIT License), among them SegmenTron, Trans2Seg, Trans4Trans, PVT/PVTv2 and MMSegmentation. [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) lists them with the files concerned and the license texts. The datasets have their own terms of use.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{vu2026transcues,
  title     = {Power of Boundary and Reflection: Semantic Transparent Object Segmentation using Pyramid Vision Transformer with Transparent Cues},
  author    = {Vu, Tuan-Anh and Nguyen-Truong, Hai and Zheng, Ziqiang and Hua, Binh-Son and Guo, Qing and Tsang, Ivor W. and Yeung, Sai-Kit},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  month     = {March},
  year      = {2026},
  pages     = {3360-3369}
}
```
