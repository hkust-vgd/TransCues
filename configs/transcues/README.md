# Reproducing the TransCues results (WACV 2026)

> **Released models:** the configs, options and numbers of the released checkpoints, and the protocol behind those
> numbers, are in the top-level [README](../../README.md#results). They take precedence over the "numbers to compare
> with the paper" and the model selection described below. This file documents every config in the folder.

The configs in this folder follow the paper and the supplement. Where those leave a choice open, the default and
its variant configs are listed under "Choices the paper leaves open". Two defaults go beyond the text: the Sobel
gradients are combined by magnitude (`SOBEL_ABS`), and the reflection pseudo-GT is eroded with a 5x5 kernel. A few
open choices have no variant: the reflective classes of ADE20K and Cityscapes, `EMB_CHANNELS` of the PVTv1 rows,
and the 480-pixel test protocol, which `TEST.RESIZE 480` selects (see Test resolution).

## Setup

**Environment.** Install the packages listed in the top-level [README](../../README.md#installation), which were
tested with PyTorch 2.0.1 and CUDA 11.8. The supplement uses PyTorch 1.8.0 with CUDA 11.2 on one RTX 3090. `mmcv`
is not needed.

**ImageNet checkpoints** go in `pretrained/`, under the names they are released with:

```text
pretrained/
├── pvt_v2_b1.pth ... pvt_v2_b5.pth          # PVTv2 (B1-B5 rows)
├── pvt_tiny.pth, pvt_small.pth, pvt_medium.pth, pvt_large.pth   # PVTv1 (T/S/M/L rows only)
├── davit_{tiny,small,base}.pth.tar          # DaViT (supp. Fig. 5 only)
└── focalnet_{tiny,small,base}_srf.pth       # FocalNet (supp. Fig. 5 only)
```

DaViT and FocalNet load either the official checkpoints (github.com/dingmyu/davit, github.com/microsoft/FocalNet)
or timm's (`timm/davit_tiny.msft_in1k`, `timm/focalnet_tiny_srf.ms_in1k`, ...; a `.safetensors` file needs the
`safetensors` package). timm's key names are converted on loading. The conversion and both implementations were
checked against timm 1.0: the stage outputs agree to within about 3e-6.

Training stops with an error if the file is missing, or if it belongs to another size of the same backbone. Each
log shows `Loaded N/M backbone tensors`. N = M for PVT. For DaViT and FocalNet, N = M - 8: their four new
output norms start from scratch. For B4/B5 the log also warns about the unused stage-2 blocks (4-7 for B4, 4-5
for B5), which is expected (see below).

**Datasets** go in `datasets/`:

```text
datasets/
├── transparent/Trans10K_cls12/{train,validation,test}/{images,masks_12}/
├── stanford2d3d/area_{1,2,3,4,5a,5b,6}/data/{rgb,semantic}/
├── GSD-S/{train,test}/{images,masks}/
├── RGB-P/{train,test}/{image,mask}/          # NNNN_xxx.tiff -> NNNN_mask.png
├── TROSD/{train,test}/{rgb,mask}/            # masks: single-channel class ids 0/1/2
├── MSD/{train,test}/{image,mask}/
├── PMD/{train,test}/.../{image,mask}/        # sub-folders per source are found recursively
├── RGBD-Mirror/{train,test}/{image,mask_single}/
├── ade/ADEChallengeData2016/{images,annotations}/{training,validation}/   # supp. Table 11
└── cityscapes/{leftImg8bit,gtFine}/{train,val}/<city>/                     # supp. Table 11, *_gtFine_labelIds.png
```

For the binary datasets, an image is matched to `<name>.png`, `<name>_mask.png` or `<id>_mask.png` in the sibling mask
folder. Masks may be 0/255 or 0/1, in L, P or RGB mode. Only RGB images are used. The log reports how many pairs were
found and how many images have no mask.

## Running

```bash
python tools/train.py --config-file configs/transcues/trans10kv2_b1.yaml          # one GPU
GPUS=2 bash tools/dist_train.sh configs/transcues/trans10kv2_b1.yaml TRAIN.BATCH_SIZE 4   # 2 GPUs x 4 = 8
```

`TRAIN.BATCH_SIZE` is per GPU. Each config also states the total batch it was written for
(`TRAIN.TOTAL_BATCH_SIZE`), and `tools/train.py` stops if `BATCH_SIZE` x GPUs x `ACCUM_STEPS` differs, so that
running a one-GPU config on several GPUs does not change the batch by accident. To train with another batch, set
both, e.g. `TRAIN.BATCH_SIZE 6 TRAIN.TOTAL_BATCH_SIZE 6`; `TRAIN.TOTAL_BATCH_SIZE 0` turns the check off.

Training also stops if a mask holds labels that are neither class ids nor `DATASET.IGNORE_INDEX` (for example
0/255 masks read as class ids), rather than silently training on them as ignored pixels.

`tools/train.py` handles every dataset. It validates after every epoch, keeps `best_model.pth`, reloads it after
training and tests it once. The `[TEST END]` lines are the numbers to compare with the paper.

To evaluate a saved model again, run `python tools/eval.py --config-file <config>`, which tests the config's
`TEST.TEST_MODEL_PATH`: `best_model.pth`, or `<EPOCHS>.pth` (the last epoch) for ADE20K and Cityscapes. Add
`--vis` to save colour-coded predictions. For the binary datasets it also saves 0-255 probability maps, which
`tools/eval_gsds.py --pred <dir> --gt <mask dir>` can score offline. That script reads L-mode PNGs as probability
maps and palette PNGs as label maps; add `--labels` for 0/1 label maps saved in L mode.

To continue an interrupted run, pass `--resume <MODEL_SAVE_DIR>/<epoch>.pth` with the same config. The run then
continues the schedule and keeps the best validation score. The learning rate follows the current config at the
resumed iteration, so a larger `TRAIN.EPOCHS` extends the poly schedule to the new length (with a warning), and a
changed batch or number of GPUs, which changes the iterations per epoch, keeps the schedule in step with the
epochs. The resumed run draws new random numbers, so it does not repeat the data order of the first epochs.

With several GPUs, validation and test give every image to exactly one GPU, so the metrics equal those of one GPU.

## Configs and paper targets

| Paper result | Configs | Target |
|---|---|---|
| Trans10K-v2, supp. Table 6 (B1 also Table 6) | `trans10kv2_b{1..5}.yaml` | 77.05 / 79.29 / 80.04 / 80.99 / 81.37 mIoU |
| Trans10K-v2, Ours-T/S/M/L (supp. Table 6) | `trans10kv2_pvt_{t,s,m,l}.yaml` | 69.53 / 75.32 / 76.06 / 77.35 |
| Stanford2D3D, Table 5 and supp. Table 9 | `stanford2d3d_b{1..5}.yaml`, `stanford2d3d_pvt_{t,s,m,l}.yaml` | B1 51.55, B2 53.98, ... |
| Module ablation, Table 6 | `ablation/{trans10kv2,stanford2d3d}_b1_{baseline,rfe_only,bfe_only}.yaml`, `ablation/{trans10kv2,stanford2d3d}_pvt_t_baseline.yaml` (first row) | see headers |
| GSD-S / RGB-P, Table 1 (B4) and supp. Tables 4-5 (B5) | `gsds_b{4,5}.yaml`, `rgbp_b{4,5}.yaml` | B4 74.1 / 82.1 IoU |
| MSD / PMD / RGBD-Mirror, Table 3 | `msd_b3.yaml`, `pmd_b3.yaml`, `rgbdm_b3.yaml` | 91.04 / 69.61 / 88.52 IoU |
| TROSD, Table 4 | `trosd_b3.yaml` | 77.39 mIoU, 87.62 mAcc |
| Module placement, Table 7 | `ablation/trans10kv2_b1_placement_*.yaml` | 73.54 / 74.12 / 75.11 / 75.44 |
| Embedding channels, supp. Fig. 6 | `variants/trans10kv2_b1_emb_{128,256,512}.yaml` | 78.85 at 512 |
| PVTv1 rows with the plain network | `variants/pvtv1/*_pvt_{t,s,m,l}_{plain,plain_lb}.yaml` | as Ours-T/S/M/L |
| Trans10K-v2 at lr 5e-5 and a larger total batch | `variants/trans10kv2_b{1,2,3}_bs32.yaml`, `variants/trans10kv2_b4_bs24.yaml`, `variants/trans10kv2_b5_bs16.yaml` (the released model), `variants/trans10kv2_b1_baseline_bs32.yaml`, `variants/pvtv1/trans10kv2_pvt_{s,m,l}_bs32.yaml` | as the rows above |
| TROSD with other recipes | `variants/trosd_b3_bs32.yaml` (total batch 32 at lr 5e-5), `variants/trosd_b3_scalecrop.yaml` (random scale and crop) | as `trosd_b3.yaml` |
| Inference speed, supp. Fig. 7 | `tools/benchmark_fps.py` | RTX 3090: about 92 / 71 / 60 / 51 FPS for T / S / B1 / B2 |
| ADE20K / Cityscapes, supp. Table 11 (B3) | `ade20k_b3.yaml`, `cityscapes_b3.yaml` (run with `--skip-val`) | 47.5 / 81.9 mIoU |
| Other backbones, supp. Fig. 5 | `backbones/trans10kv2_{davit,focalnet}_{t,s,b}.yaml` | read off the figure, see below |
| 768x768 inputs, Sec. 3.1 | `variants/res768/*_768.yaml` (one per Table 1-5 result, plus B1) | the 512 targets |
| Feature maps, Fig. 3 and supp. Figs. 9-10 | `tools/vis_features.py --figure {fig3,fig9,fig10}` | qualitative |

**ADE20K and Cityscapes** (supp. Table 11). The paper gives only the B3 results, so the training schedules
are borrowed from the methods the table compares with. Each config header lists every setting.
- ADE20K follows Semantic FPN with PVTv2-B3 (47.3 in the table): 512x512 random crops, total batch 16, 80k
  iterations (64 epochs). The test resizes the short side to 512 (`TEST.IMG_SCALE (2048, 512)`) and scores
  at full resolution.
- `variants/ade20k_b3_mmseg.yaml` takes the whole recipe of the code behind that row (PVTv2-Seg on
  MMSegmentation v0.13): total batch 32 at lr 2e-4 for 40k iterations (64 epochs), one learning rate for the
  whole model (`SOLVER.DECODER_LR_FACTOR 1`), mmseg's photometric distortion (`AUG.PHOTOMETRIC`) and
  `cat_max_ratio` crop (`AUG.CAT_MAX_RATIO 0.75`), and its AlignResize test, which stretches the resized image up
  to multiples of 32 (`TEST.SIZE_DIVISOR 32`). The three options default to off.
- Cityscapes follows SegFormer, whose B3 model reaches 81.7: 1024x1024 crops, total batch 8, 160k iterations
  (430 epochs). The test runs a 1024x1024 sliding window with stride 768 over the full 2048x1024 images
  (`TEST.SLIDE_CROP`, `TEST.SLIDE_STRIDE`).
- Both datasets are tested on their val split. The standard practice is to report the last model, so train
  with `--skip-val`. Without it, the best epoch is selected on that same split.
- The paper does not give the reflective classes φ for either dataset.
  - ADE20K uses windowpane and door (as for Stanford2D3D) plus mirror and glass.
  - Cityscapes has no glass class, so it uses car, truck, bus and train.
  - `SOLVER.TRANSCUES.REFLECTIVE_CLASSES` overrides either list, and `SOLVER.GAMMA 0` drops the reflection loss.
- The configs are for ADE20K on 2 GPUs (8 per GPU, total 16; about 21 GiB per GPU in fp32, measured from batches
  1 and 2) and Cityscapes on 4 GPUs (2 per GPU, total 8; about 10 GiB per 1024x1024 image in fp32). On other
  hardware set `TRAIN.BATCH_SIZE` so that the total stays the same.

**Other backbones** (supp. Fig. 5). `PVTV2_MIT_FPT` reads the stage widths from the backbone, so DaViT
(96/192/384/768, B: 128/.../1024) and FocalNet work with the unchanged decoder. The figure gives neither the
variants nor `EMB_CHANNELS`. The configs use T/S/B with 64/128/256 channels, as for B1/B2/B3.
- These sizes (29.7 / 52.4 / 96.1M for DaViT) are close to the DaViT bubbles (about 30 / 55 / 100 MParams,
  77 / 78.3 / 79.4 IoU).
- The FocalNet bubbles (about 17 / 35 / 70 MParams, 71 / 77.2 / 78.3 IoU) do not match these configs, which have
  29.8 / 52.5 / 96.3M parameters. The 17M bubble is smaller than the FocalNet-T backbone alone (27.7M); the 35M
  one is about FocalNet-T with `EMB_CHANNELS 256`. The figure's FocalNet variants are therefore unknown.
- The configs use FocalNet-SRF (focal level 2). `MODEL.BACKBONE focalnet_{tiny,small,base}_lrf` selects LRF.

**Table 7 placements** (`MODEL.TRANSCUES.PLACEMENT`).
- `encoder_*` apply both modules to the 512-channel last encoder stage, before the decoder. Both orders have
  48.99M parameters: exactly the table's BFE -> RFE row, and 0.01M more than its RFE -> BFE row (48.98M).
  - The RFE keeps its stride-3 last layer, as the size match implies, so stage 4 shrinks from H/32 to H/96.
  - `MODEL.TRANSCUES.RFE_FULL_RES True` keeps H/32 instead.
- `decoder_rfe_bfe` runs the RFE and then the BFE on the decoder features.
- `decoder_parallel` runs both on the decoder features, concatenates their outputs and fuses them with a 1x1 conv.
- The decoder variants' sizes (14.98M) do not reproduce the table's +0.03M and +0.04M differences.

**Embedding channels.** Supp. Fig. 6 plots the Ours-T/S/M/L numbers of supp. Table 6 rather than the B1 sweep, so the
only targets are in its text: 77.05 at 64 channels and 78.85 at 512.

**768x768 inputs.** Sec. 3.1 resizes inputs to "512 x 512 or 768 x 768" but does not say which experiments
use 768.
- `variants/res768/` has one config per main-paper result (Tables 1-5) and one for B1. They change the crop,
  base and test sizes and split the total batch of 8 over GPUs (see below).
- Any other config can be switched with `TRAIN.CROP_SIZE "(768,768)" TRAIN.BASE_SIZE 768 TEST.CROP_SIZE "(768,768)"`.
- Memory grows faster than the pixel count: the stage-1 attention of the decoder grows with its square. Peak
  training memory in fp32 at batch 1 and 768: B1 4.3 GiB, B2 5.6 GiB; B3 and B4 did not fit 8 GiB. Without the
  weights and optimizer state, one image takes about 4.1 GiB (B1) and 5.2 GiB (B2). At 512, B1 peaks at 1.3 GiB.
- Batch 8 at 768 therefore needs about 8 x 4.1 = 33 GiB for B1, more than one RTX 3090 has. The configs
  keep a total batch of 8, split as 4 per GPU on 2 GPUs (B1, B2) or 2 per GPU on 4 GPUs (B3, B4).

**Feature maps** (paper Fig. 3, supp. Figs. 9-10). `tools/vis_features.py` draws the figures from a trained model:

```bash
python tools/vis_features.py --config-file configs/transcues/trans10kv2_b1.yaml --figure fig3 --num 4
python tools/vis_features.py --config-file configs/transcues/trans10kv2_b1.yaml --figure fig9 --names <file names>
python tools/vis_features.py --config-file configs/transcues/trans10kv2_b1.yaml --figure fig10
```

- **fig3:** input, encoder stages 1-4, BFE output, RFE output, prediction, ground truth.
- **fig9:** the RFE input and output.
- **fig10:** each image twice, with the RFE bypassed and as trained, showing the features that enter the final
  classifier ("Before MLP").
- `--columns` picks any columns, including `reflection_mask`, the output of the RFE's reflection head.
- `--images` takes arbitrary photos, which then have no ground truth.
- The output is one PNG per figure plus every tile on its own.
- The paper does not say how it rendered its maps. The tool uses the channel mean (`--reduce`), min-max
  normalized, in viridis, with nearest-neighbour upsampling. These maps look like the paper's.

To measure the bypass instead of drawing it, run `python tools/eval.py --config-file <config> MODEL.TRANSCUES.BYPASS_RFE resize`.
The RFE stays in the model, so the trained checkpoint still loads.
- `resize` resizes the RFE input to the RFE's output size and passes it on. In the paper's Fig. 10 both "Before
  MLP" maps are on the RFE output grid, which matches this option.
- `identity` passes the input on at its own resolution (H/4), which is the literal reading of the text.

**Inference speed.** The supplement measures on a GTX 1070 and an RTX 3090 at 512x512, batch 1:

```bash
python tools/benchmark_fps.py configs/transcues/trans10kv2_pvt_t.yaml configs/transcues/trans10kv2_pvt_s.yaml \
    configs/transcues/trans10kv2_b1.yaml configs/transcues/trans10kv2_b2.yaml
```

The tool also prints GFLOPs, parameters and peak memory. Speed does not depend on the weights, so no trained
checkpoint is needed.

## Protocol

**Model selection.** Trans10K-v2 selects on its validation split. The other datasets have no validation split, so
they select on the test split; the log warns about this. Set `DATASET.HOLDOUT_VAL 0.05` to select on a fixed 5% of
the training images instead. ADE20K and Cityscapes report their last epoch (`--skip-val`); their configs' `TEST_MODEL_PATH` is `<MODEL_SAVE_DIR>/<EPOCHS>.pth`.

**Stopping.** The supplement says training "was completed once no further improvements were achieved" but gives
no epoch count or patience. The configs train for a fixed number of epochs, with a poly schedule that decays to 0
without warmup:
- 300 for Trans10K-v2, RGB-P, TROSD, GSD-S and the mirror datasets;
- Stanford2D3D: 20 for B1 and B2, 50 for B3-B5 and T/S/M, 10 for L.

`TRAIN.EARLY_STOP_PATIENCE <n>` stops a run once its best validation score is n epochs old (off by default). The
best model is tested either way. Stopping early skips the low-learning-rate end of the poly schedule, which can
still improve the score.

**Metrics.**
- Semantic datasets report mIoU, pixAcc and the mean class accuracy (mAcc, TROSD). The log also gives the pixAcc of
  the original SegmenTron code, which takes the argmax of logits truncated to integers. The `Acc` columns of
  earlier Trans10K-v2 papers probably come from that formula.
- Binary datasets report the supplement's metrics (Sec. 2.3), all averaged per image:
  - IoU at threshold 0.5;
  - F_beta^w with beta^2 = 0.3 (and with beta^2 = 1); the supplement writes "beta = 0.3", which we read as the
    beta^2 = 0.3 of salient-object detection;
  - MAE and BER;
  - max F_beta: the maximum over 256 thresholds of the F-measure of the precision and recall averaged over images.
- The log also prints two values under alternative definitions, which the paper's GSD-S numbers appear to use:
  - MAE as `(255 * FN + FP) / N / 100` (a uint8 wrap-around);
  - `f1`, the max F-measure of the 0/1 prediction maps.

  Compare with both.

**Test resolution.** Images are resized to 512x512, as in training. `TEST.RESIZE 480` instead resizes them to 480
and zero-pads them to 512 in `tools/eval.py`.
ADE20K and Cityscapes are scored at the label resolution. `SegBaseModel.evaluate` resizes the input
(`TEST.IMG_SCALE`) or slides a window over it (`TEST.SLIDE_CROP`) and resizes the logits back.
`TEST.SCALES` and `TEST.FLIP` add multi-scale and flip testing, which average the softmax probabilities of the
passes, as mmseg does. `tools/eval.py` always goes through `SegBaseModel.evaluate`; `tools/train.py` does when any
of these options is set, so both report the same numbers.

**Batch size.**
- B1-B4 use batch 8, as stated in the supplement. In fp32, B4 needs about 19-20 GiB; if it runs out of memory on
  24 GiB, use `TRAIN.BATCH_SIZE 6 TRAIN.TOTAL_BATCH_SIZE 6`.
- B5 needs about 24 GiB at batch 8, so it uses 4, which the supplement suggests for smaller GPUs.
  `variants/trans10kv2_b5_batch8_amp.yaml` runs batch 8 in mixed precision instead; `TRAIN.AMP True TRAIN.BATCH_SIZE 8 TRAIN.TOTAL_BATCH_SIZE 8` does the same for any B5 config.

## Choices the paper leaves open

Each B1 variant in `variants/` changes one choice relative to `trans10kv2_b1.yaml` (77.05 mIoU).

| Choice | Default and why | Variant(s) |
|---|---|---|
| Input of the boundary loss (Eq. 2) | Sobel of the predicted class probabilities | `boundary_bfe_mask` (mask from a BFE head), `boundary_on_bfe_head` (BFE edge map, no Sobel), `boundary_pred_fg` (foreground only) |
| Sobel kernel scale | raw kernel | `sobel_scale_0.25` |
| BFE output (Eq. 1) | F * X + X; the paper writes (F + X) * X | `bfe_add_mul` |
| BFE kernels and fusion | 1/3/5/9, concatenated (matches the reported model sizes) | `paper_literal` (also changes the other "as written" choices) |
| BFE position | stage-1 features (matches the model sizes) | `bfe_on_decoder` (Fig. 2) |
| RFE output size | H/12, from a stride-3 last layer (the B2 size matches exactly). Supp. Fig. 9 agrees: its "After RFE" map has 43x43 cells (H/12 of 512) and "Before RFE" about 128 (H/4) | `rfe_full_res` (Eq. 5, "DeConv 3x3") |
| Combination of the Sobel gradients (Eq. 3) | max((\|g_x\| + \|g_y\|) / 2, tau). Signed gradients, as written, cancel along one diagonal and drop the edges whose sum is negative | `sobel_signed` |
| Erosion of the reflection pseudo-GT | 5x5 | `no_erosion` |
| B4/B5 stage-2 depth | 4 (the reported sizes match exactly) | `trans10kv2_b{4,5}_std_depth` (standard PVTv2 depths) |
| Learning rate | 1e-4 (supplement) | `lr_5e-5` |
| Decoder learning rate | 10x the encoder (codebase default) | `decoder_lr_1x` |
| Boundary-loss weight | 0.1 (Sec. 3.4) | `beta_0.01` |
| Training length | fixed epoch counts (see Stopping) | `gsds_b5_200ep` (200 epochs); `TRAIN.EARLY_STOP_PATIENCE` |

**PVTv1 rows (Ours-T/S/M/L).** The main configs use the TransCues decoder with `EMB_CHANNELS 64` (21.7 GFLOPs for T).
The paper's 10.50 GFLOPs for Ours-T equal those of the plain PVT_FPT (Trans4Trans) network, which has no BFE or RFE.
Fig. 7 also shows Ours-T running much faster than B1. `variants/pvtv1/` therefore trains that plain network under
the paper's protocol in two versions:
- `_plain`: cross-entropy only;
- `_plain_lb`: adds the boundary loss (`SOLVER.LOSS_NAME 'transcues'`); the network has no RFE, so there is no
  reflection loss.
