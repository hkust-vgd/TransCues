from .config import SegmentronConfig

cfg = SegmentronConfig()

########################## basic set ###########################################
# random seed
cfg.SEED = 1024
# train time stamp, auto generate, do not need to set
cfg.TIME_STAMP = ''
# root path
cfg.ROOT_PATH = ''
# model phase ['train', 'test']
cfg.PHASE = 'train'

########################## dataset config #########################################
# dataset name
cfg.DATASET.NAME = ''
cfg.DATASET2.NAME = ''
# pixel mean
cfg.DATASET.MEAN = [0.5, 0.5, 0.5]
# pixel std
cfg.DATASET.STD = [0.5, 0.5, 0.5]
# dataset ignore index
cfg.DATASET.IGNORE_INDEX = -1
# workers
cfg.DATASET.WORKERS = 8
# val dataset mode
cfg.DATASET.MODE = 'testval'
# tools/train.py, datasets without a validation split (all except Trans10K-v2): fraction of the training
# images held out (fixed seed) for model selection; 0 selects the best epoch on the test split
cfg.DATASET.HOLDOUT_VAL = 0.0
########################### data augment ######################################
# data augment image mirror
cfg.AUG.MIRROR = True
# blur probability
cfg.AUG.BLUR_PROB = 0.0
# blur radius
cfg.AUG.BLUR_RADIUS = 0.0
# color jitter, float or tuple: (0.1, 0.2, 0.3, 0.4)
cfg.AUG.COLOR_JITTER = None
cfg.AUG.CROP = True
# mmseg's PhotoMetricDistortion after the crop (brightness +-32, contrast and saturation x0.5-1.5, hue +-18 of
# 180, each with probability 0.5; contrast before or after saturation/hue at random), as in the ADE20K
# pipeline of mmseg / PVTv2-Seg
cfg.AUG.PHOTOMETRIC = False
# mmseg's RandomCrop(cat_max_ratio): re-draw the crop (up to 10 times) while one class fills at least this
# fraction of its labelled pixels or it holds fewer than two classes; 1.0 disables it (mmseg ADE20K: 0.75)
cfg.AUG.CAT_MAX_RATIO = 1.0
########################### train config ##########################################
# epochs
cfg.TRAIN.EPOCHS = 30
# not used: TRAIN.EPOCHS sets the training length
cfg.TRAIN.ITERS = 40000
# batch size per GPU
cfg.TRAIN.BATCH_SIZE = 1
# total batch size (BATCH_SIZE x GPUs x ACCUM_STEPS) the config was written for; tools/train.py stops if a run
# differs, so that a config is not trained with another batch by accident. 0 skips the check.
cfg.TRAIN.TOTAL_BATCH_SIZE = 0
# gradient accumulation: each optimizer step sums the gradients of this many batches of BATCH_SIZE, so a total
# batch that does not fit in memory (e.g. 16 on one GPU) trains as ACCUM_STEPS x BATCH_SIZE. An iteration (lr
# schedule, logging, epochs) is one optimizer step. BatchNorm statistics still come from batches of BATCH_SIZE.
cfg.TRAIN.ACCUM_STEPS = 1
# gradient checkpointing of the backbone's transformer blocks (PVTv2/MiT backbones only): their activations are
# recomputed in the backward pass instead of being kept, so that a whole batch fits on one GPU and BatchNorm
# normalises over all of it, which ACCUM_STEPS > 1 does not. The gradients are
# unchanged (drop-path draws are replayed) and the blocks hold no BatchNorm; a training step takes longer.
cfg.TRAIN.GRAD_CHECKPOINT = False
# train crop size
cfg.TRAIN.CROP_SIZE = 769
# train base size
cfg.TRAIN.BASE_SIZE = 1024
# model output dir
cfg.TRAIN.MODEL_SAVE_DIR = 'workdirs/'
# not used: the log is written to MODEL_SAVE_DIR
cfg.TRAIN.LOG_SAVE_DIR = cfg.TRAIN.MODEL_SAVE_DIR
# pretrained model for eval or finetune
cfg.TRAIN.PRETRAINED_MODEL_PATH = ''
# use pretrained backbone model over imagenet
cfg.TRAIN.BACKBONE_PRETRAINED = True
# ImageNet checkpoint of the backbone, relative to the repository root; training stops if it is missing (nothing
# is downloaded)
cfg.TRAIN.BACKBONE_PRETRAINED_PATH = ''
# not used: tools/train.py resumes with --resume
cfg.TRAIN.RESUME_MODEL_PATH = ''
# whether to use synchronize bn
cfg.TRAIN.SYNC_BATCH_NORM = True
# not used: tools/train.py saves a checkpoint every epoch
cfg.TRAIN.SNAPSHOT_EPOCH = 1
# apex training? (no longer wired up; see TRAIN.AMP)
cfg.TRAIN.APEX = False
# mixed precision with torch.cuda.amp (tools/train.py only)
cfg.TRAIN.AMP = False
# supp. Sec. 2.2: "the training process was completed once no further improvements were achieved". Stop when the
# best validation score is this many epochs old (tools/train.py; needs validation, so not with --skip-val).
# 0 trains all TRAIN.EPOCHS. The paper does not give the patience.
cfg.TRAIN.EARLY_STOP_PATIENCE = 0
# log the test-split scores every this many epochs as [TEST-LOG] lines (0: off). They do not affect the
# validation-selected best_model.pth: the epoch with the best logged test mIoU is reported at the end of training,
# next to the validation-selected [TEST END] result, and its weights are kept in best_test_model.pth.
cfg.TRAIN.TEST_LOG_EPOCHS = 0
########################### optimizer config ##################################
# base learning rate
cfg.SOLVER.LR = 1e-4
# optimizer method
cfg.SOLVER.OPTIMIZER = "sgd"
# optimizer epsilon
cfg.SOLVER.EPSILON = 1e-8
# optimizer momentum
cfg.SOLVER.MOMENTUM = 0.9
# weight decay
cfg.SOLVER.WEIGHT_DECAY = 1e-4 #0.00004
# decoder lr x10
cfg.SOLVER.DECODER_LR_FACTOR = 10.0
# lr scheduler mode
cfg.SOLVER.LR_SCHEDULER = "poly"
# poly power
cfg.SOLVER.POLY.POWER = 0.9
# step gamma
cfg.SOLVER.STEP.GAMMA = 0.1
# milestone of step lr scheduler
cfg.SOLVER.STEP.DECAY_EPOCH = [10, 20]
# warm up epochs can be float
cfg.SOLVER.WARMUP.EPOCHS = 0.
# warm up factor
cfg.SOLVER.WARMUP.FACTOR = 1.0 / 3
# warm up method
cfg.SOLVER.WARMUP.METHOD = 'linear'
# whether to use ohem
cfg.SOLVER.OHEM = False
# whether to use aux loss
cfg.SOLVER.AUX = False
# aux loss weight
cfg.SOLVER.AUX_WEIGHT = 0.4
# loss name; 'transcues' trains another model (e.g. PVT_FPT) with the TransCues loss
cfg.SOLVER.LOSS_NAME = ''
# TransCues loss weights (paper Eq. 8): alpha * L_semantic + beta * L_boundary + gamma * L_reflection
cfg.SOLVER.ALPHA = 1.0
cfg.SOLVER.BETA = 0.1
cfg.SOLVER.GAMMA = 0.1
# boundary loss input (Eq. 2):
#   'pred'     Sobel on the per-class softmax of the final prediction
#   'pred_fg'  Sobel on the foreground probability 1 - p(class 0) (glass/mirror datasets only)
#   'bfe'      a 1-channel BFE head is compared directly with the GT boundary map (Sec. 3.2, Fig. 2)
#   'bfe_mask' a per-class BFE head predicts the object mask, then Sobel as in 'pred' (Sec. 3.2 + Eq. 2)
cfg.SOLVER.TRANSCUES.BOUNDARY_INPUT = 'pred'
# tau in Eq. 3
cfg.SOLVER.TRANSCUES.BOUNDARY_TAU = 0.01
# scale of the Sobel kernels; 1.0 is the standard kernel, 0.25 makes a
# unit step edge give 1. Only the ratio to tau matters for the Dice loss.
cfg.SOLVER.TRANSCUES.SOBEL_SCALE = 1.0
# Eq. 3 combines the Sobel gradients as max((a + b) / 2, tau). True uses their magnitudes |a| and |b|; False the
# signed gradients as written, where edges along one diagonal give a + b = 0
cfg.SOLVER.TRANSCUES.SOBEL_ABS = True
# class ids used as reflection pseudo GT (phi in Eq. 7); empty uses the dataset default
cfg.SOLVER.TRANSCUES.REFLECTIVE_CLASSES = []
# erosion kernel applied to the reflection pseudo GT; <= 1 disables erosion
cfg.SOLVER.TRANSCUES.REFLECTION_EROSION = 5
########################## test config ###########################################
# val/test model path
cfg.TEST.TEST_MODEL_PATH = ''
# test batch size
cfg.TEST.BATCH_SIZE = 1
# eval crop size
cfg.TEST.CROP_SIZE = None
# image size of tools/eval.py; None: TEST.CROP_SIZE (as tools/train.py). Another value (e.g. 480) resizes the
# images to it and zero-pads them to TEST.CROP_SIZE
cfg.TEST.RESIZE = None
# (long, short): resize test images keeping their aspect ratio to fit long x short, as mmseg's
# img_scale with keep_ratio (ADE20K: (2048, 512)); the prediction is scored at the label resolution
cfg.TEST.IMG_SCALE = None
# > 0: after the TEST.IMG_SCALE resize, stretch each side up to a multiple of this, as the AlignResize
# (size_divisor=32) of PVTv2-Seg's ADE20K test pipeline; 0 keeps the size
cfg.TEST.SIZE_DIVISOR = 0
# sliding-window inference: window (h, w) and stride (None: the window size), as mmseg's 'slide' mode
# (Cityscapes: (1024, 1024) every (768, 768)); None processes the whole image at once
cfg.TEST.SLIDE_CROP = None
cfg.TEST.SLIDE_STRIDE = None
# multiscale eval
cfg.TEST.SCALES = [1.0]
# flip
cfg.TEST.FLIP = False

########################## visual config ###########################################
# visual result output dir
cfg.VISUAL.OUTPUT_DIR = '../runs/visual/'

########################## model #######################################
# model name
cfg.MODEL.MODEL_NAME = ''
# model backbone
cfg.MODEL.BACKBONE = ''
# model backbone channel scale
cfg.MODEL.BACKBONE_SCALE = 1.0
# support resnet b, c. b is standard resnet in pytorch official repo
# cfg.MODEL.RESNET_VARIANT = 'b'
# multi branch loss weight
cfg.MODEL.MULTI_LOSS_WEIGHT = [1.0]
# gn groups
cfg.MODEL.DEFAULT_GROUP_NUMBER = 32
# whole model default epsilon
cfg.MODEL.DEFAULT_EPSILON = 1e-5
# batch norm, support ['BN', 'SyncBN', 'FrozenBN', 'GN', 'nnSyncBN']
cfg.MODEL.BN_TYPE = 'BN'
# batch norm epsilon for encoder, if set None will use api default value.
cfg.MODEL.BN_EPS_FOR_ENCODER = None
# batch norm epsilon for encoder, if set None will use api default value.
cfg.MODEL.BN_EPS_FOR_DECODER = None
# backbone output stride
cfg.MODEL.OUTPUT_STRIDE = 16
# BatchNorm momentum, if set None will use api default value.
cfg.MODEL.BN_MOMENTUM = None

cfg.MODEL.EMB_CHANNELS = 64

########################## TransCues config ####################################
# Defaults give the model sizes of the paper's tables (Table 6, supp. Tables 6 and 9) where any setting does: BFE
# and the B2, B4 and B5 models match exactly; no setting found matches the B1 rows with RFE or the B3 parameter count.
cfg.MODEL.TRANSCUES.USE_BFE = True
cfg.MODEL.TRANSCUES.USE_RFE = True
# BFE branch kernels; the paper text and Fig. 2 list [1, 3, 5, 7, 9]
cfg.MODEL.TRANSCUES.BFE_KERNELS = [1, 3, 5, 9]
# BFE fusion: 'concat' (1x1 conv-BN-ReLU over the concatenated branches) or 'sum' (a plain 1x1 conv of their
# sum, F_fuse = C(F1 + ... + Fn) of Sec. 3.2)
cfg.MODEL.TRANSCUES.BFE_FUSION = 'concat'
# BFE output: 'mul_add' is F * X + X, 'add_mul' is (F + X) * X (Eq. 1)
cfg.MODEL.TRANSCUES.BFE_COMBINE = 'mul_add'
# BFE input: 'c1' (64-channel stage-1 features, matches the reported model sizes) or
# 'decoder' (sum of the stage 2-4 decoder features before stage 1 is added, as drawn in Fig. 2)
cfg.MODEL.TRANSCUES.BFE_POSITION = 'c1'
# False: last RFE layer is a 4x4 stride-3 conv (H/12 output); True: 3x3 stride-1 conv (H/4 output)
cfg.MODEL.TRANSCUES.RFE_FULL_RES = False
# where BFE and RFE sit (Table 7): 'decoder_bfe_rfe' (TransCues), 'decoder_rfe_bfe', 'decoder_parallel'
# (both on the decoder features, outputs concatenated), 'encoder_bfe_rfe' or 'encoder_rfe_bfe' (on the
# 512-channel last encoder stage, before the decoder)
cfg.MODEL.TRANSCUES.PLACEMENT = 'decoder_bfe_rfe'
# supp. Fig. 10, evaluation only: skip the trained RFE (still built, so the checkpoint loads) and pass its input
# on. 'resize': resized to the RFE output size (H/12 by default), as the figure's maps are; 'identity': as is
# (H/4), as the text reads; '': off
cfg.MODEL.TRANSCUES.BYPASS_RFE = ''

########################## DANet config ####################################
# danet param
cfg.MODEL.DANET.MULTI_DILATION = None
# danet param
cfg.MODEL.DANET.MULTI_GRID = False

########################## DeepLab config ####################################
# whether to use aspp
cfg.MODEL.DEEPLABV3_PLUS.USE_ASPP = True
# whether to use decoder
cfg.MODEL.DEEPLABV3_PLUS.ENABLE_DECODER = True
# whether aspp use sep conv
cfg.MODEL.DEEPLABV3_PLUS.ASPP_WITH_SEP_CONV = True
# whether decoder use sep conv
cfg.MODEL.DEEPLABV3_PLUS.DECODER_USE_SEP_CONV = True

########################## UNET config #######################################
# upsample mode
# cfg.MODEL.UNET.UPSAMPLE_MODE = 'bilinear'

########################## OCNet config ######################################
# ['base', 'pyramid', 'asp']
cfg.MODEL.OCNet.OC_ARCH = 'base'

########################## EncNet config ######################################
cfg.MODEL.ENCNET.SE_LOSS = True
cfg.MODEL.ENCNET.SE_WEIGHT = 0.2
cfg.MODEL.ENCNET.LATERAL = True


########################## CCNET config ######################################
cfg.MODEL.CCNET.RECURRENCE = 2

########################## CGNET config ######################################
cfg.MODEL.CGNET.STAGE2_BLOCK_NUM = 3
cfg.MODEL.CGNET.STAGE3_BLOCK_NUM = 21

########################## PointRend config ##################################
cfg.MODEL.POINTREND.BASEMODEL = 'DeepLabV3_Plus'

########################## hrnet config ######################################
cfg.MODEL.HRNET.PRETRAINED_LAYERS = ['*']
cfg.MODEL.HRNET.STEM_INPLANES = 64
cfg.MODEL.HRNET.FINAL_CONV_KERNEL = 1
cfg.MODEL.HRNET.WITH_HEAD = True
# stage 1
cfg.MODEL.HRNET.STAGE1.NUM_MODULES = 1
cfg.MODEL.HRNET.STAGE1.NUM_BRANCHES = 1
cfg.MODEL.HRNET.STAGE1.NUM_BLOCKS = [1]
cfg.MODEL.HRNET.STAGE1.NUM_CHANNELS = [32]
cfg.MODEL.HRNET.STAGE1.BLOCK = 'BOTTLENECK'
cfg.MODEL.HRNET.STAGE1.FUSE_METHOD = 'SUM'
# stage 2
cfg.MODEL.HRNET.STAGE2.NUM_MODULES = 1
cfg.MODEL.HRNET.STAGE2.NUM_BRANCHES = 2
cfg.MODEL.HRNET.STAGE2.NUM_BLOCKS = [4, 4]
cfg.MODEL.HRNET.STAGE2.NUM_CHANNELS = [32, 64]
cfg.MODEL.HRNET.STAGE2.BLOCK = 'BASIC'
cfg.MODEL.HRNET.STAGE2.FUSE_METHOD = 'SUM'
# stage 3
cfg.MODEL.HRNET.STAGE3.NUM_MODULES = 1
cfg.MODEL.HRNET.STAGE3.NUM_BRANCHES = 3
cfg.MODEL.HRNET.STAGE3.NUM_BLOCKS = [4, 4, 4]
cfg.MODEL.HRNET.STAGE3.NUM_CHANNELS = [32, 64, 128]
cfg.MODEL.HRNET.STAGE3.BLOCK = 'BASIC'
cfg.MODEL.HRNET.STAGE3.FUSE_METHOD = 'SUM'
# stage 4
cfg.MODEL.HRNET.STAGE4.NUM_MODULES = 1
cfg.MODEL.HRNET.STAGE4.NUM_BRANCHES = 4
cfg.MODEL.HRNET.STAGE4.NUM_BLOCKS = [4, 4, 4, 4]
cfg.MODEL.HRNET.STAGE4.NUM_CHANNELS = [32, 64, 128, 256]
cfg.MODEL.HRNET.STAGE4.BLOCK = 'BASIC'
cfg.MODEL.HRNET.STAGE4.FUSE_METHOD = 'SUM'


########################## translab config ######################################
cfg.MODEL.TRANSLAB.BOUNDARY_WEIGHT = 5

########################## trans4trans config #####################################
cfg.MODEL.TRANS4TRANS.embed_dim = 256
cfg.MODEL.TRANS4TRANS.depth = 4
cfg.MODEL.TRANS4TRANS.num_heads = 8
cfg.MODEL.TRANS4TRANS.mlp_ratio = 3.
cfg.MODEL.TRANS4TRANS.hid_dim = 64



