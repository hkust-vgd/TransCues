import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from timm.models.layers import trunc_normal_
import math
from .segbase import SegBaseModel
from .model_zoo import MODEL_REGISTRY
from ..modules import _FCNHead
from ..config import cfg
from .backbones.pvtv2_mix_transformer import Attention, Mlp


__all__ = ['PVTV2_MIT_FPT']


@MODEL_REGISTRY.register(name='PVTV2_MIT_FPT')
class PVTV2_MIT_FPT(SegBaseModel):

    def __init__(self):
        super().__init__()
        # stage widths of the encoder: (64, 128, 320, 512) for PVTv2 B1-B5, (96, 192, 384, 768) for DaViT-T/S
        # and FocalNet-T/S, (128, 256, 512, 1024) for DaViT-B and FocalNet-B (supp. Fig. 5)
        in_chans = getattr(self.encoder, 'embed_dims', None)
        if in_chans is None or len(in_chans) != 4:
            raise ValueError('PVTV2_MIT_FPT needs a 4-stage backbone with an embed_dims attribute; '
                             '{} has none'.format(self.backbone))

        vit_params = cfg.MODEL.TRANS4TRANS
        c4_HxW = (cfg.TRAIN.BASE_SIZE // 32) ** 2

        vit_params['decoder_feat_HxW'] = c4_HxW
        vit_params['nclass'] = self.nclass
        vit_params['emb_chans'] = cfg.MODEL.EMB_CHANNELS

        self.fpt_head = FPTHead(vit_params, in_chans)
        if self.aux:
            # TransCuesLoss has no auxiliary term, so an aux head would never be trained
            raise ValueError('SOLVER.AUX is not supported by PVTV2_MIT_FPT')
        self.__setattr__('decoder', ['fpt_head', 'auxlayer'] if self.aux else ['fpt_head'])


    def forward(self, x):
        size = x.size()[2:]
        c1, c2, c3, c4 = self.encoder(x)

        outputs = list()
        x, boundary, reflection = self.fpt_head(c1, c2, c3, c4)
        x = F.interpolate(x, size, mode='bilinear', align_corners=True)

        outputs.append(x)
        if self.aux:
            auxout = self.auxlayer(c3)
            auxout = F.interpolate(auxout, size, mode='bilinear', align_corners=True)
            outputs.append(auxout)
        if self.training:
            # side outputs for the boundary and reflection losses (TransCuesLoss)
            outputs.append({'boundary': boundary, 'reflection': reflection})
        return tuple(outputs)

class ProjEmbed(nn.Module):
    """ feature map to Projected Embedding
    """
    def __init__(self, in_chans=512, emb_chans=128):
        super().__init__()
        self.proj = nn.Linear(in_chans, emb_chans)
        self.norm = nn.LayerNorm(emb_chans)
        self.apply(self._init_weights)


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
    def forward(self, x):
        x = self.proj(x.flatten(2).transpose(1, 2))
        x = self.norm(x)
        return x

class HeadBlock(nn.Module):
    def __init__(self, in_chans=512, emb_chans=64, num_heads=2, sr_ratio=4):
        super().__init__()
        self.proj = ProjEmbed(in_chans=in_chans, emb_chans=emb_chans)
        self.norm1 = partial(nn.LayerNorm, eps=1e-6)(emb_chans)
        self.attn = Attention(emb_chans, num_heads=num_heads, sr_ratio=sr_ratio)
        self.drop_path = nn.Identity()
        self.norm2 = partial(nn.LayerNorm, eps=1e-6)(emb_chans)
        mlp_ratio = 2
        mlp_hidden_dim = int(emb_chans * mlp_ratio)
        self.mlp = Mlp(in_features=emb_chans, hidden_features=mlp_hidden_dim, act_layer=nn.Hardswish)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)

        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))

        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x


class BFE(nn.Module):
    """Boundary Feature Enhancement (paper Sec. 3.2)."""
    def __init__(self, channels, kernels=(1, 3, 5, 9), fusion='concat', combine='mul_add', boundary_head=0):
        super(BFE, self).__init__()
        assert fusion in ('concat', 'sum') and combine in ('mul_add', 'add_mul')
        self.num_branches = len(kernels)
        self.fusion = fusion
        self.combine = combine

        # multi-scale boundary feature extractor: F_i = ReLU(BN(C_i(X)))
        for i, k in enumerate(kernels):
            self.add_module('branch{}'.format(i + 1), nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=k, padding=k // 2),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            ))
        if fusion == 'concat':
            # the branch outputs are concatenated and fused by conv-BN-ReLU
            self.conv_fuse = nn.Sequential(
                nn.Conv2d(channels * len(kernels), channels, kernel_size=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            )
        else:
            # Sec. 3.2 as written: F_fuse = C(F_1 + ... + F_5), a plain convolution of the sum
            self.conv_fuse = nn.Conv2d(channels, channels, kernel_size=1)

        # boundary_head output channels (0: no head); only built when SOLVER.TRANSCUES.BOUNDARY_INPUT
        # supervises the BFE ('bfe': 1-channel boundary map, 'bfe_mask': per-class object mask)
        self.conv_pred = nn.Conv2d(channels, boundary_head, kernel_size=3, padding=1) if boundary_head else None

    def forward(self, x):
        feats = [getattr(self, 'branch{}'.format(i + 1))(x) for i in range(self.num_branches)]
        b_fuse = self.conv_fuse(torch.cat(feats, dim=1) if self.fusion == 'concat' else sum(feats))

        # boundary-enhanced features
        if self.combine == 'mul_add':
            fe = b_fuse * x + x
        else:
            fe = (b_fuse + x) * x

        b_map = self.conv_pred(b_fuse) if self.training and self.conv_pred is not None else None
        return fe, b_map

class RRR(nn.Module):
    """Reflection Feature Enhancement (paper Sec. 3.3)."""
    def __init__(self, in_channels, ref_channels=2, full_res=False):
        super(RRR, self).__init__()
        # ---------------- Encoder ----------------------
        self.conv0 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool3 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool4 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.conv5 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        # ---------------- Decoder ----------------------
        self.deconv4 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.deconv3 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.deconv2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.deconv1 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # The decoder output is split into enhanced features Y_e (deconv0) and the
        # reflection mask M_rf (ref_pred); two parallel convs equal one split conv.
        # ref_pred is only built when the reflection loss uses it (ref_channels > 0).
        if full_res:
            self.deconv0 = nn.Conv2d(64, in_channels, 3, padding=1)
            self.ref_pred = nn.Conv2d(64, ref_channels, 3, padding=1) if ref_channels else None
        else:
            self.deconv0 = nn.Conv2d(64, in_channels, 4, 3, padding=1)
            self.ref_pred = nn.Conv2d(64, ref_channels, 4, 3, padding=1) if ref_channels else None

    def output_size(self, size):
        """Output size for an input of the given (h, w): that of the last layer, which runs at the input size."""
        k, stride, pad = self.deconv0.kernel_size[0], self.deconv0.stride[0], self.deconv0.padding[0]
        return tuple((n + 2 * pad - k) // stride + 1 for n in size)

    @staticmethod
    def upsample(x, skip):
        # 2x bilinear upsampling, matched to the skip size so inputs need not be multiples of 64
        return F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

    def forward(self, x):
        # ---------------- Encoder ----------------------
        hx = x
        hx = self.conv0(hx)

        hx1 = self.conv1(hx)
        hx = self.pool1(hx1)

        hx2 = self.conv2(hx)
        hx = self.pool2(hx2)

        hx3 = self.conv3(hx)
        hx = self.pool3(hx3)

        hx4 = self.conv4(hx)
        hx = self.pool4(hx4)

        hx5 = self.conv5(hx)

        # ---------------- Decoder ----------------------
        hx = self.upsample(hx5, hx4)

        d4 = self.deconv4(torch.cat((hx, hx4), 1))
        hx = self.upsample(d4, hx3)

        d3 = self.deconv3(torch.cat((hx, hx3), 1))
        hx = self.upsample(d3, hx2)

        d2 = self.deconv2(torch.cat((hx, hx2), 1))
        hx = self.upsample(d2, hx1)

        d1 = self.deconv1(torch.cat((hx, hx1), 1))
        output = self.deconv0(d1)
        ref = self.ref_pred(d1) if self.training and self.ref_pred is not None else None
        return output, ref


PLACEMENTS = ('decoder_bfe_rfe', 'decoder_rfe_bfe', 'decoder_parallel', 'encoder_bfe_rfe', 'encoder_rfe_bfe')


class FPTHead(nn.Module):
    def __init__(self, vit_params, in_chans=(64, 128, 320, 512)):
        super().__init__()
        sr_ratio = [4, 4, 4, 1]
        emb_chans = vit_params['emb_chans']
        self.head1 = HeadBlock(in_chans=in_chans[0], emb_chans=emb_chans, sr_ratio=sr_ratio[0])
        self.head2 = HeadBlock(in_chans=in_chans[1], emb_chans=emb_chans, sr_ratio=sr_ratio[1])
        self.head3 = HeadBlock(in_chans=in_chans[2], emb_chans=emb_chans, sr_ratio=sr_ratio[2])
        self.head4 = HeadBlock(in_chans=in_chans[3], emb_chans=emb_chans, sr_ratio=sr_ratio[3])

        # By default BFE runs on the stage-1 features (64 channels for PVTv2) for every variant; placing it
        # on the emb_chans decoder features (as drawn in Fig. 2, BFE_POSITION 'decoder') does not match the
        # reported model sizes of B2-B5 (for B1 both placements cost the same).
        tc = cfg.MODEL.TRANSCUES
        assert tc.BFE_POSITION in ('c1', 'decoder')
        if tc.PLACEMENT not in PLACEMENTS:
            raise ValueError('MODEL.TRANSCUES.PLACEMENT must be one of {}'.format(PLACEMENTS))
        if tc.PLACEMENT != 'decoder_bfe_rfe' and tc.BFE_POSITION != 'c1':
            raise ValueError("BFE_POSITION only applies to PLACEMENT 'decoder_bfe_rfe'")
        self.placement = tc.PLACEMENT
        self.bfe_position = tc.BFE_POSITION
        if tc.BYPASS_RFE not in ('', 'resize', 'identity'):
            raise ValueError("MODEL.TRANSCUES.BYPASS_RFE must be '', 'resize' or 'identity'")
        if tc.BYPASS_RFE and (not tc.USE_RFE or cfg.PHASE == 'train'):
            raise ValueError('MODEL.TRANSCUES.BYPASS_RFE is a test-time ablation of a model trained with the RFE')
        self.bypass_rfe = tc.BYPASS_RFE
        # Table 7 'in Encoder': both modules act on the stage-4 features (512 channels for PVTv2), which gives
        # exactly the 48.99M parameters the table reports for B1. With the default stride-3 RFE output, stage 4
        # then shrinks from H/32 to H/96; RFE_FULL_RES True keeps H/32 (0.23M fewer parameters).
        on_encoder = self.placement.startswith('encoder')
        # heads that only feed a loss are built only when that loss is on, so DDP never sees unused parameters
        boundary_input = cfg.SOLVER.TRANSCUES.BOUNDARY_INPUT
        boundary_head = 0
        if cfg.SOLVER.BETA > 0:
            boundary_head = {'bfe': 1, 'bfe_mask': vit_params['nclass']}.get(boundary_input, 0)
        if on_encoder:
            bfe_chans = rfe_chans = in_chans[3]
        else:
            on_c1 = self.placement == 'decoder_bfe_rfe' and self.bfe_position == 'c1'
            bfe_chans = in_chans[0] if on_c1 else emb_chans
            rfe_chans = emb_chans
        self.bfa1 = BFE(bfe_chans, kernels=tc.BFE_KERNELS, fusion=tc.BFE_FUSION, combine=tc.BFE_COMBINE,
                        boundary_head=boundary_head) if tc.USE_BFE else None
        self.rrr = RRR(rfe_chans, ref_channels=2 if cfg.SOLVER.GAMMA > 0 else 0,
                       full_res=tc.RFE_FULL_RES) if tc.USE_RFE else None
        # 'decoder_parallel': the concatenated BFE and RFE outputs are fused back to emb_chans
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * emb_chans, emb_chans, kernel_size=1),
            nn.BatchNorm2d(emb_chans),
            nn.ReLU(inplace=True)
        ) if self.placement == 'decoder_parallel' and tc.USE_BFE and tc.USE_RFE else None

        self.pred = nn.Conv2d(emb_chans, vit_params['nclass'], 1)

    def _rfe(self, x):
        """The RFE, or its input when it is bypassed at test time (supp. Fig. 10)."""
        if self.bypass_rfe == 'resize':
            return F.interpolate(x, self.rrr.output_size(x.shape[2:]), mode='bilinear', align_corners=True), None
        if self.bypass_rfe == 'identity':
            return x, None
        return self.rrr(x)

    def _chain(self, x, rfe_first=False):
        """Applies BFE then RFE (or RFE then BFE); returns the features, boundary map and reflection mask."""
        b_map = ref = None
        if rfe_first and self.rrr is not None:
            x, ref = self._rfe(x)
        if self.bfa1 is not None:
            x, b_map = self.bfa1(x)
        if not rfe_first and self.rrr is not None:
            x, ref = self._rfe(x)
        return x, b_map, ref

    def _parallel(self, x):
        if self.fuse is None:
            return self._chain(x)
        fb, b_map = self.bfa1(x)
        fr, ref = self._rfe(x)
        fr = F.interpolate(fr, fb.shape[2:], mode='bilinear', align_corners=True)
        return self.fuse(torch.cat([fb, fr], dim=1)), b_map, ref

    def forward(self, c1, c2, c3, c4):
        size = c1.size()[2:]
        b_map = ref = None
        if self.placement.startswith('encoder'):
            c4, b_map, ref = self._chain(c4, rfe_first=self.placement == 'encoder_rfe_bfe')

        out = F.interpolate(self.head4(c4), size, mode='bilinear', align_corners=True)
        out += F.interpolate(self.head3(c3), size, mode='bilinear', align_corners=True)
        out += F.interpolate(self.head2(c2), size, mode='bilinear', align_corners=True)

        if self.placement == 'decoder_bfe_rfe':
            if self.bfa1 is not None and self.bfe_position == 'c1':
                c1, b_map = self.bfa1(c1)
            elif self.bfa1 is not None:
                out, b_map = self.bfa1(out)
            out = out + self.head1(c1)
            if self.rrr is not None:
                out, ref = self._rfe(out)
        else:
            out = out + self.head1(c1)
            if self.placement == 'decoder_rfe_bfe':
                out, b_map, ref = self._chain(out, rfe_first=True)
            elif self.placement == 'decoder_parallel':
                out, b_map, ref = self._parallel(out)

        return self.pred(out), b_map, ref

