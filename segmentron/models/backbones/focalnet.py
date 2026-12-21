"""FocalNet backbone (Yang et al., Focal Modulation Networks, NeurIPS 2022), used in supp. Fig. 5.

The modules follow the official classification code (github.com/microsoft/FocalNet), so the official ImageNet
checkpoints (focalnet_{tiny,small,base}_{srf,lrf}.pth) load with their own key names; timm checkpoints
(timm/focalnet_*.ms_in1k) are converted. Only the T/S/B models are implemented (no layer scale, post-norm or
overlapped downsampling, which the large models use). For dense prediction every stage output is normalized,
as in the official detection and segmentation backbones, and inputs need not be multiples of 32.
"""
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_

from .build import BACKBONE_REGISTRY

__all__ = ['FocalNet']


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class FocalModulation(nn.Module):
    """Hierarchical depth-wise contextualization, gated aggregation and modulation of the query."""
    def __init__(self, dim, focal_window, focal_level, focal_factor=2, proj_drop=0.):
        super().__init__()
        self.focal_level = focal_level
        self.f = nn.Linear(dim, 2 * dim + (focal_level + 1))
        self.h = nn.Conv2d(dim, dim, kernel_size=1)
        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.focal_layers = nn.ModuleList()
        for k in range(focal_level):
            kernel_size = focal_factor * k + focal_window
            self.focal_layers.append(nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=kernel_size, groups=dim, padding=kernel_size // 2, bias=False),
                nn.GELU()))

    def forward(self, x):
        """x: (B, H, W, C)"""
        C = x.shape[-1]
        x = self.f(x).permute(0, 3, 1, 2).contiguous()
        q, ctx, gates = torch.split(x, (C, C, self.focal_level + 1), 1)

        ctx_all = 0
        for level in range(self.focal_level):
            ctx = self.focal_layers[level](ctx)
            ctx_all = ctx_all + ctx * gates[:, level:level + 1]
        ctx_global = self.act(ctx.mean(2, keepdim=True).mean(3, keepdim=True))
        ctx_all = ctx_all + ctx_global * gates[:, self.focal_level:]

        x_out = (q * self.h(ctx_all)).permute(0, 2, 3, 1).contiguous()
        return self.proj_drop(self.proj(x_out))


class FocalNetBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4., drop=0., drop_path=0., focal_level=2, focal_window=3):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.modulation = FocalModulation(dim, focal_window=focal_window, focal_level=focal_level, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        x = self.modulation(self.norm1(x).view(B, H, W, C)).view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    """Non-overlapping patch embedding; the input is zero-padded to a multiple of the patch size."""
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        H, W = x.shape[2:]
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        x = self.proj(x)
        H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class BasicLayer(nn.Module):
    """One stage: its blocks, then the 2x downsampling to the next stage (applied by FocalNet.forward)."""
    def __init__(self, dim, out_dim, depth, mlp_ratio=4., drop=0., drop_path=(), focal_level=2, focal_window=3):
        super().__init__()
        self.blocks = nn.ModuleList([
            FocalNetBlock(dim, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path[i],
                          focal_level=focal_level, focal_window=focal_window)
            for i in range(depth)])
        self.downsample = PatchEmbed(patch_size=2, in_chans=dim, embed_dim=out_dim) if out_dim else None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        return x


class FocalNet(nn.Module):
    def __init__(self, embed_dim=96, depths=(2, 2, 6, 2), focal_levels=(2, 2, 2, 2), focal_windows=(3, 3, 3, 3),
                 mlp_ratio=4., drop_rate=0., drop_path_rate=0.1, in_chans=3):
        super().__init__()
        num_stages = len(depths)
        self.embed_dims = [embed_dim * 2 ** i for i in range(num_stages)]
        self.patch_embed = PatchEmbed(patch_size=4, in_chans=in_chans, embed_dim=self.embed_dims[0])
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList([
            BasicLayer(self.embed_dims[i], self.embed_dims[i + 1] if i < num_stages - 1 else None, depths[i],
                       mlp_ratio=mlp_ratio, drop=drop_rate, drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                       focal_level=focal_levels[i], focal_window=focal_windows[i])
            for i in range(num_stages)])

        # not in the ImageNet checkpoints, whose classifier ('norm', 'head') is unused
        self.out_norms = nn.ModuleList([nn.LayerNorm(dim) for dim in self.embed_dims])
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def convert_pretrained(self, state_dict):
        """Maps timm checkpoints to the official key names used here: the inverse of timm's
        checkpoint_filter_fn. Official checkpoints are returned unchanged."""
        if 'stem.proj.weight' not in state_dict:
            return state_dict
        own = self.state_dict()
        out = {}
        for k, v in state_dict.items():
            k = k.replace('stem.', 'patch_embed.')
            # timm downsamples at the start of the next stage, the official code at the end of the stage
            k = re.sub(r'layers\.(\d+)\.downsample', lambda m: 'layers.{}.downsample'.format(int(m.group(1)) - 1), k)
            k = k.replace('head.fc.', 'head.')
            # timm uses 1x1 convolutions where the official code uses linear layers
            if k in own and own[k].shape != v.shape and own[k].numel() == v.numel():
                v = v.reshape(own[k].shape)
            out[k] = v
        return out

    def forward(self, x):
        """Returns the four stage outputs as (B, C, H, W) maps at strides 4, 8, 16 and 32."""
        x, H, W = self.patch_embed(x)
        x = self.pos_drop(x)
        outs = []
        for layer, norm in zip(self.layers, self.out_norms):
            x = layer(x, H, W)
            outs.append(norm(x).view(-1, H, W, x.shape[-1]).permute(0, 3, 1, 2).contiguous())
            if layer.downsample is not None:
                x, H, W = layer.downsample(x.transpose(1, 2).reshape(x.shape[0], -1, H, W))
        return outs


# Called with the norm layer of the segmentation model, which FocalNet does not use (it uses LayerNorm).
# srf: focal level 2 (kernels 3, 5); lrf: focal level 3 (kernels 3, 5, 7).
@BACKBONE_REGISTRY.register()
def focalnet_tiny_srf(norm_layer=None):
    return FocalNet(embed_dim=96, depths=(2, 2, 6, 2))


@BACKBONE_REGISTRY.register()
def focalnet_small_srf(norm_layer=None):
    return FocalNet(embed_dim=96, depths=(2, 2, 18, 2))


@BACKBONE_REGISTRY.register()
def focalnet_base_srf(norm_layer=None):
    return FocalNet(embed_dim=128, depths=(2, 2, 18, 2))


@BACKBONE_REGISTRY.register()
def focalnet_tiny_lrf(norm_layer=None):
    return FocalNet(embed_dim=96, depths=(2, 2, 6, 2), focal_levels=(3, 3, 3, 3))


@BACKBONE_REGISTRY.register()
def focalnet_small_lrf(norm_layer=None):
    return FocalNet(embed_dim=96, depths=(2, 2, 18, 2), focal_levels=(3, 3, 3, 3))


@BACKBONE_REGISTRY.register()
def focalnet_base_lrf(norm_layer=None):
    return FocalNet(embed_dim=128, depths=(2, 2, 18, 2), focal_levels=(3, 3, 3, 3))
