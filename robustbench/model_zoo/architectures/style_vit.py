"""ViT backbone with a feature-level style bridge (WCT / AdaIN).

The model exposes two forward entry points used by CALM:
  * forward_features_rst(x, return_style=True) -- plain forward, optionally
    collecting per-layer style statistics (batch means and covariances);
  * forward_features_wst(x, styles, inject_pos) -- forward that injects the
    given style statistics at the selected positions.
"""
import logging
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt_fn
from timm.models.vision_transformer import VisionTransformer
from timm.models.helpers import build_model_with_cfg, resolve_pretrained_cfg

from .wide_resnet import get_style, style_inject
from models.feat_wct import (style_stats_from_tokens, wct_transfer,
                             style_stats_from_tokens_grid, wct_transfer_grid)
from robustbench.model_zoo.architectures.utils_architectures import ImageNormalizer

_logger = logging.getLogger(__name__)

IMAGENET_INCEPTION_MEAN = (0.5, 0.5, 0.5)
IMAGENET_INCEPTION_STD = (0.5, 0.5, 0.5)

# Gradient checkpointing over the transformer blocks (saves memory when enabled).
_GRAD_CKPT = __import__("os").environ.get("CAST_GRAD_CKPT", "0").strip() == "1"


def _run_block(block, x):
    if _GRAD_CKPT and torch.is_grad_enabled():
        return _ckpt_fn(block, x, use_reentrant=False)
    return block(x)


def resize_pos_embed(posemb, posemb_new, num_tokens=1, gs_new=()):
    """Rescale the grid of position embeddings when loading from state_dict."""
    _logger.info('Resized position embedding: %s to %s', posemb.shape, posemb_new.shape)
    ntok_new = posemb_new.shape[1]
    if num_tokens:
        posemb_tok, posemb_grid = posemb[:, :num_tokens], posemb[0, num_tokens:]
        ntok_new -= num_tokens
    else:
        posemb_tok, posemb_grid = posemb[:, :0], posemb[0]
    gs_old = int(math.sqrt(len(posemb_grid)))
    if not len(gs_new):
        gs_new = [int(math.sqrt(ntok_new))] * 2
    assert len(gs_new) >= 2
    _logger.info('Position embedding grid-size from %s to %s', [gs_old, gs_old], gs_new)
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=gs_new, mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_new[0] * gs_new[1], -1)
    return torch.cat([posemb_tok, posemb_grid], dim=1)


def checkpoint_filter_fn(state_dict, model):
    """Convert patch embedding weight from manual patchify + linear proj to conv."""
    out_dict = {}
    if 'model' in state_dict:
        state_dict = state_dict['model']
    for k, v in state_dict.items():
        if 'patch_embed.proj.weight' in k and len(v.shape) < 4:
            O, I, H, W = model.patch_embed.proj.weight.shape
            v = v.reshape(O, -1, H, W)
        elif k == 'pos_embed' and v.shape != model.pos_embed.shape:
            v = resize_pos_embed(
                v, model.pos_embed, getattr(model, 'num_tokens', 1), model.patch_embed.grid_size)
        out_dict[k] = v
    return out_dict


def _build_style_vit(variant, pretrained):
    kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12)
    pretrained_cfg = resolve_pretrained_cfg(variant)
    model = build_model_with_cfg(
        style_vit, variant, pretrained,
        pretrained_cfg=pretrained_cfg,
        pretrained_filter_fn=checkpoint_filter_fn,
        **kwargs)
    model.ctta_img_norm = ImageNormalizer(IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD)
    return model


def style_vit_base_patch16_224(variant, pretrained=True):
    return _build_style_vit(variant, pretrained)


def style_vit_base_patch16_384(variant, pretrained=False):
    return _build_style_vit(variant, pretrained)


class style_vit(VisionTransformer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ctta_img_norm = None

    @staticmethod
    def _style_entry(tokens, use_wct, grid):
        if not use_wct:
            return get_style(tokens)
        d = {"wct": style_stats_from_tokens(tokens)}
        if grid > 1:
            d["wct_grid"] = style_stats_from_tokens_grid(tokens, grid=grid)
            d["grid_n"] = grid
        return d

    def forward_features_rst(self, x, return_style=False, need_norm=True,
                             return_wct=False, st_grid=1):
        """Plain forward; optionally return CLS token and per-layer style statistics.

        Args:
            return_style: also return the list of style statistics.
            return_wct: styles are batch covariances (mu, color) instead of AdaIN statistics.
            st_grid: spatial grid for the patch-embedding style (1 = global).
        """
        if self.ctta_img_norm is not None and need_norm:
            x = self.ctta_img_norm(x)

        style_list = []
        x = self.patch_embed(x)
        B, N, C = x.shape
        patch_h = patch_w = int(math.sqrt(N))

        if return_style:
            tokens = x.permute(0, 2, 1).reshape(B, C, patch_h, patch_w)
            style_list.append(self._style_entry(tokens, return_wct, st_grid))

        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        for block in self.blocks:
            x = _run_block(block, x)
            if return_style:
                tokens = x[:, 1:, :].permute(0, 2, 1).reshape(B, C, patch_h, patch_w)
                style_list.append(self._style_entry(tokens, return_wct, 1))

        x = self.norm(x)
        if return_style:
            return x[:, 0], style_list
        return x[:, 0]

    @staticmethod
    def _inject_tokens(tokens, style, use_wct, wct_transport_mean=True, wct_alpha=1.0):
        if not use_wct:
            return style_inject(tokens, style)
        b, c, h, w = tokens.shape
        tt = tokens.permute(0, 2, 3, 1).reshape(b, h * w, c)
        if isinstance(style, dict) and style.get("wct_grid") is not None:
            tt = wct_transfer_grid(tt, style["wct_grid"], h, w,
                                   grid=int(style.get("grid_n", 2)),
                                   transport_mean=wct_transport_mean, alpha=wct_alpha)
        else:
            _st = style["wct"] if isinstance(style, dict) else style
            tt = wct_transfer(tt, _st, transport_mean=wct_transport_mean,
                              alpha=wct_alpha)
        return tt.reshape(b, h, w, c).permute(0, 3, 1, 2)

    def forward_features_wst(self, x, styles=None, inject_pos=None, need_norm=True,
                             use_wct=False, wct_transport_mean=True, wct_dose_vec=None):
        """Forward with style injection at the positions flagged in inject_pos.

        Args:
            styles: per-position style statistics (list of length len(blocks) + 1).
            inject_pos: list of bool flags; position 0 is after patch embedding,
                position i + 1 is after block i.
            use_wct: True -> WCT injection, False -> AdaIN (style_inject).
            wct_transport_mean: whether WCT also transports the mean.
            wct_dose_vec: optional per-position dose (alpha); missing positions use 1.0.
        """
        if self.ctta_img_norm is not None and need_norm:
            x = self.ctta_img_norm(x)

        if inject_pos is None:
            inject_pos = [True] * (len(self.blocks) + 1)

        dose = list(wct_dose_vec) if wct_dose_vec else []

        def _dose(p):
            return float(dose[p]) if p < len(dose) else 1.0

        x = self.patch_embed(x)
        B, N, C = x.shape
        patch_h = patch_w = int(math.sqrt(N))

        if inject_pos[0]:
            tokens = x.permute(0, 2, 1).reshape(B, C, patch_h, patch_w)
            tokens = self._inject_tokens(tokens, styles[0], use_wct,
                                         wct_transport_mean, wct_alpha=_dose(0))
            x = tokens.reshape(B, C, -1).permute(0, 2, 1)

        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        for i, block in enumerate(self.blocks):
            x = _run_block(block, x)
            if inject_pos[i + 1]:
                tokens = x[:, 1:, :].permute(0, 2, 1).reshape(B, C, patch_h, patch_w)
                tokens = self._inject_tokens(tokens, styles[i + 1], use_wct,
                                             wct_transport_mean, wct_alpha=_dose(i + 1))
                tokens = tokens.reshape(B, C, -1).permute(0, 2, 1)
                x = torch.cat([x[:, :1, :], tokens], dim=1)

        x = self.norm(x)
        return x[:, 0]

    def forward(self, x, return_style=False, styles=None, inject_pos=None):
        if self.ctta_img_norm is not None:
            x = self.ctta_img_norm(x)
        if return_style:
            x, style_list = self.forward_features_rst(x, return_style=True, need_norm=False)
            return self.head(x), style_list
        if styles is not None:
            x = self.forward_features_wst(x, styles, inject_pos, need_norm=False)
            return self.head(x)
        return self.head(self.forward_features_rst(x, need_norm=False))

    def forward_fc(self, x):
        return self.head(x)
