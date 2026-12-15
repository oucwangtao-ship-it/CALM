"""Tent: entropy-minimisation baseline.

Only LayerNorm affine parameters are updated. A reference vote (z_r) is computed
with the frozen source-space snapshot before the update and fused with a fixed
weight:
  ensemble = z_t + 1.0 * z_r
"""
import torch
import torch.nn as nn

from methods.base import TTAMethod
from models.ref_vote import ReferenceVote
from utils.losses import Entropy
from utils.registry import ADAPTATION_REGISTRY


@ADAPTATION_REGISTRY.register()
class Tent(TTAMethod):
    """Entropy minimisation (LayerNorm affine only) with a reference vote."""

    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        self.softmax_entropy = Entropy()
        # Reference vote: frozen snapshot of the source model before adaptation.
        self._rf_frozen_model = self.copy_model(self.model)
        self._rf_frozen_model.eval()
        for _p in self._rf_frozen_model.parameters():
            _p.requires_grad_(False)
        self.ref_vote = ReferenceVote.from_cfg(
            cfg, self.device, n_pos=len(self.model.blocks) + 1, num_classes=num_classes,
            reader_model=self._rf_frozen_model)

    def configure_model(self):
        self.model.eval()
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            elif isinstance(m, nn.BatchNorm1d):
                m.train()
                m.requires_grad_(True)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                m.requires_grad_(True)

    def collect_params_vit(self):
        """Tent protocol: only LayerNorm affine parameters (the base class collects every
        trainable parameter; narrow it here so future configure_model changes cannot add more)."""
        params, names = [], []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                for np, p in m.named_parameters():
                    if np in ("weight", "bias"):
                        params.append(p)
                        names.append(f"{nm}.{np}")
        return params, names

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        imgs_test = x[0]
        # Host forward pass (gradients are kept for the entropy loss).
        if self.mixed_precision and self.device == "cuda":
            with torch.cuda.amp.autocast():
                z_t_pre = self.model(imgs_test)
        else:
            z_t_pre = self.model(imgs_test)
        # Reference vote (inference only): computed on the model state before this update.
        z_r = None
        with torch.no_grad():
            z_r = self.ref_vote.restore(self.model, imgs_test, z_t_pre.detach())
        loss = self.softmax_entropy(z_t_pre).mean(0)
        if self.mixed_precision and self.device == "cuda":
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()
        self.optimizer.zero_grad()
        outputs = {"outputs_test": z_t_pre.detach(), "ensemble": z_t_pre.detach()}
        if z_r is not None:
            outputs["outputs_test_rf"] = z_r
            outputs["ensemble"] = self.ref_vote.fuse(outputs["ensemble"], z_r)
        return outputs
