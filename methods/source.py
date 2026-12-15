"""Source: zero-adaptation baseline (no online updates).

The frozen source model predicts on the corrupted input (z_t). A reference vote
(z_r) re-reads the input after restoring it with the offline flow and landing it
onto offline source statistics. The two logits are fused with a fixed weight:
  ensemble = z_t + w * z_r
"""
from copy import deepcopy

import torch

from methods.base import TTAMethod
from models.ref_vote import ReferenceVote
from utils.registry import ADAPTATION_REGISTRY


@ADAPTATION_REGISTRY.register()
class Source(TTAMethod):
    """Zero-adaptation baseline with a fixed-weight reference vote."""

    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        # Reference vote on the frozen source model (nothing is updated, so it does not drift).
        self.ref_vote = ReferenceVote.from_cfg(
            cfg, self.device, n_pos=len(self.model.blocks) + 1, num_classes=num_classes)
        self.rf_vote_w = float(getattr(cfg.STYLE, "RF_VOTE_W", 1.0))

    # No adaptation: freeze all parameters, no optimizer.
    def configure_model(self):
        self.model.eval()
        self.model.requires_grad_(False)

    def copy_model_and_optimizer(self):
        model_states = [deepcopy(model.state_dict()) for model in self.models]
        return model_states, None

    def reset(self):
        for model, model_state in zip(self.models, self.model_states):
            model.load_state_dict(model_state, strict=True)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        imgs = x[0]
        with torch.no_grad():
            if self.mixed_precision and self.device == "cuda":
                with torch.cuda.amp.autocast():
                    z_t = self.model(imgs)
                    z_r = self.ref_vote.restore(self.model, imgs, z_t)
            else:
                z_t = self.model(imgs)
                z_r = self.ref_vote.restore(self.model, imgs, z_t)
        outputs = {"outputs_test": z_t, "ensemble": z_t}
        if z_r is not None:
            outputs["outputs_test_rf"] = z_r
            outputs["ensemble"] = self.ref_vote.fuse(outputs["ensemble"], z_r)
        return outputs
