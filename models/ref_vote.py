"""Reference vote: a second reading of the test batch landed onto source statistics.

The test batch is transported to the offline source statistics (WCT landing, shape
only in the mainline) and read by the same adapted model; the two logits are added
with a fixed weight.  The landing statistics are built offline from the source data
and are never updated at test time.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)


class SourceStatsLanding:
    """Offline clean-source statistics used as the landing target."""

    def __init__(self, stats_path, layers, device, n_pos, expect_l5_mu_min=None):
        _sd = torch.load(stats_path, map_location="cpu")["stats"]
        _miss = [int(L) for L in layers if str(int(L)) not in _sd]
        if _miss:
            raise KeyError(f"RF_SRC_STATS missing layers {_miss}; file has {sorted(_sd, key=int)}")
        self.styles = [None] * n_pos
        self.mask = [False] * n_pos
        for _L in layers:
            _mu, _color = _sd[str(int(_L))]
            self.styles[int(_L)] = (_mu.to(device), _color.to(device))
            self.mask[int(_L)] = True
        self.mu_norms = {int(k): round(float(v[0].norm()), 3) for k, v in _sd.items()}
        if expect_l5_mu_min is not None and "5" in _sd:
            _l5 = float(_sd["5"][0].norm())
            if _l5 < expect_l5_mu_min:
                raise ValueError(
                    f"RF_SRC_STATS mu.norm at L5 = {_l5:.3f} < {expect_l5_mu_min}; "
                    "the statistics do not match the feature space of the backbone")


class ReferenceVote:
    """Second reading of the test batch, landed onto the source statistics."""

    def __init__(self, landing=None, vote_w=1.0, n_pos=13, landing_mean=True):
        self.landing = landing
        self.vote_w = float(vote_w)
        self.n_pos = int(n_pos)
        self.landing_mean = bool(landing_mean)
        self.last_feats = None

    @property
    def usable(self):
        return self.landing is not None

    @classmethod
    def from_cfg(cls, cfg, device, n_pos, num_classes=None, **kwargs):
        S = cfg.STYLE
        if not bool(getattr(S, "SRCSTAT_LANDING", False)):
            raise ValueError("STYLE.SRCSTAT_LANDING must be True for the reference vote")
        stats_path = str(getattr(S, "RF_SRC_STATS", "") or "")
        if not stats_path or not os.path.isfile(stats_path):
            raise FileNotFoundError(f"STYLE.RF_SRC_STATS is invalid: '{stats_path}'")
        _lp = getattr(S, "RF_LANDING_POS", None)
        if _lp is None:
            _lp = getattr(S, "SRCSTAT_POS", 5)
        lpos = {int(_lp)} if isinstance(_lp, int) else {int(v) for v in _lp}
        landing = SourceStatsLanding(
            stats_path, lpos, device, n_pos,
            expect_l5_mu_min=20.0 if cfg.CORRUPTION.DATASET == "cifar100_c" else None)
        logger.info("reference vote: source-statistics landing | layers %s | mu.norm=%s",
                    sorted(lpos), landing.mu_norms)
        return cls(landing=landing, vote_w=float(getattr(S, "RF_VOTE_W", 1.0)),
                   n_pos=n_pos, landing_mean=bool(getattr(S, "RF_LANDING_MEAN", True)))

    @torch.no_grad()
    def restore(self, model, imgs, native_logits=None):
        if self.landing is None:
            return None
        feats = model.forward_features_wst(
            imgs, self.landing.styles, inject_pos=self.landing.mask,
            use_wct=True, wct_transport_mean=self.landing_mean)
        self.last_feats = feats.detach().float()
        return model.forward_fc(feats)

    def fuse(self, ens, rf_logits):
        if rf_logits is None:
            return ens
        return ens + self.vote_w * rf_logits
