"""CALM: Consistency-Anchored Landing with Bias Mitigation for continual test-time adaptation.

Mainline implementation (ImageNet-C / CIFAR-10-C / CIFAR-100-C, ViT-B/16 backbone).

For each test batch:
  1. theta_t reads the test batch; the same batch is read again after being landed
     onto the source statistics ('reference vote'), and the two logits are added.
  2. A proxy batch is transported onto the test batch's covariance by a feature-level
     WCT bridge (dose-decayed across layers). A relational anchor matches the
     cross-class pairwise angles of the proxy features to those of the frozen
     source model theta_0.
  3. Self-training uses symmetric cross-entropy of the native and the augmented
     test logits against the EMA teacher.
"""
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

from augmentations.transforms_cotta import get_tta_transforms
from datasets.data_loading import get_source_loader
from methods.base import TTAMethod
from models.ref_vote import ReferenceVote
from utils.losses import SymmetricCrossEntropy
from utils.misc import ema_update_model
from utils.registry import ADAPTATION_REGISTRY

logger = logging.getLogger(__name__)


@ADAPTATION_REGISTRY.register()
class CALM(TTAMethod):
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)

        batch_size_src = cfg.TEST.BATCH_SIZE if cfg.TEST.BATCH_SIZE > 1 else cfg.TEST.WINDOW_LENGTH
        data_root = os.path.join(cfg.DATA_DIR, "Syn_datasets") if cfg.SOURCE.USE_SYN else cfg.DATA_DIR
        _, self.src_loader = get_source_loader(
            dataset_name=cfg.CORRUPTION.DATASET,
            adaptation=cfg.MODEL.ADAPTATION,
            preprocess=model.model_preprocess,
            data_root_dir=data_root,
            batch_size=batch_size_src,
            ckpt_path=cfg.MODEL.CKPT_PATH,
            num_samples=cfg.SOURCE.NUM_SAMPLES,
            percentage=cfg.SOURCE.PERCENTAGE,
            workers=min(cfg.SOURCE.NUM_WORKERS, os.cpu_count()),
            use_synthetic=cfg.SOURCE.USE_SYN,
            model_arch=cfg.MODEL.ARCH,
        )
        self.src_loader_iter = iter(self.src_loader)

        self.lambda_ce_trg = cfg.STYLE.LAMBDA_CE_TRG
        self.m_teacher_momentum = cfg.M_TEACHER.MOMENTUM

        self.use_feat_wct = bool(getattr(cfg.STYLE, "USE_FeatWCT", False))
        self.wct_transport_mean = bool(getattr(cfg.STYLE, "WCT_TRANSPORT_MEAN", True))
        self.use_rel_anchor = bool(getattr(cfg.STYLE, "USE_RelAnchor", False))
        self.lambda_rel_anchor = float(getattr(cfg.STYLE, "LAMBDA_REL_ANCHOR", 1.0))
        self.rf_vote_w = float(getattr(cfg.STYLE, "RF_VOTE_W", 1.0))

        # Bridge injection positions: 0 = after patch embedding, i + 1 = after block i.
        self.st_layers = cfg.STYLE.ST_LAYERS
        self.st_dose_vec = list(getattr(cfg.STYLE, "ST_DOSE_VEC", []) or [])
        self.st_grid = int(getattr(cfg.STYLE, "ST_GRID", 1))
        inject_pos = [False] * 15
        for layer in self.st_layers:
            if layer >= 0:
                inject_pos[layer] = True
        self.pos = inject_pos

        # Frozen source model: the reference side of the relational anchor.
        self.frozen_model = self.copy_model(self.model)
        self.frozen_model.eval()
        for p in self.frozen_model.parameters():
            p.requires_grad_(False)

        # Second reading of the test batch, landed onto the source statistics.
        self.ref_vote = ReferenceVote.from_cfg(
            cfg, self.device, n_pos=len(self.model.blocks) + 1, num_classes=num_classes)

        self.tta_transform = get_tta_transforms(self.img_size)
        self.symmetric_cross_entropy = SymmetricCrossEntropy()

        self.model_ema = self.copy_model(self.model)
        for param in self.model_ema.parameters():
            param.detach_()

        self.num_batches = 0

        logger.info("feature bridge: %s | layers=%s dose=%s grid=%d transport_mean=%s",
                    "WCT" if self.use_feat_wct else "AdaIN", self.st_layers,
                    self.st_dose_vec, self.st_grid, self.wct_transport_mean)
        if self.use_rel_anchor:
            logger.info("relational anchor enabled: lambda=%.1f (cross-class pairwise angles)",
                        self.lambda_rel_anchor)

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
            else:
                m.requires_grad_(True)

    @staticmethod
    def _pair_rel_loss(feats_cur, feats_ref, labels):
        """Cross-class pairwise angle consistency.

        L = mean_{(i, j): y_i != y_j} (cos(f_i, f_j) - cos(f_i^ref, f_j^ref))^2
        """
        lab = labels.long().reshape(-1)
        z = F.normalize(feats_cur.float(), dim=1, eps=1e-6)
        zr = F.normalize(feats_ref.float(), dim=1, eps=1e-6)
        mask = lab[:, None] != lab[None, :]
        n_pair = int(mask.sum().item()) // 2
        if n_pair == 0:
            return None, 0
        d = (z @ z.t() - zr @ zr.t())[mask]
        return (d ** 2).mean(), n_pair

    def _rel_anchor_loss(self, feats_cur, imgs_src, labels):
        with torch.no_grad():
            ref = self.frozen_model.forward_features_rst(imgs_src)
            if isinstance(ref, tuple):
                ref = ref[0]
            ref = ref.float()
        return self._pair_rel_loss(feats_cur, ref, labels)

    def loss_calculation(self, x):
        imgs_test = x[0]
        self.num_batches += 1

        features_test, cur_styles = self.model.forward_features_rst(
            imgs_test, return_style=True, return_wct=self.use_feat_wct,
            st_grid=self.st_grid)
        outputs_test = self.model.forward_fc(features_test)

        outputs_test_rf = None
        if self.rf_vote_w > 0.0:
            outputs_test_rf = self.ref_vote.restore(self.model, imgs_test)

        aug_imgs = self.tta_transform(imgs_test)
        features_aug_test = self.model.forward_features_rst(aug_imgs)
        outputs_aug_test = self.model.forward_fc(features_aug_test)

        outputs_ema = self.model_ema(imgs_test)

        # Self-training against the EMA teacher.
        sce = (0.5 * self.symmetric_cross_entropy(outputs_test, outputs_ema)
               + 0.5 * self.symmetric_cross_entropy(outputs_aug_test, outputs_ema))
        loss = self.lambda_ce_trg * sce.mean(0)
        log_data = {"losses/loss_self_training": float(loss.item())}

        if self.use_rel_anchor:
            try:
                batch = next(self.src_loader_iter)
            except StopIteration:
                self.src_loader_iter = iter(self.src_loader)
                batch = next(self.src_loader_iter)
            imgs_src, labels_src = batch[0].to(self.device), batch[1].to(self.device)

            features_src = self.model.forward_features_wst(
                imgs_src, cur_styles, inject_pos=self.pos,
                use_wct=self.use_feat_wct, wct_transport_mean=self.wct_transport_mean,
                wct_dose_vec=self.st_dose_vec)

            loss_rel, n_used = self._rel_anchor_loss(features_src, imgs_src, labels_src)
            if loss_rel is not None:
                loss = loss + self.lambda_rel_anchor * loss_rel
                log_data["losses/loss_rel_anchor"] = float(loss_rel.item())
            log_data["dbg/rel_valid_cls"] = float(n_used)

            if self.num_batches == 1:
                logger.info("[RelAnchor] first batch: loss=%s units=%d (proxy batch %d)",
                            None if loss_rel is None else round(float(loss_rel.item()), 5),
                            n_used, int(labels_src.numel()))

        if self.cfg.USE_WANDB:
            wandb.log(log_data, step=self.num_batches)

        outputs = {"ensemble": outputs_test + outputs_ema,
                   "outputs_test": outputs_test,
                   "outputs_ema": outputs_ema}
        if outputs_test_rf is not None:
            outputs["outputs_test_rf"] = outputs_test_rf
            outputs["ensemble"] = self.ref_vote.fuse(outputs_test, outputs_test_rf)
        return outputs, loss

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        if self.mixed_precision and self.device == "cuda":
            with torch.cuda.amp.autocast():
                outputs, loss = self.loss_calculation(x)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
        else:
            outputs, loss = self.loss_calculation(x)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

        self.model_ema = ema_update_model(
            model_to_update=self.model_ema,
            model_to_merge=self.model,
            momentum=self.m_teacher_momentum,
            device=self.device,
            update_all=True,
        )
        return outputs
