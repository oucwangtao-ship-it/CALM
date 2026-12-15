"""Feature-level WCT bridge.

Transports the batch covariance of content tokens onto a style covariance
(whiten content, colour to the style) and, optionally, the mean as well.
"""

import torch

# Eigenvalue floor relative to the mean eigenvalue, to avoid whitening near-zero directions.
_WCT_EPS_REL = 1e-3


def _no_autocast():
    """Context manager that disables autocast (eigh needs fp32)."""
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "autocast"):
        try:
            return amp.autocast("cuda", enabled=False)
        except (TypeError, RuntimeError):
            pass
    return torch.cuda.amp.autocast(enabled=False)


def _eigh_robust(m):
    """Symmetric eigendecomposition with a CPU fallback for cuSOLVER failures."""
    try:
        return torch.linalg.eigh(m)
    except RuntimeError as e:
        msg = str(e).lower()
        if "cusolver" not in msg and "linalg" not in msg:
            raise
        mc = m.detach().float().cpu()
        mc = 0.5 * (mc + mc.transpose(-1, -2))
        ev, evec = torch.linalg.eigh(mc)
        return ev.to(m.device), evec.to(m.device)


def _stats_from_flat(flat_c: torch.Tensor):
    """flat_c [n, C] -> (mu [C], color [C, C] = U diag(sqrt(lambda)) U^T)."""
    with _no_autocast():
        mu = flat_c.mean(dim=0)
        xc = flat_c - mu
        n = max(xc.shape[0] - 1, 1)
        cov = (xc.t() @ xc) / n
        evals, evecs = _eigh_robust(cov)
        floor = _WCT_EPS_REL * evals.sum() / flat_c.shape[1] + 1e-12
        evals = evals.clamp_min(floor)
        color = (evecs * evals.sqrt().unsqueeze(0)) @ evecs.t()
    return mu, color


@torch.no_grad()
def style_stats_from_tokens(tokens: torch.Tensor):
    """Batch-level style statistics from tokens: (mu [C], color [C, C])."""
    with _no_autocast():
        x = tokens.detach().float()
        if x.dim() == 4:                       # [B, C, H, W] -> [B*H*W, C]
            x = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        else:                                  # [B, N, C]
            x = x.reshape(-1, x.shape[-1])
        return _stats_from_flat(x)


@torch.no_grad()
def style_stats_from_tokens_grid(tokens: torch.Tensor, grid: int = 2):
    """Per-block style statistics on a grid x grid split of the spatial tokens."""
    with _no_autocast():
        x = tokens.detach().float()
        if x.dim() != 4:
            return [style_stats_from_tokens(tokens)]
        b, c, h, w = x.shape
        gh, gw = h // grid, w // grid
        if gh < 1 or gw < 1:
            return [style_stats_from_tokens(tokens)]
        out = []
        for i in range(grid):
            for j in range(grid):
                blk = x[:, :, i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
                flat = blk.permute(0, 2, 3, 1).reshape(-1, c)
                out.append(_stats_from_flat(flat))
        return out


def wct_transfer_grid(content_tokens: torch.Tensor, stats_list, h: int, w: int,
                      grid: int = 2, **kw) -> torch.Tensor:
    """Apply wct_transfer per block on a grid x grid split of [B, N, C] tokens ([B, N, C])."""
    b, n, c = content_tokens.shape
    if h * w != n:
        return wct_transfer(content_tokens, stats_list[0], **kw)
    gh, gw = h // grid, w // grid
    if gh < 1 or gw < 1 or len(stats_list) < grid * grid:
        return wct_transfer(content_tokens, stats_list[0], **kw)
    img = content_tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)   # [B, C, H, W]
    rows = []
    for i in range(grid):
        cols = []
        for j in range(grid):
            blk = img[:, :, i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            bf = blk.permute(0, 2, 3, 1).reshape(b, gh * gw, c)
            o = wct_transfer(bf, stats_list[i * grid + j], **kw)
            cols.append(o.reshape(b, gh, gw, c).permute(0, 3, 1, 2))
        rows.append(torch.cat(cols, dim=3))
    out = torch.cat(rows, dim=2)
    return out.reshape(b, c, n).permute(0, 2, 1)


def wct_transfer(content_tokens: torch.Tensor, style_stats, alpha: float = 1.0,
                 transport_mean: bool = True) -> torch.Tensor:
    """Whiten the content covariance and colour it with the style covariance.

    Args:
        content_tokens: [B, N, C] tokens (any dtype; computed in fp32).
        style_stats: (mu_s, color_s) from style_stats_from_tokens.
        alpha: 1.0 = full WCT; smaller values interpolate with the input.
        transport_mean: also move the content mean to the style mean.
            False keeps the content mean (shape-only transport).
    """
    mu_s, color_s = style_stats
    dtype_in = content_tokens.dtype
    with _no_autocast():
        x = content_tokens
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        b, n, c = x.shape
        flat = x.reshape(b * n, c)
        mu_c = flat.mean(dim=0, keepdim=True)
        xc = flat - mu_c
        with torch.no_grad():
            xd = xc.detach()
            cov = (xd.t() @ xd) / max(xd.shape[0] - 1, 1)
            evals, evecs = _eigh_robust(cov)
            floor = _WCT_EPS_REL * evals.sum() / c + 1e-12
            evals = evals.clamp_min(floor)
            g = evals.rsqrt()
            whiten = (evecs * g.unsqueeze(0)) @ evecs.t()
        mu_dst = mu_s if transport_mean else mu_c
        out_flat = xc @ (whiten @ color_s) + mu_dst
        if alpha < 1.0:
            out_flat = alpha * out_flat + (1.0 - alpha) * flat
        out = out_flat.reshape(b, n, c)
    return out.to(dtype_in) if out.dtype != dtype_in else out
