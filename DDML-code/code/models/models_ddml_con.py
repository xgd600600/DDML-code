from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Callable, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# Utils
# ============================================================

def stable_corr_abs(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Numerically-stable abs Pearson corr.
    """
    x = x - x.mean()
    y = y - y.mean()
    vx = (x * x).mean()
    vy = (y * y).mean()
    cov = (x * y).mean()
    corr = cov / (torch.sqrt(vx + eps) * torch.sqrt(vy + eps) + eps)
    return torch.abs(corr)


def to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32, device=device)


def standardize_np(x: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, float, float]:
    mu = float(np.mean(x))
    sd = float(np.std(x) + eps)
    return (x - mu) / sd, mu, sd


# ============================================================
# HSIC utilities (optimized)
# ============================================================

def _rbf_kernel(x: torch.Tensor, sigma: Optional[float] = None) -> torch.Tensor:
    """
    RBF kernel with robust median heuristic.
    """
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    dist = x_norm + x_norm.T - 2.0 * (x @ x.T)
    dist = torch.clamp(dist, min=0.0)

    if sigma is None:
        vals = dist[dist > 0]
        if vals.numel() < 1:
            sigma = torch.tensor(1.0, device=x.device)
        else:
            med = torch.median(vals).detach()
            sigma = torch.sqrt(med + 1e-8)
            sigma = torch.clamp(sigma, min=1e-3)

    gamma = 1.0 / (2.0 * sigma ** 2 + 1e-8)
    return torch.exp(-gamma * dist)


def hsic_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    sigma_x: Optional[float] = None,
    sigma_y: Optional[float] = None,
) -> torch.Tensor:
    """
    HSIC estimator with RBF kernels.
    """
    n = x.shape[0]
    if n < 4:
        return torch.tensor(0.0, device=x.device)

    Kx = _rbf_kernel(x, sigma_x)
    Ky = _rbf_kernel(y, sigma_y)

    H = torch.eye(n, device=x.device) - (1.0 / n) * torch.ones((n, n), device=x.device)
    Kc = H @ Kx @ H
    Lc = H @ Ky @ H

    return (Kc * Lc).sum() / ((n - 1) ** 2 + 1e-8)


def hsic_loss_subsample(
    x: torch.Tensor,
    y: torch.Tensor,
    max_points: int = 128,
) -> torch.Tensor:
    """
    Subsample HSIC to reduce O(n^2) memory/time when batch size is big.
    """
    n = x.shape[0]
    if n <= max_points:
        return hsic_loss(x, y)

    idx = torch.randperm(n, device=x.device)[:max_points]
    return hsic_loss(x[idx], y[idx])


# ============================================================
# Z-Encoder
# ============================================================

class Encoder(nn.Module):
    def __init__(self, x_dim: int, h_dim: int, zc_dim: int, zt_dim: int, zy_dim: int):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(x_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
        )
        self.to_zc = nn.Linear(h_dim, zc_dim)
        self.to_zt = nn.Linear(h_dim, zt_dim)
        self.to_zy = nn.Linear(h_dim, zy_dim)

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.to_zc(h), self.to_zt(h), self.to_zy(h)


# ============================================================
# Proxy nuisance (encoder training only) - continuous T
# ============================================================

class ProxyNuisance(nn.Module):
    """
    Continuous treatment proxy nuisance:
      - t_hat: regression head (MSE)
      - y_hat: regression head (MSE)
    """
    def __init__(self, zc_dim: int, zt_dim: int, zy_dim: int, hidden: int):
        super().__init__()
        self.m_head = nn.Sequential(
            nn.Linear(zc_dim + zt_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.l_head = nn.Sequential(
            nn.Linear(zc_dim + zy_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, zc, zt, zy):
        t_hat = self.m_head(torch.cat([zc, zt], dim=1)).squeeze(1)
        y_hat = self.l_head(torch.cat([zc, zy], dim=1)).squeeze(1)
        return t_hat, y_hat


# ============================================================
# Config (continuous + DML-aligned orth regularization)
# ============================================================

@dataclass
class DDMLConfig:
    h_dim: int = 64
    zc_dim: int = 16
    zt_dim: int = 8
    zy_dim: int = 8

    proxy_hidden: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4

    epochs: int = 120
    batch_size: int = 256
    patience: int = 10

    lambda_decorr: float = 1.0   # HSIC weight
    lambda_orth: float = 0.2     # score-orth weight (with warmup/ramp below)

    # --- NEW: stabilize orth regularization (same as “上述算法”) ---
    orth_warmup_epochs: int = 10     # first N epochs: no orth loss
    orth_ramp_epochs: int = 10       # then linearly ramp to full lambda_orth
    orth_loss_type: str = "moment"   # "moment" (|E[v*u]|) or "corr" (|Corr(v,u)|)
    orth_square: bool = False        # square the orth penalty (smoother), optional

    # Optimizations
    grad_clip: float = 5.0
    hsic_subsample: int = 128
    standardize_proxy_target: bool = True  # standardize T/Y during proxy training


# ============================================================
# Z-based Decoupled DML (continuous treatment, DML-aligned orth)
# ============================================================

class BasedDDML:
    """
    Z-based Decoupled Double Machine Learning (PLR) for continuous treatment.

    External nuisance learners:
      - build_m_learner(): regressor for T ~ [Zc, Zt]
      - build_l_learner(): regressor for Y ~ [Zc, Zy]
    """

    def __init__(
        self,
        n_folds: int,
        cfg: DDMLConfig,
        build_m_learner: Callable[[], object],
        build_l_learner: Callable[[], object],
        seed: int = 0,
        device: Optional[str] = None,
        verbose: bool = False,
    ):
        self.n_folds = int(n_folds)
        self.cfg = cfg
        self.build_m_learner = build_m_learner
        self.build_l_learner = build_l_learner
        self.seed = int(seed)
        self.verbose = bool(verbose)

        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tau_: Optional[float] = None

    # --------------------------------------------------------
    # Warmup + ramp for orth weight
    # --------------------------------------------------------

    def _orth_weight(self, epoch_idx: int) -> float:
        w = float(self.cfg.lambda_orth)
        warm = int(getattr(self.cfg, "orth_warmup_epochs", 0))
        ramp = int(getattr(self.cfg, "orth_ramp_epochs", 0))

        if w <= 0:
            return 0.0
        if warm > 0 and epoch_idx < warm:
            return 0.0
        if ramp <= 0:
            return w

        t = (epoch_idx - warm + 1) / float(ramp)
        t = max(0.0, min(1.0, t))
        return w * t

    # --------------------------------------------------------
    # DML-aligned score orthogonality penalty
    # --------------------------------------------------------

    def _score_orth_loss(self, v: torch.Tensor, e: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        v = T - m_hat
        e = Y - g_hat
        theta_b = argmin E[(e - theta v)^2] on batch (detached)
        u = e - theta_b v
        Penalize either |E[v*u]| ("moment") or |Corr(v,u)| ("corr").
        """
        vv = (v * v).mean()
        if torch.isnan(vv) or vv < eps:
            return torch.tensor(0.0, device=v.device)

        theta_b = (v * e).mean() / vv.clamp_min(eps)
        theta_b = theta_b.detach()  # IMPORTANT: avoid “gaming” theta in training
        u = e - theta_b * v

        mode = getattr(self.cfg, "orth_loss_type", "moment")
        if mode == "corr":
            pen = stable_corr_abs(v, u, eps=eps)
        else:
            pen = torch.abs((v * u).mean())

        if getattr(self.cfg, "orth_square", False):
            pen = pen * pen
        return pen

    # --------------------------------------------------------
    # Train encoder + proxy nuisance on training folds only
    # --------------------------------------------------------

    def _train_encoder_proxy(self, X, T, Y, fold_seed: int) -> Encoder:
        torch.manual_seed(fold_seed)
        np.random.seed(fold_seed)

        enc = Encoder(
            x_dim=X.shape[1],
            h_dim=self.cfg.h_dim,
            zc_dim=self.cfg.zc_dim,
            zt_dim=self.cfg.zt_dim,
            zy_dim=self.cfg.zy_dim,
        ).to(self.device)

        proxy = ProxyNuisance(
            zc_dim=self.cfg.zc_dim,
            zt_dim=self.cfg.zt_dim,
            zy_dim=self.cfg.zy_dim,
            hidden=self.cfg.proxy_hidden,
        ).to(self.device)

        opt = optim.AdamW(
            list(enc.parameters()) + list(proxy.parameters()),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        mse = nn.MSELoss()

        # Standardize proxy targets (important for stable proxy training)
        if self.cfg.standardize_proxy_target:
            Tn, _, _ = standardize_np(T)
            Yn, _, _ = standardize_np(Y)
        else:
            Tn, Yn = T, Y

        X_t = to_tensor(X, self.device)
        T_t = to_tensor(Tn, self.device)
        Y_t = to_tensor(Yn, self.device)

        n = X_t.shape[0]
        bs = min(self.cfg.batch_size, n)

        best_loss = float("inf")
        bad = 0
        best_state = None

        enc.train()
        proxy.train()

        for ep in range(self.cfg.epochs):
            idx = torch.randperm(n, device=self.device)
            lam_orth = self._orth_weight(ep)

            epoch_loss = 0.0
            steps = 0

            for i in range(0, n, bs):
                xb = X_t[idx[i:i + bs]]
                tb = T_t[idx[i:i + bs]]
                yb = Y_t[idx[i:i + bs]]

                opt.zero_grad(set_to_none=True)

                zc, zt, zy = enc(xb)
                t_hat, y_hat = proxy(zc, zt, zy)

                # proxy supervision
                loss_t = mse(t_hat, tb)
                loss_y = mse(y_hat, yb)

                # HSIC decorrelation (subsample for efficiency)
                max_p = int(self.cfg.hsic_subsample)
                loss_decorr = (
                    hsic_loss_subsample(zc, zt, max_points=max_p) +
                    hsic_loss_subsample(zc, zy, max_points=max_p) +
                    hsic_loss_subsample(zt, zy, max_points=max_p)
                )

                # -----------------------------
                # DML-aligned score orthogonality
                # v = tb - t_hat
                # e = yb - y_hat
                # loss_orth = |E[v*u]| or |Corr(v,u)|
                # -----------------------------
                v = tb - t_hat
                e = yb - y_hat
                loss_orth = self._score_orth_loss(v, e)

                loss = (
                    loss_t +
                    loss_y +
                    self.cfg.lambda_decorr * loss_decorr +
                    lam_orth * loss_orth
                )

                loss.backward()

                if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(enc.parameters()) + list(proxy.parameters()),
                        max_norm=float(self.cfg.grad_clip)
                    )

                opt.step()

                epoch_loss += float(loss.item())
                steps += 1

            epoch_loss /= max(steps, 1)

            # early stop by epoch mean loss (more stable than last batch)
            if epoch_loss < best_loss - 1e-6:
                best_loss = epoch_loss
                best_state = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
                bad = 0
            else:
                bad += 1

            if self.verbose:
                print(f"[proxy] ep={ep:03d} loss={epoch_loss:.6f} best={best_loss:.6f} bad={bad} lam_orth={lam_orth:.4f}")

            if bad >= self.cfg.patience:
                break

        if best_state is not None:
            enc.load_state_dict(best_state)

        return enc

    # --------------------------------------------------------
    # Main fit (cross-fitting)
    # --------------------------------------------------------

    def fit(self, X, T, Y):
        X = np.asarray(X, np.float32)
        T = np.asarray(T, np.float32).reshape(-1)
        Y = np.asarray(Y, np.float32).reshape(-1)

        n = len(X)
        rng = np.random.RandomState(self.seed)
        idx = np.arange(n)
        rng.shuffle(idx)

        folds = np.array_split(idx, self.n_folds)

        t_hat = np.zeros(n, dtype=np.float32)
        y_hat = np.zeros(n, dtype=np.float32)

        for k in range(self.n_folds):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(self.n_folds) if j != k])

            # train encoder/proxy on training folds
            enc = self._train_encoder_proxy(
                X[tr_idx], T[tr_idx], Y[tr_idx],
                fold_seed=self.seed + 1000 + k
            )

            enc.eval()
            with torch.no_grad():
                zc_tr, zt_tr, zy_tr = enc(to_tensor(X[tr_idx], self.device))
                zc_va, zt_va, zy_va = enc(to_tensor(X[val_idx], self.device))

            # nuisance features
            Zt_tr = np.hstack([zc_tr.cpu().numpy(), zt_tr.cpu().numpy()]).astype(np.float32)
            Zy_tr = np.hstack([zc_tr.cpu().numpy(), zy_tr.cpu().numpy()]).astype(np.float32)
            Zt_va = np.hstack([zc_va.cpu().numpy(), zt_va.cpu().numpy()]).astype(np.float32)
            Zy_va = np.hstack([zc_va.cpu().numpy(), zy_va.cpu().numpy()]).astype(np.float32)

            # external nuisance learners
            m = self.build_m_learner()
            l = self.build_l_learner()

            m.fit(Zt_tr, T[tr_idx])
            l.fit(Zy_tr, Y[tr_idx])

            t_hat[val_idx] = np.asarray(m.predict(Zt_va), dtype=np.float32).reshape(-1)
            y_hat[val_idx] = np.asarray(l.predict(Zy_va), dtype=np.float32).reshape(-1)

        # DML residuals
        t_res = T - t_hat
        y_res = Y - y_hat

        # final PLR DML coefficient
        self.tau_ = float(
            np.dot(t_res, y_res) /
            (np.dot(t_res, t_res) + 1e-12)
        )

        return self
