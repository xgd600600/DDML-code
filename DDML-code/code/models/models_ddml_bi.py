from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# Utils
# ============================================================

def corr_abs(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Absolute Pearson correlation.
    """
    x0 = x - x.mean()
    y0 = y - y.mean()
    num = (x0 * y0).mean()
    den = torch.sqrt((x0 * x0).mean() + eps) * torch.sqrt((y0 * y0).mean() + eps)
    return torch.abs(num / (den + eps))


# ============================================================
# HSIC utilities
# ============================================================

def _rbf_kernel(x: torch.Tensor, sigma: Optional[float] = None) -> torch.Tensor:
    """
    RBF kernel with median heuristic.
    """
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    dist = x_norm + x_norm.T - 2.0 * (x @ x.T)

    if sigma is None:
        # median heuristic
        pos = dist[dist > 0]
        if pos.numel() == 0:
            # all points identical in batch
            sigma = torch.tensor(1.0, device=x.device)
        else:
            sigma = torch.median(pos).detach()
            sigma = torch.sqrt(sigma + 1e-8)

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
# Proxy nuisance (for encoder training only)
# ============================================================

class ProxyNuisance(nn.Module):
    """
    Proxy nuisance:
      - For binary T: output logits (no sigmoid), trained with BCEWithLogitsLoss.
      - For continuous T: output raw value, trained with MSE.
    """
    def __init__(self, zc_dim: int, zt_dim: int, zy_dim: int, hidden: int):
        super().__init__()
        self.m_head = nn.Sequential(
            nn.Linear(zc_dim + zt_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),  # logits for binary; raw for continuous
        )
        self.l_head = nn.Sequential(
            nn.Linear(zc_dim + zy_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, zc, zt, zy):
        t_out = self.m_head(torch.cat([zc, zt], dim=1)).squeeze(1)  # logits / raw
        y_hat = self.l_head(torch.cat([zc, zy], dim=1)).squeeze(1)
        return t_out, y_hat


# ============================================================
# Config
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

    epochs: int = 100
    batch_size: int = 256
    patience: int = 8

    lambda_decorr: float = 1.0   # HSIC weight
    lambda_orth: float = 0.2     # score-orth weight (applied with warmup/ramp below)

    # --- NEW: stabilize orth regularization ---
    orth_warmup_epochs: int = 10     # first N epochs: do not apply orth loss
    orth_ramp_epochs: int = 10       # then linearly ramp to full lambda_orth
    orth_loss_type: str = "moment"   # "moment" (E[v*u]) or "corr" (Corr(v,u))

    # For binary propensity stability
    propensity_clip: float = 1e-4


# ============================================================
# Z-based Decoupled DML (learner-agnostic)
# ============================================================

class BasedDDML:
    """
    Z-based Decoupled Double Machine Learning (PLR).

    External nuisance learners:
      - build_m_learner(): (binary) classifier with predict_proba preferred
                          (continuous) regressor
      - build_l_learner(): regressor, Y ~ Zc + Zy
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
    # Helpers
    # --------------------------------------------------------

    def _is_binary_t(self, T: np.ndarray) -> bool:
        """
        Detect binary treatment: exactly {0,1}.
        """
        u = np.unique(T.astype(np.float32))
        if u.size != 2:
            return False
        return np.all(np.isin(u, [0.0, 1.0]))

    @staticmethod
    def _sigmoid_np(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-x))

    def _predict_propensity(self, m, X: np.ndarray) -> np.ndarray:
        """
        Prefer predict_proba; fallback to decision_function; then predict.
        Returns P(T=1|X).
        """
        if hasattr(m, "predict_proba"):
            proba = m.predict_proba(X)
            proba = np.asarray(proba)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return proba[:, 1].astype(np.float32)
            return proba.reshape(-1).astype(np.float32)

        if hasattr(m, "decision_function"):
            s = np.asarray(m.decision_function(X))
            return self._sigmoid_np(s).astype(np.float32).reshape(-1)

        # fallback, not ideal but interface-compatible
        return np.asarray(m.predict(X), dtype=np.float32).reshape(-1)

    def _orth_weight(self, epoch_idx: int) -> float:
        """
        Warmup + linear ramp for orth regularization.
        """
        w = float(self.cfg.lambda_orth)
        warm = int(getattr(self.cfg, "orth_warmup_epochs", 0))
        ramp = int(getattr(self.cfg, "orth_ramp_epochs", 0))

        if w <= 0:
            return 0.0
        if warm > 0 and epoch_idx < warm:
            return 0.0
        if ramp <= 0:
            return w
        # epoch_idx == warm -> start ramp at 1/ramp
        t = (epoch_idx - warm + 1) / float(ramp)
        t = max(0.0, min(1.0, t))
        return w * t

    def _score_orth_loss(self, v: torch.Tensor, e: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        DML-aligned score orthogonality:
          v = T - m_hat
          e = Y - g_hat
          theta_b = argmin E[(e - theta v)^2] on the batch (detached)
          u = e - theta_b v
        Penalize either |E[v u]| ("moment") or |Corr(v,u)| ("corr").
        """
        vv = (v * v).mean()
        if torch.isnan(vv) or vv < eps:
            return torch.tensor(0.0, device=v.device)

        theta_b = (v * e).mean() / vv.clamp_min(eps)
        theta_b = theta_b.detach()  # IMPORTANT: stabilize, avoid "gaming" theta
        u = e - theta_b * v

        mode = getattr(self.cfg, "orth_loss_type", "moment")
        if mode == "corr":
            return corr_abs(v, u, eps=eps)

        # default: moment (closer to E[v*u]=0)
        return torch.abs((v * u).mean())

    # --------------------------------------------------------
    # Train encoder + proxy nuisance on training folds only
    # --------------------------------------------------------

    def _train_encoder_proxy(self, X, T, Y, fold_seed: int, is_binary: bool) -> Encoder:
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

        opt = optim.Adam(
            list(enc.parameters()) + list(proxy.parameters()),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        mse = nn.MSELoss()
        bce = nn.BCEWithLogitsLoss()

        X = torch.tensor(X, dtype=torch.float32, device=self.device)
        T = torch.tensor(T, dtype=torch.float32, device=self.device)
        Y = torch.tensor(Y, dtype=torch.float32, device=self.device)

        n = X.shape[0]
        bs = min(self.cfg.batch_size, n)

        best_loss = float("inf")
        bad = 0
        best_state = None

        for ep in range(self.cfg.epochs):
            idx = torch.randperm(n, device=self.device)

            # apply warmup/ramp
            lam_orth = self._orth_weight(ep)

            for i in range(0, n, bs):
                xb = X[idx[i:i + bs]]
                tb = T[idx[i:i + bs]]
                yb = Y[idx[i:i + bs]]

                opt.zero_grad(set_to_none=True)

                zc, zt, zy = enc(xb)
                t_out, y_hat = proxy(zc, zt, zy)  # logits/raw, y_hat

                # proxy supervision
                if is_binary:
                    loss_t = bce(t_out, tb)
                    t_hat_for_orth = torch.sigmoid(t_out)  # propensity proxy
                else:
                    loss_t = mse(t_out, tb)
                    t_hat_for_orth = t_out

                loss_y = mse(y_hat, yb)

                # HSIC-based decoupling (representation disentanglement)
                loss_decorr = (
                    hsic_loss(zc, zt) +
                    hsic_loss(zc, zy) +
                    hsic_loss(zt, zy)
                )

                # -----------------------------
                # DML-aligned score orthogonality
                #   v = tb - m_hat
                #   e = yb - g_hat
                #   u = e - theta_b v
                #   penalize E[v u] (or Corr(v,u))
                # -----------------------------
                v = tb - t_hat_for_orth
                e = yb - y_hat
                loss_orth = self._score_orth_loss(v, e)

                loss = (
                    loss_t +
                    loss_y +
                    self.cfg.lambda_decorr * loss_decorr +
                    lam_orth * loss_orth
                )

                loss.backward()
                opt.step()

            # early stopping on last batch loss
            last_loss = float(loss.item())
            if last_loss < best_loss - 1e-6:
                best_loss = last_loss
                best_state = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
                bad = 0
            else:
                bad += 1

            if bad >= self.cfg.patience:
                break

        if best_state is not None:
            enc.load_state_dict(best_state)

        return enc

    # --------------------------------------------------------
    # Main fit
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

        # detect once globally
        is_binary = self._is_binary_t(T)

        t_hat = np.zeros(n, dtype=np.float32)
        y_hat = np.zeros(n, dtype=np.float32)

        for k in range(self.n_folds):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(self.n_folds) if j != k])

            enc = self._train_encoder_proxy(
                X[tr_idx], T[tr_idx], Y[tr_idx],
                fold_seed=self.seed + 1000 + k,
                is_binary=is_binary,
            )

            with torch.no_grad():
                zc_tr, zt_tr, zy_tr = enc(torch.tensor(X[tr_idx], dtype=torch.float32, device=self.device))
                zc_va, zt_va, zy_va = enc(torch.tensor(X[val_idx], dtype=torch.float32, device=self.device))

            # build nuisance features
            Zt_tr = np.hstack([zc_tr.cpu().numpy(), zt_tr.cpu().numpy()]).astype(np.float32)
            Zy_tr = np.hstack([zc_tr.cpu().numpy(), zy_tr.cpu().numpy()]).astype(np.float32)
            Zt_va = np.hstack([zc_va.cpu().numpy(), zt_va.cpu().numpy()]).astype(np.float32)
            Zy_va = np.hstack([zc_va.cpu().numpy(), zy_va.cpu().numpy()]).astype(np.float32)

            # external nuisance learners
            m = self.build_m_learner()
            l = self.build_l_learner()

            # fit nuisance
            m.fit(Zt_tr, T[tr_idx])
            l.fit(Zy_tr, Y[tr_idx])

            # predict nuisance
            if is_binary:
                t_pred = self._predict_propensity(m, Zt_va)
                clip = float(self.cfg.propensity_clip)
                t_pred = np.clip(t_pred, clip, 1.0 - clip)
                t_hat[val_idx] = t_pred
            else:
                t_hat[val_idx] = np.asarray(m.predict(Zt_va), dtype=np.float32).reshape(-1)

            y_hat[val_idx] = np.asarray(l.predict(Zy_va), dtype=np.float32).reshape(-1)

        # DML residuals
        t_res = T - t_hat
        y_res = Y - y_hat

        self.tau_ = float(
            np.dot(t_res, y_res) /
            (np.dot(t_res, t_res) + 1e-12)
        )

        return self
