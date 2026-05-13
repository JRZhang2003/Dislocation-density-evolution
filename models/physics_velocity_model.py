"""Physics-discovery model: basis expansion + interpretable decoupled branches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def _make_mlp(in_dim: int, hidden_dim: int, depth: int, dropout: float, out_dim: int = 1) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden_dim))
        layers.append(nn.SiLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


@dataclass
class BasisFeatures:
    local: torch.Tensor
    periodic: torch.Tensor
    sign: torch.Tensor
    r2: torch.Tensor


class PhysicsGuidedFeatureExpansion(nn.Module):
    """
    Expand primitive states (x, y, s1, s2, tau_ext) into physically meaningful bases:
    - local singular basis
    - periodic/Fourier basis
    - sign basis
    """

    IDX_X = 0
    IDX_Y = 1
    IDX_S1 = 2
    IDX_S2 = 3
    IDX_TAU_EXT = 4

    def __init__(
        self,
        box_lx: float = 256.0,
        box_ly: float = 256.0,
        core_eps: float = 1e-3,
        fourier_order: int = 3,
    ) -> None:
        super().__init__()
        self.box_lx = float(box_lx)
        self.box_ly = float(box_ly)
        self.core_eps = float(core_eps)
        self.fourier_order = int(max(1, fourier_order))

    def forward(self, x: torch.Tensor) -> BasisFeatures:
        xg = x[:, self.IDX_X : self.IDX_X + 1]
        yg = x[:, self.IDX_Y : self.IDX_Y + 1]
        s1 = x[:, self.IDX_S1 : self.IDX_S1 + 1]
        s2 = x[:, self.IDX_S2 : self.IDX_S2 + 1]
        s1s2 = s1 * s2
        tau_ext = x[:, self.IDX_TAU_EXT : self.IDX_TAU_EXT + 1]

        # Local basis for singular near-field behavior.
        r2 = xg * xg + yg * yg + self.core_eps * self.core_eps
        inv_r2 = 1.0 / r2
        local = torch.cat(
            [
                r2,
                inv_r2,
                xg * inv_r2,
                yg * inv_r2,
            ],
            dim=1,
        )

        # Periodic/Fourier basis for image/long-range periodic effects.
        two_pi = 2.0 * torch.pi
        periodic_terms = []
        for k in range(1, self.fourier_order + 1):
            kf = float(k)
            periodic_terms.extend(
                [
                    torch.sin(two_pi * kf * xg / self.box_lx),
                    torch.cos(two_pi * kf * xg / self.box_lx),
                    torch.sin(two_pi * kf * yg / self.box_ly),
                    torch.cos(two_pi * kf * yg / self.box_ly),
                ]
            )
        periodic = torch.cat(periodic_terms, dim=1)
        sign = torch.cat([s1, s2, s1s2, tau_ext], dim=1)
        return BasisFeatures(local=local, periodic=periodic, sign=sign, r2=r2)


class PhysicsDiscoveryModel(nn.Module):
    r"""
    Input: (x_geom, y_geom, s1, s2, tau_ext).

    Three bottleneck branches discover latent stresses:
        tau_int_tilde   = SubNet_A(local_basis + sign)
        tau_image_tilde = SubNet_B(periodic_basis + sign)
        tau_ext_tilde   = SubNet_C(global/external branch)

    Final velocity:
        v = W1 * tau_int_tilde + W2 * tau_image_tilde + W3 * tau_ext_tilde
    """

    def __init__(
        self,
        box_lx: float = 256.0,
        box_ly: float = 256.0,
        core_eps: float = 1e-3,
        fourier_order: int = 3,
        hidden_dim: int = 128,
        depth: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.feature_layer = PhysicsGuidedFeatureExpansion(
            box_lx=box_lx,
            box_ly=box_ly,
            core_eps=core_eps,
            fourier_order=fourier_order,
        )

        local_dim = 4 + 4  # local + sign + tau_ext
        periodic_dim = 4 * fourier_order + 4  # periodic + sign + tau_ext
        global_dim = 4  # sign + tau_ext (global/external branch)

        # Interpretable bottlenecks (single scalar output each).
        self.subnet_local = _make_mlp(local_dim, hidden_dim, depth, dropout, out_dim=1)
        self.subnet_image = _make_mlp(periodic_dim, hidden_dim, depth, dropout, out_dim=1)
        self.subnet_global = _make_mlp(global_dim, max(8, hidden_dim // 4), 1, dropout, out_dim=1)

        # Aggregation weights (mobility-like coefficients).
        self.W1 = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.W2 = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.W3 = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        # Backward-compatible names used by older logging.
        self.alpha = self.W1
        self.beta = self.W2
        self.gamma = self.W3
        self.a = self.W1
        self.b = self.W2
        self.eta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=False)
        self.delta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=False)

    def forward_with_latents(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.feature_layer(x)
        in_local = torch.cat([feat.local, feat.sign], dim=1)
        in_periodic = torch.cat([feat.periodic, feat.sign], dim=1)
        in_global = feat.sign

        tau_int_tilde = self.subnet_local(in_local)
        tau_image_tilde = self.subnet_image(in_periodic)
        tau_ext_tilde = self.subnet_global(in_global)

        v = self.W1 * tau_int_tilde + self.W2 * tau_image_tilde + self.W3 * tau_ext_tilde
        return {
            "v": v,
            "tau_int_tilde": tau_int_tilde,
            "tau_image_tilde": tau_image_tilde,
            "tau_ext_tilde": tau_ext_tilde,
            "r2": feat.r2,
        }

    def load_state_dict(self, state_dict, strict: bool = True):
        """Allow loading legacy checkpoints (4-feature input without tau_ext)."""
        patched = dict(state_dict)
        compat_pairs = [
            ("subnet_local.0.weight", 1),
            ("subnet_image.0.weight", 1),
            ("subnet_global.0.weight", 1),
        ]
        for key, n_extra in compat_pairs:
            if key not in patched:
                continue
            w_old = patched[key]
            w_cur = self.state_dict().get(key)
            if w_cur is None or w_old.ndim != 2 or w_cur.ndim != 2:
                continue
            if w_old.shape[1] == w_cur.shape[1]:
                continue
            if w_old.shape[1] + n_extra == w_cur.shape[1]:
                extra = torch.zeros(
                    (w_old.shape[0], n_extra),
                    dtype=w_old.dtype,
                    device=w_old.device,
                )
                patched[key] = torch.cat([w_old, extra], dim=1)
        return super().load_state_dict(patched, strict=strict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_latents(x)["v"]

    def l1_branch_penalty(self) -> torch.Tensor:
        pen = torch.zeros((), device=next(self.parameters()).device)
        n_elem = 0
        for p in self.subnet_local.parameters():
            pen = pen + torch.sum(torch.abs(p))
            n_elem += p.numel()
        for p in self.subnet_image.parameters():
            pen = pen + torch.sum(torch.abs(p))
            n_elem += p.numel()
        if n_elem == 0:
            return pen
        return pen / float(n_elem)
