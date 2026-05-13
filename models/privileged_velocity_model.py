"""Privileged-skip velocity model for DDD environment descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import re

import numpy as np
import torch
import torch.nn as nn


def _make_detector_mlp(
    in_dim: int,
    hidden_dim: int,
    depth: int,
    dropout: float,
    activation: str,
) -> nn.Sequential:
    if in_dim <= 0:
        raise ValueError("in_dim must be positive.")
    depth = max(1, int(depth))
    hidden_dim = max(1, int(hidden_dim))
    layers: List[nn.Module] = []
    d = int(in_dim)

    if activation.lower() == "gelu":
        act_factory = nn.GELU
    elif activation.lower() == "relu":
        act_factory = nn.ReLU
    elif activation.lower() == "silu":
        act_factory = nn.SiLU
    else:
        raise ValueError("activation must be one of silu|gelu|relu.")

    for _ in range(depth):
        layers.append(nn.Linear(d, hidden_dim))
        layers.append(act_factory())
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        d = hidden_dim
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def _activation(name: str) -> type[nn.Module]:
    lname = name.lower()
    if lname == "gelu":
        return nn.GELU
    if lname == "relu":
        return nn.ReLU
    if lname == "silu":
        return nn.SiLU
    raise ValueError("activation must be one of silu|gelu|relu.")


def _make_mlp(
    in_dim: int,
    hidden_dim: int,
    depth: int,
    dropout: float,
    activation: str,
    out_dim: int,
) -> nn.Sequential:
    if depth < 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim))
    layers: List[nn.Module] = []
    d = int(in_dim)
    act_factory = _activation(activation)
    for _ in range(int(depth)):
        layers.append(nn.Linear(d, int(hidden_dim)))
        layers.append(act_factory())
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        d = int(hidden_dim)
    layers.append(nn.Linear(d, int(out_dim)))
    return nn.Sequential(*layers)


def _parse_primitive_neighbor_layout(feature_names: Sequence[str]) -> Tuple[List[int], List[int], List[int]]:
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    ranks: List[int] = []
    pattern = re.compile(r"nn(\d+)_(s|dx|dy|r2)$")
    for name in feature_names:
        match = pattern.fullmatch(name)
        if match is not None:
            rank = int(match.group(1))
            if rank not in ranks:
                ranks.append(rank)
    ranks = sorted(ranks)
    neighbor_idx: List[int] = []
    for rank in ranks:
        keys = [f"nn{rank}_s", f"nn{rank}_dx", f"nn{rank}_dy", f"nn{rank}_r2"]
        if all(key in name_to_idx for key in keys):
            neighbor_idx.extend(name_to_idx[key] for key in keys)
    neighbor_set = set(neighbor_idx)
    global_idx = [i for i in range(len(feature_names)) if i not in neighbor_set]
    return ranks, global_idx, neighbor_idx


class NeighborDeepSetDetector(nn.Module):
    """Internal-stress detector for primitive neighbor tokens.

    It consumes global multipole descriptors plus per-neighbor primitive tokens
    (s, dx, dy, r2).  A shared pair network learns the nonlinear short-range law,
    and a sum pooling enforces the additive structure of pair interactions.
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        hidden_dim: int,
        depth: int,
        dropout: float,
        activation: str,
        token_hidden_dim: int,
        token_depth: int,
        token_out_dim: int,
        use_log_r2: bool,
        use_geometric_token_features: bool,
        angular_order: int,
        radial_rbf_dim: int,
        radial_log_min: float,
        radial_log_max: float,
        token_eps: float,
    ) -> None:
        super().__init__()
        self.feature_names = list(feature_names)
        self.ranks, self.global_idx, self.neighbor_idx = _parse_primitive_neighbor_layout(feature_names)
        if len(self.ranks) == 0:
            raise ValueError("neighbor_deepset requires primitive features nn{k}_s/dx/dy/r2.")
        self.n_neighbors = len(self.ranks)
        self.use_log_r2 = bool(use_log_r2)
        self.use_geometric_token_features = bool(use_geometric_token_features)
        self.angular_order = int(max(0, angular_order))
        self.radial_rbf_dim = int(max(0, radial_rbf_dim))
        self.token_eps = float(max(token_eps, 1.0e-16))
        if self.radial_rbf_dim > 0:
            centers = torch.linspace(float(radial_log_min), float(radial_log_max), self.radial_rbf_dim)
            if self.radial_rbf_dim > 1:
                width = float((float(radial_log_max) - float(radial_log_min)) / float(self.radial_rbf_dim - 1))
            else:
                width = 1.0
            self.register_buffer("radial_centers", centers, persistent=False)
            self.radial_width = max(abs(width), 1.0e-6)
        else:
            self.register_buffer("radial_centers", torch.empty(0), persistent=False)
            self.radial_width = 1.0
        token_in_dim = self._expanded_token_dim()
        token_out_dim = int(max(1, token_out_dim))
        self.register_buffer("global_indices", torch.as_tensor(self.global_idx, dtype=torch.long), persistent=False)
        self.register_buffer("neighbor_indices", torch.as_tensor(self.neighbor_idx, dtype=torch.long), persistent=False)
        self.pair_net = _make_mlp(
            in_dim=token_in_dim,
            hidden_dim=int(token_hidden_dim),
            depth=int(token_depth),
            dropout=float(dropout),
            activation=activation,
            out_dim=token_out_dim,
        )
        aggregator_in_dim = len(self.global_idx) + token_out_dim
        self.aggregator = _make_mlp(
            in_dim=aggregator_in_dim,
            hidden_dim=int(hidden_dim),
            depth=int(depth),
            dropout=float(dropout),
            activation=activation,
            out_dim=1,
        )

    def _expanded_token_dim(self) -> int:
        if not self.use_geometric_token_features:
            return 5 if self.use_log_r2 else 4
        # base: s, dx, dy, r, log_r, stored r2/log-r2 feature
        dim = 6
        # angular harmonics: cos(m theta), sin(m theta), signed versions
        dim += 4 * self.angular_order
        # radial basis and signed radial basis
        dim += 2 * self.radial_rbf_dim
        # separable radial-angular products, signed and unsigned
        dim += 4 * self.radial_rbf_dim * self.angular_order
        return dim

    def _expand_token(self, token: torch.Tensor) -> torch.Tensor:
        if not self.use_geometric_token_features:
            if self.use_log_r2:
                log_r2 = torch.log1p(torch.clamp(token[:, :, 3:4], min=0.0))
                return torch.cat([token, log_r2], dim=2)
            return token

        s = token[:, :, 0:1]
        dx = token[:, :, 1:2]
        dy = token[:, :, 2:3]
        r2_stored = token[:, :, 3:4]
        r2_geom = dx * dx + dy * dy + self.token_eps
        r = torch.sqrt(r2_geom)
        log_r = torch.log(r)
        cos_theta = dx / r
        sin_theta = dy / r

        pieces = [s, dx, dy, r, log_r, r2_stored]
        angular: List[torch.Tensor] = []
        cos_m = cos_theta
        sin_m = sin_theta
        for order in range(1, self.angular_order + 1):
            if order == 1:
                cos_m = cos_theta
                sin_m = sin_theta
            else:
                prev_cos = cos_m
                prev_sin = sin_m
                cos_m = prev_cos * cos_theta - prev_sin * sin_theta
                sin_m = prev_sin * cos_theta + prev_cos * sin_theta
            angular.extend([cos_m, sin_m, s * cos_m, s * sin_m])
        pieces.extend(angular)

        if self.radial_rbf_dim > 0:
            radial = torch.exp(
                -0.5
                * ((log_r - self.radial_centers.reshape(1, 1, -1)) / self.radial_width) ** 2
            )
            pieces.extend([radial, s * radial])
            for order_idx in range(0, len(angular), 4):
                cos_u = angular[order_idx]
                sin_u = angular[order_idx + 1]
                cos_s = angular[order_idx + 2]
                sin_s = angular[order_idx + 3]
                pieces.extend(
                    [
                        radial * cos_u,
                        radial * sin_u,
                        radial * cos_s,
                        radial * sin_s,
                    ]
                )
        return torch.cat(pieces, dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global_features = x.index_select(dim=1, index=self.global_indices)
        token = x.index_select(dim=1, index=self.neighbor_indices).reshape(x.shape[0], self.n_neighbors, 4)
        valid_mask = (torch.abs(token[:, :, 0:1]) > 0.5).to(dtype=x.dtype)
        token = self._expand_token(token)
        pair_latent = self.pair_net(token.reshape(-1, token.shape[-1])).reshape(x.shape[0], self.n_neighbors, -1)
        pair_latent = pair_latent * valid_mask
        pooled_pair = torch.sum(pair_latent, dim=1)
        return self.aggregator(torch.cat([global_features, pooled_pair], dim=1))


@dataclass
class FeatureImportance:
    names: List[str]
    scores: np.ndarray

    def topk(self, k: int) -> "FeatureImportance":
        k = min(max(1, int(k)), len(self.names))
        order = np.argsort(self.scores)[::-1][:k]
        return FeatureImportance(
            names=[self.names[int(i)] for i in order],
            scores=self.scores[order],
        )


class PrivilegedDislocationVelocityModel(nn.Module):
    r"""Network with a hard external-stress skip connection.

    The internal environment descriptors are sent through a sparse bottleneck
    detector:

    ``tau_inner_tilde = detector(inner_features)``

    The known boundary condition bypasses the detector and enters only through
    the final physical aggregation layer:

    ``v = W_ext * (s_target * tau_ext) + W_inner * tau_inner_tilde``.
    """

    def __init__(
        self,
        inner_dim: int,
        hidden_dim: int = 256,
        depth: int = 3,
        dropout: float = 0.05,
        activation: str = "silu",
        init_w_ext: float = 1.0,
        init_w_inner: float = 1.0,
        use_feature_gates: bool = True,
        gate_init: float = 0.95,
        feature_names: Sequence[str] | None = None,
        detector_type: str = "mlp",
        token_hidden_dim: int = 128,
        token_depth: int = 3,
        token_out_dim: int = 32,
        use_log_r2: bool = True,
        use_geometric_token_features: bool = True,
        angular_order: int = 4,
        radial_rbf_dim: int = 12,
        radial_log_min: float = -12.5,
        radial_log_max: float = -0.7,
        token_eps: float = 1.0e-12,
    ) -> None:
        super().__init__()
        self.inner_dim = int(inner_dim)
        self.use_feature_gates = bool(use_feature_gates)
        self.detector_type = str(detector_type).lower()
        self.feature_names = list(feature_names) if feature_names is not None else [f"inner_feature_{i}" for i in range(self.inner_dim)]
        if self.detector_type in {"mlp", "flat_mlp"}:
            self.inner_detector = _make_detector_mlp(
                in_dim=self.inner_dim,
                hidden_dim=int(hidden_dim),
                depth=int(depth),
                dropout=float(dropout),
                activation=str(activation),
            )
        elif self.detector_type in {"neighbor_deepset", "deepset"}:
            self.inner_detector = NeighborDeepSetDetector(
                feature_names=self.feature_names,
                hidden_dim=int(hidden_dim),
                depth=int(depth),
                dropout=float(dropout),
                activation=str(activation),
                token_hidden_dim=int(token_hidden_dim),
                token_depth=int(token_depth),
                token_out_dim=int(token_out_dim),
                use_log_r2=bool(use_log_r2),
                use_geometric_token_features=bool(use_geometric_token_features),
                angular_order=int(angular_order),
                radial_rbf_dim=int(radial_rbf_dim),
                radial_log_min=float(radial_log_min),
                radial_log_max=float(radial_log_max),
                token_eps=float(token_eps),
            )
        else:
            raise ValueError("detector_type must be mlp|neighbor_deepset.")
        self.W_ext = nn.Parameter(torch.tensor(float(init_w_ext), dtype=torch.float32))
        self.W_inner = nn.Parameter(torch.tensor(float(init_w_inner), dtype=torch.float32))
        gate_init = min(max(float(gate_init), 1.0e-4), 1.0 - 1.0e-4)
        gate_logit = np.log(gate_init / (1.0 - gate_init))
        if self.use_feature_gates:
            self.feature_gate_logits = nn.Parameter(
                torch.full((self.inner_dim,), float(gate_logit), dtype=torch.float32)
            )
        else:
            self.register_buffer("feature_gate_logits", torch.full((self.inner_dim,), float(gate_logit)))

    def feature_gates(self) -> torch.Tensor:
        """Nonnegative bounded feature selectors used before the detector."""

        return torch.sigmoid(self.feature_gate_logits)

    def forward_with_latents(
        self,
        inner_features: torch.Tensor,
        s_target: torch.Tensor,
        tau_ext: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        gated_inner = inner_features * self.feature_gates().reshape(1, -1)
        tau_inner_tilde = self.inner_detector(gated_inner)
        signed_tau_ext = s_target * tau_ext
        v = self.W_ext * signed_tau_ext + self.W_inner * tau_inner_tilde
        return {
            "v": v,
            "tau_inner_tilde": tau_inner_tilde,
            "signed_tau_ext": signed_tau_ext,
            "feature_gates": self.feature_gates(),
            "W_ext": self.W_ext.reshape(1),
            "W_inner": self.W_inner.reshape(1),
        }

    def forward(
        self,
        inner_features: torch.Tensor,
        s_target: torch.Tensor,
        tau_ext: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_latents(
            inner_features=inner_features,
            s_target=s_target,
            tau_ext=tau_ext,
        )["v"]

    def l1_detector_penalty(self) -> torch.Tensor:
        """Mean L1 penalty over the nonlinear internal-stress detector."""

        device = next(self.parameters()).device
        pen = torch.zeros((), device=device)
        n_elem = 0
        for p in self.inner_detector.parameters():
            pen = pen + torch.sum(torch.abs(p))
            n_elem += p.numel()
        if n_elem == 0:
            return pen
        return pen / float(n_elem)

    def l1_gate_penalty(self) -> torch.Tensor:
        """Mean L1 penalty on bounded feature gates."""

        return torch.mean(torch.abs(self.feature_gates()))

    def input_weight_importance(self, feature_names: Sequence[str]) -> FeatureImportance:
        """Estimate feature importance from first-layer absolute weights.

        For a dense MLP detector, the first linear layer is the cleanest direct
        weight view of which engineered descriptors the detector initially uses.
        This complements perturbation/gradient methods without needing data.
        """

        if self.detector_type not in {"mlp", "flat_mlp"}:
            return self.gate_importance(feature_names)

        first_linear = None
        for module in self.inner_detector:
            if isinstance(module, nn.Linear):
                first_linear = module
                break
        if first_linear is None:
            raise RuntimeError("inner_detector has no Linear layer.")

        weights = first_linear.weight.detach().abs().mean(dim=0)
        scores = (weights * self.feature_gates().detach()).cpu().numpy()
        names = list(feature_names)
        if len(names) != scores.shape[0]:
            raise ValueError(f"Expected {scores.shape[0]} feature names, got {len(names)}.")
        return FeatureImportance(names=names, scores=scores.astype(np.float64))

    def gate_importance(self, feature_names: Sequence[str]) -> FeatureImportance:
        gates = self.feature_gates().detach().cpu().numpy()
        names = list(feature_names)
        if len(names) != gates.shape[0]:
            raise ValueError(f"Expected {gates.shape[0]} feature names, got {len(names)}.")
        return FeatureImportance(names=names, scores=gates.astype(np.float64))

    def gradient_importance(
        self,
        batches: Iterable[Tuple[Dict[str, torch.Tensor], torch.Tensor]],
        feature_names: Sequence[str],
        device: torch.device,
        max_batches: int = 16,
    ) -> FeatureImportance:
        """Mean absolute input-gradient importance for the internal detector."""

        self.eval()
        accum = None
        count = 0

        for batch_idx, (xb, _) in enumerate(batches):
            if batch_idx >= max_batches:
                break
            inner = xb["inner_features"].to(device, non_blocking=True).detach().requires_grad_(True)
            s_target = xb["s_target"].to(device, non_blocking=True)
            tau_ext = xb["tau_ext"].to(device, non_blocking=True)

            out = self.forward_with_latents(inner, s_target=s_target, tau_ext=tau_ext)
            score = out["tau_inner_tilde"].sum()
            grad = torch.autograd.grad(score, inner, retain_graph=False, create_graph=False)[0]
            batch_score = grad.detach().abs().mean(dim=0).cpu().numpy()
            if accum is None:
                accum = batch_score.astype(np.float64)
            else:
                accum += batch_score.astype(np.float64)
            count += 1

        if accum is None or count == 0:
            raise ValueError("No batches were available for gradient importance.")
        names = list(feature_names)
        if len(names) != accum.shape[0]:
            raise ValueError(f"Expected {accum.shape[0]} feature names, got {len(names)}.")
        return FeatureImportance(names=names, scores=accum / float(count))

    def load_state_dict(self, state_dict, strict: bool = True):
        """Load old checkpoints by initializing missing feature gates as active."""

        patched = dict(state_dict)
        if "feature_gate_logits" not in patched and "feature_gate_logits" in self.state_dict():
            patched["feature_gate_logits"] = self.state_dict()["feature_gate_logits"].detach().clone()
        return super().load_state_dict(patched, strict=strict)
