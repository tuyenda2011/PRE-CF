"""Row-wise L2-ball projection in Adam's diagonal preconditioner metric."""
from __future__ import annotations

import math

import torch


def _row_radii(values: torch.Tensor, radius: float | torch.Tensor) -> torch.Tensor:
    radii = torch.as_tensor(radius, dtype=values.dtype, device=values.device)
    if values.ndim != 2 or radii.ndim > 1 or (radii.ndim == 1 and len(radii) != len(values)):
        raise ValueError("Radius must be a scalar or one value per row")
    if not bool(torch.isfinite(radii).all()) or bool((radii <= 0).any()):
        raise ValueError("Radii must be positive and finite")
    return radii.expand(len(values))[:, None]


@torch.no_grad()
def diagonal_ball_projection(
    values: torch.Tensor,
    metric: torch.Tensor,
    radius: float | torch.Tensor,
    iterations: int = 40,
) -> torch.Tensor:
    """Project rows onto an L2 ball of given radius under positive diagonal metric H.

    Solves min_{||x||_2 <= R} 0.5 (x - z)^T diag(h) (x - z) via KKT geometric bisection:
    x_k = h_k z_k / (h_k + mu), mu >= 0.
    """
    if values.ndim != 2 or metric.shape != values.shape:
        raise ValueError("Expected matching 2D matrices for values and metric")
    radii = _row_radii(values, radius)
    if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(metric).all()) or bool((metric <= 0).any()):
        raise ValueError("Projection inputs must be finite and metric strictly positive")

    outside = values.norm(dim=1) > radii[:, 0]
    result = values.clone()
    if not bool(outside.any()):
        return result

    selected, h = values[outside], metric[outside]
    selected_radii = radii[outside]
    h = h / h.max(dim=1, keepdim=True).values
    ratio = selected.norm(dim=1, keepdim=True) / selected_radii
    low = h.min(dim=1, keepdim=True).values * (ratio - 1.0).clamp_min(0.0)
    high = ratio
    for _ in range(iterations):
        mid = torch.where(low > 0, low.sqrt() * high.sqrt(), 0.5 * (low + high))
        candidate = selected * h / (h + mid)
        infeasible = candidate.norm(dim=1, keepdim=True) > selected_radii
        low = torch.where(infeasible, mid, low)
        high = torch.where(infeasible, high, mid)
    projected = selected * h / (h + high)
    projected *= (selected_radii / projected.norm(dim=1, keepdim=True).clamp_min(1e-30)).clamp_max(1.0)
    result[outside] = projected
    return result


@torch.no_grad()
def project_adam_parameter(
    parameter: torch.Tensor,
    radius: float,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Project rows of `parameter` exceeding `radius` using the preceding Adam step's diagonal metric."""
    group = next(g for g in optimizer.param_groups if any(p is parameter for p in g["params"]))
    state = optimizer.state[parameter]
    if "exp_avg_sq" not in state:
        lengths = parameter.norm(dim=1, keepdim=True)
        outside = lengths[:, 0] > radius
        frac = float(outside.float().mean())
        if frac > 0:
            parameter.mul_((radius / lengths.clamp_min(1e-12)).clamp_max(1.0))
        return frac

    variance = state["max_exp_avg_sq"] if group.get("amsgrad", False) else state["exp_avg_sq"]
    radii = _row_radii(parameter, radius)
    outside = parameter.norm(dim=1) > radii[:, 0]
    fraction = float(outside.float().mean())
    if fraction == 0.0:
        return 0.0

    step_val = state["step"]
    step = float(step_val.item() if isinstance(step_val, torch.Tensor) else step_val)
    metric = variance[outside].sqrt() / math.sqrt(1.0 - group["betas"][1] ** step) + group["eps"]
    parameter[outside] = diagonal_ball_projection(parameter[outside], metric, radii[outside, 0])
    return fraction
