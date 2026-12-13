"""Low-rank solve for repeated edits using fixed, symmetric Wikipedia moments."""
import torch

_factors = {}


def adjusted_keys(layer, covariance, scale, keys):
    """Return (scale * covariance + K K^T)^(-1) K via Woodbury.

    This cache is scoped to one process, one model and one immutable set of
    moments. CPU storage lets the 7B model and solver share a 48 GB GPU.
    """
    if layer not in _factors:
        assert torch.equal(covariance, covariance.T)
        base = covariance.double()
        base.mul_(scale)
        lu, pivots = torch.linalg.lu_factor(base)
        _factors[layer] = lu.cpu(), pivots.cpu()
        del base
    else:
        lu, pivots = (t.to(keys.device) for t in _factors[layer])
    x = torch.linalg.lu_solve(lu, pivots, keys)
    del lu, pivots
    small = torch.eye(keys.size(1), device=keys.device, dtype=keys.dtype) + keys.T @ x
    answer = torch.linalg.solve(small.T, x.T).T
    # Verify the original full system at every edit without forming a dense inverse.
    resid = scale * (covariance.double() @ answer) + keys @ (keys.T @ answer) - keys
    error = (resid.norm() / keys.norm().clamp_min(1e-16)).item()
    print("SOLVE", layer, error, flush=True)
    if not error < 1e-6:
        raise ArithmeticError(f"Large relative residual: {error}")
    return answer
