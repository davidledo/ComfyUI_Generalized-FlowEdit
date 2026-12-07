"""Regression and sanity checks for the DiT-FlowEdit samplers."""

import os
import sys
from unittest.mock import MagicMock

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

_comfy_samplers = MagicMock()
_comfy_samplers.KSAMPLER = lambda fn: fn
sys.modules.setdefault("comfy", MagicMock())
sys.modules["comfy.samplers"] = _comfy_samplers

from nodes.flowedit_nodes import get_flowedit_sample
from nodes.flowedit_advanced import FLOWEDIT_METHODS, RK_TABLEAUS, adams_bashforth_weights, get_flowedit_sample_advanced

call_count = {"n": 0}


def mock_model(x, sigma, **kwargs):
    call_count["n"] += 1
    lt = kwargs.get("model_options", {}).get("transformer_options", {}).get("latent_type", "target")
    scale = 1.1 if lt == "target" else 0.9
    s = sigma.reshape(-1, *([1] * (x.ndim - 1)))
    return x * scale + 0.01 * s


def run_sampler(sample_fn, x_init, sigmas):
    call_count["n"] = 0
    out = sample_fn(
        mock_model,
        x_init,
        sigmas,
        extra_args={"model_options": {"transformer_options": {}}},
        disable=True,
    )
    return out, call_count["n"]


def check_adams_bashforth_weights():
    # Order-n weights integrate polynomials of degree < n exactly, on uneven nodes.
    taus = [0.0, 0.07, 0.19]
    h = -0.11
    for order in (1, 2, 3):
        w = adams_bashforth_weights(taus[:order], h)
        for degree in range(order):
            approx = sum(wj * tau ** degree for wj, tau in zip(w, taus))
            exact = h ** (degree + 1) / (degree + 1)
            assert abs(approx - exact) < 1e-12, f"AB{order} degree {degree}: {approx} vs {exact}"
    print("adams-bashforth weights: ok")


def check_rk_tableaus():
    # Order conditions: sum(b) = 1, sum(b*c) = 1/2, and for 3+ stages sum(b*c^2) = 1/3.
    for name, t in RK_TABLEAUS.items():
        b, c = t["b"], t["c"]
        assert abs(sum(b) - 1.0) < 1e-12, name
        if len(b) > 1:
            assert abs(sum(bi * ci for bi, ci in zip(b, c)) - 0.5) < 1e-12, name
        if len(b) > 2:
            assert abs(sum(bi * ci * ci for bi, ci in zip(b, c)) - 1.0 / 3.0) < 1e-12, name
        for i, row in enumerate(t["a"]):
            assert abs(sum(row) - c[i]) < 1e-12, f"{name}: row {i} does not sum to c"
    print("rk tableaus: ok")


def main():
    check_adams_bashforth_weights()
    check_rk_tableaus()

    sigmas = torch.linspace(1.0, 0.0, 17) ** 1.5
    skip, refine, seed = 4, 8, 42

    x4 = torch.randn(1, 4, 8, 8)
    base_fn = get_flowedit_sample(skip, refine, seed)
    adv_fn = get_flowedit_sample_advanced("euler", 0.0, skip, refine, seed)
    out_base, n_base = run_sampler(base_fn, x4.clone(), sigmas.clone())
    out_adv, n_adv = run_sampler(adv_fn, x4.clone(), sigmas.clone())
    diff4 = (out_base - out_adv).abs().max().item()
    print(f"euler eta=0 4D max_diff={diff4:.2e} evals base={n_base} adv={n_adv}")
    assert diff4 < 1e-5, f"euler regression failed: max_diff={diff4}"
    assert n_base == n_adv

    x5 = torch.randn(1, 16, 1, 8, 8)
    out_base5, _ = run_sampler(base_fn, x5.clone(), sigmas.clone())
    out_adv5, _ = run_sampler(adv_fn, x5.clone(), sigmas.clone())
    diff5 = (out_base5 - out_adv5).abs().max().item()
    print(f"euler eta=0 5D max_diff={diff5:.2e}")
    assert diff5 < 1e-5, f"5D euler regression failed: max_diff={diff5}"

    stages = {"euler": 1, "ab2": 1, "ab3": 1, "midpoint_2s": 2, "heun_2s": 2, "kutta3_3s": 3, "ssprk3_3s": 3, "rk4_4s": 4}
    for method in FLOWEDIT_METHODS:
        fn = get_flowedit_sample_advanced(method, 0.0, skip, refine, seed)
        out, n_eval = run_sampler(fn, x4.clone(), sigmas.clone())
        print(f"{method}: shape={tuple(out.shape)} evals={n_eval}")
        assert out.shape == x4.shape
        assert torch.isfinite(out).all()
        assert n_eval == n_base * stages[method], f"{method}: expected {n_base * stages[method]} evals, got {n_eval}"

    fn_eta = get_flowedit_sample_advanced("euler", 0.3, skip, refine, seed)
    out_eta, _ = run_sampler(fn_eta, x4.clone(), sigmas.clone())
    print(f"eta=0.3: ok shape={tuple(out_eta.shape)}")
    assert out_eta.shape == x4.shape

    print("all checks passed")


if __name__ == "__main__":
    main()
