"""FlowEdit sampler with selectable integrators and eta SDE churn."""

import torch
from tqdm import trange

from comfy.samplers import KSAMPLER

# Variable-step Adams-Bashforth on the FlowEdit delta field: method -> order.
MULTISTEP_METHODS = {
    "ab2": 2,
    "ab3": 3,
}

# Explicit Butcher tableaus: each stage i evaluates at sigma + c[i] * h.
RK_TABLEAUS = {
    "euler": {
        "c": [0.0],
        "a": [[]],
        "b": [1.0],
    },
    "midpoint_2s": {
        "c": [0.0, 0.5],
        "a": [[], [0.5]],
        "b": [0.0, 1.0],
    },
    "heun_2s": {
        "c": [0.0, 1.0],
        "a": [[], [1.0]],
        "b": [0.5, 0.5],
    },
    "kutta3_3s": {
        "c": [0.0, 0.5, 1.0],
        "a": [[], [0.5], [-1.0, 2.0]],
        "b": [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0],
    },
    "ssprk3_3s": {
        "c": [0.0, 1.0, 0.5],
        "a": [[], [1.0], [0.25, 0.25]],
        "b": [1.0 / 6.0, 1.0 / 6.0, 4.0 / 6.0],
    },
    "rk4_4s": {
        "c": [0.0, 0.5, 0.5, 1.0],
        "a": [[], [0.5], [0.0, 0.5], [0.0, 0.0, 1.0]],
        "b": [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
    },
}

FLOWEDIT_METHODS = ("euler", "ab2", "ab3", "midpoint_2s", "heun_2s", "kutta3_3s", "ssprk3_3s", "rk4_4s")


def flowedit_sde_target(sigma_next, eta):
    """Rectified-flow VP step target: integrate to ``sigma_down``, then churn to ``sigma_next``."""
    if eta <= 0.0:
        return sigma_next, torch.ones_like(sigma_next), torch.zeros_like(sigma_next)

    sigma_up = eta * sigma_next
    if sigma_up >= sigma_next:
        sigma_up = sigma_next * 0.9999

    sigma_signal = 1.0 - sigma_next
    sigma_residual = (sigma_next ** 2 - sigma_up ** 2).clamp(min=0.0) ** 0.5
    alpha_ratio = sigma_signal + sigma_residual
    sigma_down = sigma_residual / alpha_ratio.clamp(min=1e-10)
    return sigma_down, alpha_ratio, sigma_up


def adams_bashforth_weights(taus, h):
    """Integrals over ``[0, h]`` of the Lagrange basis through ``taus`` (sigmas relative to the current one)."""
    weights = []
    for j, tau_j in enumerate(taus):
        poly = [1.0]
        for k, tau_k in enumerate(taus):
            if k == j:
                continue
            denom = tau_j - tau_k
            nxt = [0.0] * (len(poly) + 1)
            for d, c in enumerate(poly):
                nxt[d] -= c * tau_k / denom
                nxt[d + 1] += c / denom
            poly = nxt
        weights.append(sum(c * h ** (d + 1) / (d + 1) for d, c in enumerate(poly)))
    return weights


def flowedit_delta(
    model,
    x_tgt,
    sigma,
    x_init,
    noise,
    refine,
    extra_args,
    source_extra_args,
    transformer_options,
    s_in,
):
    """Evaluate the FlowEdit delta field at ``(x_tgt, sigma)`` with fixed per-step noise."""
    zt_src = (1.0 - sigma) * x_init + sigma * noise

    if refine:
        zt_tgt = x_tgt
        vt_src = 0
    else:
        zt_tgt = x_tgt + zt_src - x_init
        source_extra_args["model_options"]["transformer_options"]["latent_type"] = "source"
        vt_src = model(zt_src, sigma * s_in, **source_extra_args)

    transformer_options["latent_type"] = "target"
    vt_tgt = model(zt_tgt, sigma * s_in, **extra_args)
    return vt_tgt - vt_src


def rk_integrate_step(
    method,
    model,
    x_tgt,
    sigma,
    sigma_down,
    x_init,
    noise,
    refine,
    extra_args,
    source_extra_args,
    transformer_options,
    s_in,
    noise_mask,
):
    """Single explicit RK step of the FlowEdit field from ``sigma`` to ``sigma_down``."""
    h = sigma_down - sigma
    tableau = RK_TABLEAUS[method]
    stages = len(tableau["c"])
    k = []

    for stage in range(stages):
        x_stage = x_tgt
        for j in range(stage):
            coeff = tableau["a"][stage][j]
            if coeff != 0.0:
                x_stage = x_stage + h * coeff * k[j]

        sigma_stage = sigma + tableau["c"][stage] * h
        k.append(
            flowedit_delta(
                model,
                x_stage,
                sigma_stage,
                x_init,
                noise,
                refine,
                extra_args,
                source_extra_args,
                transformer_options,
                s_in,
            )
        )

    update = torch.zeros_like(x_tgt)
    for stage in range(stages):
        update = update + tableau["b"][stage] * k[stage]
    return x_tgt + h * update * noise_mask


def multistep_integrate_step(
    order,
    model,
    x_tgt,
    sigma,
    sigma_down,
    x_init,
    noise,
    refine,
    extra_args,
    source_extra_args,
    transformer_options,
    s_in,
    noise_mask,
    history,
):
    """Variable-step Adams-Bashforth step on the FlowEdit delta field.

    ``history`` holds ``(sigma, delta)`` pairs from previous steps, newest first.
    """
    v_delta = flowedit_delta(
        model,
        x_tgt,
        sigma,
        x_init,
        noise,
        refine,
        extra_args,
        source_extra_args,
        transformer_options,
        s_in,
    )
    sigma_f = float(sigma)
    history = [(sigma_f, v_delta)] + history[: order - 1]
    weights = adams_bashforth_weights([s - sigma_f for s, _ in history], float(sigma_down) - sigma_f)

    update = torch.zeros_like(x_tgt)
    for w, (_, delta) in zip(weights, history):
        update = update + w * delta
    return x_tgt + update * noise_mask, history


def get_flowedit_sample_advanced(method, eta, skip_steps, refine_steps, seed):
    """Build an advanced FlowEdit sampler closure used by ``KSAMPLER``."""

    if method not in FLOWEDIT_METHODS:
        raise ValueError(f"unknown FlowEdit integrator {method!r}")

    def flowedit_sample_advanced(model, x_init, sigmas, extra_args=None, callback=None, disable=None):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        extra_args = {} if extra_args is None else extra_args

        model_options = extra_args.get("model_options", {})
        transformer_options = model_options.get("transformer_options", {})
        transformer_options = {**transformer_options}
        model_options["transformer_options"] = transformer_options
        extra_args["model_options"] = model_options

        source_extra_args = {
            **extra_args,
            "model_options": {"transformer_options": {**transformer_options, "latent_type": "source"}},
        }

        sigmas = sigmas[skip_steps:]

        x_tgt = x_init.clone()
        N = len(sigmas) - 1
        s_in = x_init.new_ones([x_init.shape[0]])

        noise_mask = extra_args.get("denoise_mask", None)
        if noise_mask is None:
            noise_mask = torch.ones_like(x_init)
        else:
            extra_args["denoise_mask"] = None
            source_extra_args["denoise_mask"] = None

        history = []

        for i in trange(N, disable=disable):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            noise = torch.randn(x_init.shape, generator=generator).to(x_init.device)

            refine = i >= N - refine_steps
            if i == N - refine_steps:
                zt_src = (1.0 - sigma) * x_init + sigma * noise
                x_tgt = x_tgt + (zt_src - x_init) * noise_mask
                history = []

            sigma_down, alpha_ratio, sigma_up = flowedit_sde_target(sigma_next, eta)

            if method in MULTISTEP_METHODS:
                x_tgt, history = multistep_integrate_step(
                    MULTISTEP_METHODS[method],
                    model,
                    x_tgt,
                    sigma,
                    sigma_down,
                    x_init,
                    noise,
                    refine,
                    extra_args,
                    source_extra_args,
                    transformer_options,
                    s_in,
                    noise_mask,
                    history,
                )
            else:
                x_tgt = rk_integrate_step(
                    method,
                    model,
                    x_tgt,
                    sigma,
                    sigma_down,
                    x_init,
                    noise,
                    refine,
                    extra_args,
                    source_extra_args,
                    transformer_options,
                    s_in,
                    noise_mask,
                )

            if eta > 0.0:
                churn_noise = torch.randn(x_init.shape, generator=generator).to(x_init.device)
                x_churned = alpha_ratio * x_tgt + sigma_up * churn_noise
                x_tgt = x_tgt * (1.0 - noise_mask) + x_churned * noise_mask

            if callback is not None:
                callback({
                    "x": x_tgt,
                    "denoised": x_tgt,
                    "i": i + skip_steps,
                    "sigma": sigmas[i],
                    "sigma_hat": sigmas[i],
                })

        return x_tgt

    return flowedit_sample_advanced


class DiTFlowEditSamplerAdvancedNode:
    """FlowEdit sampler with selectable integrators and optional eta SDE churn.

    Integrators are classical explicit Runge-Kutta and variable-step
    Adams-Bashforth on the FlowEdit delta field. ``eta=0`` is deterministic;
    ``eta>0`` adds rectified-flow VP churn after each step (extension beyond
    the FlowEdit paper).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "method": (list(FLOWEDIT_METHODS), {"default": "ab2"}),
                "eta": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "skip_steps": ("INT", {"default": 4, "min": 0, "max": 10000}),
                "refine_steps": ("INT", {"default": 8, "min": 0, "max": 10000}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    CATEGORY = "sampling/dit_flowedit"

    def build(self, method, eta, skip_steps, refine_steps, seed):
        sampler = KSAMPLER(get_flowedit_sample_advanced(method, eta, skip_steps, refine_steps, seed))
        return (sampler,)
