import torch
from tqdm import trange

from comfy.samplers import KSAMPLER, CFGGuider, sampling_function


class FlowEditGuider(CFGGuider):
    """CFGGuider that switches between source/target conds per ``latent_type``.

    The FlowEdit sampler stamps ``transformer_options['latent_type']`` to either
    ``'source'`` or ``'target'`` before each model evaluation, and this guider
    pulls the matching conditioning + cfg pair. Mirrors Fluxtapoz's
    ``FlowEditGuider`` and HunyuanLoom's ``FlowEditGuider``.
    """

    def __init__(self, model_patcher):
        super().__init__(model_patcher)
        self.cfgs = {}

    def set_conds(self, **kwargs):
        self.inner_set_conds(kwargs)

    def set_cfgs(self, **kwargs):
        self.cfgs = {**kwargs}

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        latent_type = model_options['transformer_options']['latent_type']
        positive = self.conds.get(f'{latent_type}_positive', None)
        negative = self.conds.get(f'{latent_type}_negative', None)
        cfg = self.cfgs.get(latent_type, self.cfg)
        return sampling_function(
            self.inner_model, x, timestep, negative, positive, cfg,
            model_options=model_options, seed=seed,
        )


class DiTFlowEditGuiderNode:
    """Basic FlowEdit guider: positive-only conds, cfg fixed at 1.0.

    For guidance-distilled models where CFG is unnecessary: Z-Image-Turbo
    (cfg=1), or FLUX.1-dev with ``FluxGuidance`` set on each conditioning.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "source_cond": ("CONDITIONING",),
                "target_cond": ("CONDITIONING",),
            }
        }

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "sampling/dit_flowedit"

    def get_guider(self, model, source_cond, target_cond):
        guider = FlowEditGuider(model)
        guider.set_conds(source_positive=source_cond, target_positive=target_cond)
        guider.set_cfg(1.0)
        return (guider,)


class DiTFlowEditGuiderCFGNode:
    """FlowEdit guider with real CFG on both the source and the target branch.

    ``source_cfg`` is usually about half of ``target_cfg``; per-model starting
    values are in the README.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "source_pos": ("CONDITIONING",),
                "source_neg": ("CONDITIONING",),
                "target_pos": ("CONDITIONING",),
                "target_neg": ("CONDITIONING",),
                "source_cfg": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 100.0, "step": 0.05}),
                "target_cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "sampling/dit_flowedit"

    def get_guider(self, model, source_pos, source_neg, target_pos, target_neg, source_cfg, target_cfg):
        guider = FlowEditGuider(model)
        guider.set_conds(
            source_positive=source_pos,
            source_negative=source_neg,
            target_positive=target_pos,
            target_negative=target_neg,
        )
        guider.set_cfgs(source=source_cfg, target=target_cfg)
        return (guider,)


def get_flowedit_sample(skip_steps, refine_steps, seed):
    """Build the FlowEdit sampler closure used by ``KSAMPLER``.

    Algorithm adapted from Fluxtapoz's ``flowedit_sample`` (Kulikov et al.,
    "FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models",
    arXiv:2412.08629), with these changes:

    * Whitespace-in-``latent_type`` bug from Fluxtapoz fixed.
    * Optional ``denoise_mask`` honored so inpainting flows can constrain
      edits to a region (HunyuanLoom-style, simpler refine path).
    * **Seed isolation**: the RNG is a fresh ``torch.Generator`` created
      inside the closure on every call, rather than mutating the global
      ``torch.default_generator`` via ``torch.manual_seed`` at builder time,
      so other nodes consuming the global RNG cannot change the result.
    """

    def flowedit_sample(model, x_init, sigmas, extra_args=None, callback=None, disable=None):
        # CPU generator so seeds reproduce across devices.
        generator = torch.Generator(device='cpu').manual_seed(int(seed))

        extra_args = {} if extra_args is None else extra_args

        model_options = extra_args.get('model_options', {})
        transformer_options = model_options.get('transformer_options', {})
        transformer_options = {**transformer_options}
        model_options['transformer_options'] = transformer_options
        extra_args['model_options'] = model_options

        source_extra_args = {
            **extra_args,
            'model_options': {'transformer_options': {**transformer_options, 'latent_type': 'source'}},
        }

        sigmas = sigmas[skip_steps:]

        x_tgt = x_init.clone()
        N = len(sigmas) - 1
        s_in = x_init.new_ones([x_init.shape[0]])

        noise_mask = extra_args.get('denoise_mask', None)
        if noise_mask is None:
            noise_mask = torch.ones_like(x_init)
        else:
            extra_args['denoise_mask'] = None
            source_extra_args['denoise_mask'] = None

        for i in trange(N, disable=disable):
            sigma = sigmas[i]
            noise = torch.randn(x_init.shape, generator=generator).to(x_init.device)

            zt_src = (1 - sigma) * x_init + sigma * noise

            if i < N - refine_steps:
                zt_tgt = x_tgt + zt_src - x_init
                transformer_options['latent_type'] = 'source'
                source_extra_args['model_options']['transformer_options']['latent_type'] = 'source'
                vt_src = model(zt_src, sigma * s_in, **source_extra_args)
            else:
                if i == N - refine_steps:
                    x_tgt = x_tgt + (zt_src - x_init) * noise_mask
                zt_tgt = x_tgt
                vt_src = 0

            transformer_options['latent_type'] = 'target'
            vt_tgt = model(zt_tgt, sigma * s_in, **extra_args)

            v_delta = vt_tgt - vt_src
            x_tgt = x_tgt + (sigmas[i + 1] - sigmas[i]) * v_delta * noise_mask

            if callback is not None:
                callback({
                    'x': x_tgt,
                    'denoised': x_tgt,
                    'i': i + skip_steps,
                    'sigma': sigmas[i],
                    'sigma_hat': sigmas[i],
                })

        return x_tgt

    return flowedit_sample


class DiTFlowEditSamplerNode:
    """Custom KSAMPLER that runs the FlowEdit ODE update.

    Defaults (``skip_steps=4, refine_steps=8``) target a 20-step schedule.
    For other schedules, scale proportionally - rule of thumb:
    ``skip ~= 0.2 * N, refine ~= 0.4 * N`` for ``N`` total scheduler steps.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "skip_steps": ("INT", {"default": 4, "min": 0, "max": 10000}),
                "refine_steps": ("INT", {"default": 8, "min": 0, "max": 10000}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    CATEGORY = "sampling/dit_flowedit"

    def build(self, skip_steps, refine_steps, seed):
        sampler = KSAMPLER(get_flowedit_sample(skip_steps, refine_steps, seed))
        return (sampler,)
