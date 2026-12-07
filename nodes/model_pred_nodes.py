import copy

import comfy.model_sampling


class ReverseCONST:
    """Prediction mixin that exposes the model's velocity output directly.

    Standard CONST returns ``model_input - model_output * sigma`` from
    ``calculate_denoised``. FlowEdit needs the raw velocity ``v`` so the sampler
    can integrate the ODE update ``x_tgt += (sigma_next - sigma) * (v_tgt - v_src)``
    itself, so we override that method to return ``model_output`` unchanged.
    """

    def calculate_denoised(self, sigma, model_output, model_input):
        return model_output

    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        return latent_image


class DiTFlowEditReverseModelPredNode:
    """Patch a flow model so its sampler returns velocity for FlowEdit.

    Mirrors Fluxtapoz's ``OutFluxModelSamplingPred`` (with ``reverse_ode=True``)
    and HunyuanLoom's ``HYReverseModelSamplingPred``, but keeps the model's own
    sampling schedule (shift, timestep multiplier, custom sigma grids) and only
    swaps the prediction type. Works for any model whose prediction is
    rectified-flow velocity (``CONST``). To change the shift, put a core
    ``ModelSampling*`` node *before* this one.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "sampling/dit_flowedit"

    def patch(self, model):
        model_sampling = model.get_model_object("model_sampling")
        if not isinstance(model_sampling, comfy.model_sampling.CONST):
            raise ValueError(f"DiT-FlowEdit needs a rectified-flow (CONST) model, got {type(model_sampling).__name__}.")

        reverse = copy.copy(model_sampling)
        reverse.__class__ = type(f"Reverse{type(model_sampling).__name__}", (ReverseCONST, type(model_sampling)), {})

        m = model.clone()
        m.add_object_patch("model_sampling", reverse)
        return (m,)
