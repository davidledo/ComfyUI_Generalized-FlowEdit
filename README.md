# ComfyUI_Generalized-FlowEdit

Inversion-free image editing for flow-matching DiTs via
[FlowEdit](https://arxiv.org/abs/2412.08629) (Kulikov, Kleiner, Huberman-Spiegelglas
& Michaeli, 2024). Built on **logtd**'s FlowEdit nodes in
[ComfyUI-Fluxtapoz](https://github.com/logtd/ComfyUI-Fluxtapoz) and
[ComfyUI-HunyuanLoom](https://github.com/logtd/ComfyUI-HunyuanLoom), generalized to any
rectified-flow model in ComfyUI.

![FlowEdit turning a cat into a raven with Qwen Image, Anima, Z-Image and Z-Image-Turbo](assets/overview.jpg)

## Supported models

Tested, each with an example workflow:

| Model | Guider | CFG source / target | Steps | `skip_steps` / `refine_steps` |
| --- | --- | --- | --- | --- |
| Qwen Image | `DiT-FlowEdit Guider CFG` | 1.5 / 5.0 | 12 | 3 / 7 |
| Z-Image (base) | `DiT-FlowEdit Guider CFG` | 3.0 / 5.0 | 16 | 4 / 10 |
| Z-Image-Turbo | `DiT-FlowEdit Guider` | - | 8 | 2 / 4 |
| FLUX.1-dev | `DiT-FlowEdit Guider` + `FluxGuidance` | 1.5 / 5.5 (guidance) | 28 | 4 / 0 |
| Anima | `DiT-FlowEdit Guider CFG` | 5.0 / 9.0 | 30 | 9 / 15 |
| Krea 2 Turbo | `DiT-FlowEdit Guider` | - | 8 | 2 / 3 |
| MOSS Image | `DiT-FlowEdit Guider CFG` | 3.5 / 7.0 | 25 | 5 / 10 |

The values are for an object swap (the cat into a raven, above). Bigger edits, such as a
style change, usually need a higher `target_cfg` or fewer `skip_steps`. For Krea 2 Raw, use
the CFG guider at 2.5 / 5.0 with 20 steps.

Should work, untested: SD3 / SD3.5, Chroma, FLUX.2, HiDream, Wan 2.1, HunyuanVideo, and other
models whose prediction type is rectified-flow velocity (`CONST`) and that forward
`transformer_options` through their blocks.

### What won't work

- **Models that are not rectified flow**, such as SD1.5 and SDXL (eps / v-prediction).
  FlowEdit integrates the model's velocity field, which these models don't predict.
  `DiT-FlowEdit Reverse Model Pred` raises an error for them.
- **Cosmos-Predict2 video models**: their `COSMOS_RFLOW` prediction scales the input
  differently; also rejected with an error. Anima is fine.
- **Wan 2.2 14B**: it switches between a high-noise and a low-noise model mid-schedule, and a
  guider holds one model.
- **Models with a custom noise scale** (MiniMax H3, SenseNova) run, but the sampler uses
  unit-variance noise, so results may be off.

## What is FlowEdit?

FlowEdit edits a real image with a flow-matching model **without inversion**. Given a source
latent `x_init`, a source prompt and a target prompt, it integrates

```
x_tgt += (sigma_next - sigma) * (v_tgt(x_tgt + delta, sigma) - v_src(z_src, sigma))
```

over a trimmed sigma schedule, using the model's velocity field directly. The result keeps the
source image's structure while replacing its content with the target prompt.

## Installation

```
cd ComfyUI/custom_nodes
git clone https://github.com/davidledo/ComfyUI_Generalized-FlowEdit
```

No extra Python dependencies.

## Nodes

All nodes are in `sampling/dit_flowedit`.

| Node | Purpose |
| --- | --- |
| `DiT-FlowEdit Reverse Model Pred` | Makes the model return raw velocity, which the FlowEdit samplers need. Keeps the model's own schedule (shift, timestep multiplier, custom sigma grids). |
| `DiT-FlowEdit Guider` | Positive-only source / target conditioning at CFG 1, for distilled models (Z-Image-Turbo, Krea 2 Turbo, FLUX.1-dev with `FluxGuidance`). |
| `DiT-FlowEdit Guider CFG` | Source and target positives and negatives, each branch with its own CFG. |
| `DiT-FlowEdit Sampler` | The FlowEdit update: `skip_steps`, `refine_steps`, `seed`. |
| `DiT-FlowEdit Sampler (Advanced)` | Adds an integrator choice and `eta` noise churn. `euler` with `eta = 0` matches the basic sampler. |

Advanced sampler methods: `euler`; `ab2` and `ab3` (variable-step Adams-Bashforth, one model
evaluation per step like `euler`); `midpoint_2s`, `heun_2s`, `kutta3_3s`, `ssprk3_3s` and
`rk4_4s` (explicit Runge-Kutta, 2-4 evaluations per step). `eta > 0` adds rectified-flow noise
churn after each step, an extension beyond the FlowEdit paper; start around 0.1-0.3.

## Example workflows

In `example_workflows/`, also listed under this pack in ComfyUI's template browser. All edit
the photo in `assets/flow-edit-example.jpg` (copy it into `ComfyUI/input`) from "A photo of a
Maine Coon cat sitting on a park bench." to "A photo of a black raven sitting on a park
bench." Each has notes on the model files (with download links), prompts and step settings.

- `01_DiT-FlowEdit_Z-Image_Turbo` - simplest setup: basic guider, 8 steps.
- `02_DiT-FlowEdit_FLUX-dev` - basic guider with `FluxGuidance` per prompt.
- `03_DiT-FlowEdit_Qwen_Image` - CFG guider.
- `04_DiT-FlowEdit_Z-Image` - CFG guider.
- `05_DiT-FlowEdit_Anima` - CFG guider.
- `06_DiT-FlowEdit_Krea2_Turbo` - basic guider.
- `07_DiT-FlowEdit_MOSS_Image` - CFG guider.
- `08_DiT-FlowEdit_Generic_Advanced` - template for any flow DiT: optional shift override, the
  advanced sampler, and the per-model settings table.

The wiring is the same in all of them:

1. `VAEEncode` the source image.
2. Patch the model with `DiT-FlowEdit Reverse Model Pred`.
3. Encode a source prompt (describes the image) and a target prompt (describes the edit), plus
   negatives for the CFG guider.
4. Build the guider and a FlowEdit sampler.
5. Get sigmas from `BasicScheduler` on the patched model.
6. Run `SamplerCustomAdvanced` with `DisableNoise`: the sampler makes its own noise from `seed`.
7. `VAEDecode` and save.

### Tuning

- `skip_steps` skips the noisiest steps: higher keeps more of the source. `refine_steps` runs
  the last steps on the target prompt only. Rule of thumb for `N` steps: skip about `0.2·N`,
  refine about `0.4·N`.
- Keep `source_cfg` around half of `target_cfg`. Raise `target_cfg` for a stronger edit.
- Distilled models have no usable CFG signal: use the basic guider and control strength with
  `skip_steps`, or with the target `FluxGuidance` for FLUX.1-dev.
- To change the shift, put a core `ModelSampling*` node **before** Reverse Model Pred; one
  placed after it replaces the patch. `ModelSamplingAuraFlow` suits models with a timestep
  multiplier of 1 (Qwen Image, Z-Image, Anima, Krea 2, MOSS Image), `ModelSamplingSD3` suits
  Wan, HunyuanVideo, SD3 and HiDream, and `ModelSamplingFlux` suits FLUX.

## Notes

- **Seed isolation**: the samplers create a fresh `torch.Generator` on every run instead of
  seeding the global RNG, so other nodes in the graph cannot change the result for a given `seed`.
- The sampler is shape-agnostic: 5D Wan-VAE latents (Qwen Image, Anima, Krea 2) and 4D Flux /
  Flux2 latents work unchanged.
- An optional `denoise_mask` (from `SetLatentNoiseMask`) limits the edit to a region.

## Credits

- [FlowEdit](https://github.com/fallenshock/FlowEdit) - Vladimir Kulikov, Matan Kleiner, Inbar
  Huberman-Spiegelglas and Tomer Michaeli: the method.
- **logtd** - [ComfyUI-Fluxtapoz](https://github.com/logtd/ComfyUI-Fluxtapoz) (GPL-3.0): the
  guider / sampler / reverse-prediction node design and the FlowEdit sampler loop this pack is
  adapted from. [ComfyUI-HunyuanLoom](https://github.com/logtd/ComfyUI-HunyuanLoom) (GPL-3.0):
  the HunyuanVideo / Wan version of the same nodes and the `denoise_mask` handling.
- **ClownsharkBatwing** - [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF): the
  rectified-flow noise churn behind the advanced sampler's `eta`.

```
@article{kulikov2024flowedit,
  title  = {FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models},
  author = {Kulikov, Vladimir and Kleiner, Matan and Huberman-Spiegelglas, Inbar and Michaeli, Tomer},
  journal= {arXiv preprint arXiv:2412.08629},
  year   = {2024}
}
```

## License

GPL-3.0, as required by the Fluxtapoz and HunyuanLoom code it is adapted from. See `LICENSE`.
