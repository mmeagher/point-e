# Control Parameters for Point Cloud Generation

Based on analysis of the Point-E codebase, here are the key parameters you can control to customize your point cloud generation:

## 1. Number of Points

Controlled in `PointCloudSampler` initialization at [text2pointcloud.ipynb:cell-2](point_e/examples/text2pointcloud.ipynb#cell-2):

```python
sampler = PointCloudSampler(
    device=device,
    models=[base_model, upsampler_model],
    diffusions=[base_diffusion, upsampler_diffusion],
    num_points=[1024, 4096 - 1024],  # ← THIS CONTROLS TOTAL POINTS
    ...
)
```

**Current:** `[1024, 4096 - 1024]` = 4,096 total points (1,024 from base model + 3,072 from upsampler)

**To change:** Modify the `num_points` parameter. Examples:
- More points: `[2048, 8192 - 2048]` = 8,192 points
- Fewer points: `[512, 2048 - 512]` = 2,048 points
- Just base model: `[1024]` with only `[base_model]` and `[base_diffusion]`

## 2. Noisiness/Precision Control

Multiple parameters control the precision and quality of the point cloud boundaries:

### A. `s_churn` (Stochasticity/Randomness) - **Most Direct Control**

Located at [sampler.py:40](point_e/diffusion/sampler.py#L40):

```python
sampler = PointCloudSampler(
    ...
    s_churn: Sequence[float] = (3, 0),  # ← THIS CONTROLS NOISINESS
)
```

- **Current:** `(3, 0)` - base model has churn=3, upsampler has churn=0
- **What it does:** Controls random noise injection during sampling (see [k_diffusion.py:258-264](point_e/diffusion/k_diffusion.py#L258-L264))
- **Lower values (0-1):** More precise, cleaner boundaries
- **Higher values (3-10):** More stochastic, noisier, more variation
- **Recommended range:** 0 to 5

### B. `karras_steps` (Sampling Steps) - Quality vs Speed

Located at [sampler.py:37](point_e/diffusion/sampler.py#L37):

```python
sampler = PointCloudSampler(
    ...
    karras_steps: Sequence[int] = (64, 64),  # ← DENOISING STEPS
)
```

- **Current:** `(64, 64)` - 64 steps for each model
- **More steps (128, 256):** Better quality, sharper boundaries, slower
- **Fewer steps (32, 16):** Faster, but noisier/less precise
- **Recommended:** 64-128 for good quality

### C. `guidance_scale` (Prompt Adherence)

Located at [sampler.py:34](point_e/diffusion/sampler.py#L34):

```python
sampler = PointCloudSampler(
    ...
    guidance_scale: Sequence[float] = (3.0, 0.0),  # ← PROMPT STRENGTH
)
```

- **Current:** `(3.0, 0.0)` - strong guidance on base model, none on upsampler
- **Higher values (5.0-10.0):** Stronger adherence to prompt, sharper features
- **Lower values (1.0-2.0):** Softer, more averaged results
- **Recommended:** 2.0-5.0

### D. `sigma_min` and `sigma_max` (Noise Schedule Range)

Located at [sampler.py:38-39](point_e/diffusion/sampler.py#L38-L39):

```python
sampler = PointCloudSampler(
    ...
    sigma_min: Sequence[float] = (1e-3, 1e-3),  # Minimum noise level
    sigma_max: Sequence[float] = (120, 160),     # Maximum noise level
)
```

- Controls the noise schedule range
- Generally don't need to modify unless you want very fine control

## Example Configurations

### Example 1: Cleaner, More Precise Point Cloud

Add this cell to your notebook to create a sampler with cleaner boundaries:

```python
# Create a new sampler with parameters for cleaner, more precise results
precise_sampler = PointCloudSampler(
    device=device,
    models=[base_model, upsampler_model],
    diffusions=[base_diffusion, upsampler_diffusion],
    num_points=[1024, 4096 - 1024],  # Same point count
    aux_channels=['R', 'G', 'B'],
    guidance_scale=[5.0, 0.0],        # Stronger guidance for sharper features
    model_kwargs_key_filter=('texts', ''),
    karras_steps=[128, 128],          # More steps for better quality
    s_churn=[0.5, 0],                 # Much less noise for cleaner boundaries
)

# Then use precise_sampler instead of sampler for generation
samples = None
for x in tqdm(precise_sampler.sample_batch_progressive(batch_size=1, model_kwargs=dict(texts=[prompt]))):
    samples = x
```

### Example 2: Noisier, More Organic Point Cloud

```python
# Create a sampler with more organic/noisy appearance
organic_sampler = PointCloudSampler(
    device=device,
    models=[base_model, upsampler_model],
    diffusions=[base_diffusion, upsampler_diffusion],
    num_points=[1024, 4096 - 1024],
    aux_channels=['R', 'G', 'B'],
    guidance_scale=[2.0, 0.0],        # Less strict adherence
    model_kwargs_key_filter=('texts', ''),
    karras_steps=[64, 64],            # Standard steps
    s_churn=[5.0, 1.0],               # More randomness for organic look
)

# Then use organic_sampler instead of sampler for generation
samples = None
for x in tqdm(organic_sampler.sample_batch_progressive(batch_size=1, model_kwargs=dict(texts=[prompt]))):
    samples = x
```

### Example 3: High-Resolution Point Cloud

```python
# Create a high-resolution sampler with many points and high quality
highres_sampler = PointCloudSampler(
    device=device,
    models=[base_model, upsampler_model],
    diffusions=[base_diffusion, upsampler_diffusion],
    num_points=[2048, 8192 - 2048],  # Double the points (8,192 total)
    aux_channels=['R', 'G', 'B'],
    guidance_scale=[4.0, 0.0],
    model_kwargs_key_filter=('texts', ''),
    karras_steps=[128, 128],          # High quality steps
    s_churn=[1.0, 0],                 # Balanced noise
)

# Note: This will take longer to generate but produce higher detail
```

## Quick Reference

**For cleaner, sharper boundaries:**
- Decrease `s_churn` (try 0.5-1.0)
- Increase `karras_steps` (try 128)
- Increase `guidance_scale` (try 4.0-5.0)

**For more organic, varied appearance:**
- Increase `s_churn` (try 5.0-8.0)
- Keep `karras_steps` moderate (64)
- Decrease `guidance_scale` (try 2.0)

**For more detail:**
- Increase `num_points` (try doubling each value)
- Increase `karras_steps` for better quality

**Key Parameter for "Noisiness":** `s_churn` - lower it for cleaner boundaries (try 0.5-1.0), or raise it for more variation (try 5.0-8.0).
