"""Transposed and FP8-quantized linear weights on the TPU vLLM platform.

Once loaded, the TPU platform stores each linear layer's weight transposed and
marks the layer with _tpu_weight_flipped. A full reload rebuilds the weight in
checkpoint layout, and the platform transposes it again only if the flag is
clear, setting the flag once it has.

With quantization="fp8" the same post-load step also quantizes a BF16 weight:
the layer then holds a float8_e4m3fn weight and a float32 weight_scale with one
entry per output channel. That step returns early while the flag is set, so a
reload re-quantizes a layer only after its flag was cleared.
"""

import torch

FLIPPED_ATTR = "_tpu_weight_flipped"
SCALE_ATTR = "weight_scale"
TPU_FP8_SAMPLER_DTYPE = "fp8"
FP8_DTYPES = tuple(dtype for name in ("float8_e4m3fn", "float8_e4m3fnuz") if (dtype := getattr(torch, name, None)) is not None)


def flipped_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
  """The layers holding transposed weights. None on GPU."""
  return [module for module in model.modules() if getattr(module, FLIPPED_ATTR, False)]


def remember_flipped(model: torch.nn.Module, known: list[torch.nn.Module]) -> list[torch.nn.Module]:
  """Add any newly flagged layers to known and return it.

  A failed reload leaves flags clear, so keeping every layer the TPU platform
  has marked ensures retries still verify all of them and reject sparse deltas.
  """
  seen = {id(module) for module in known}
  for module in flipped_modules(model):
    if id(module) not in seen:
      seen.add(id(module))
      known.append(module)
  return known


def clear_flipped(modules: list[torch.nn.Module]) -> None:
  for module in modules:
    setattr(module, FLIPPED_ATTR, False)


def check_flipped_again(modules: list[torch.nn.Module], path: str) -> None:
  """Fail if a reload left any of these layers untransposed."""
  missed = [module for module in modules if not getattr(module, FLIPPED_ATTR, False)]
  if missed:
    raise RuntimeError(f"{len(missed)} of {len(modules)} TPU linear layers were not reloaded from {path}")


def _has_fp8_weight(module: torch.nn.Module) -> bool:
  weight = getattr(module, "weight", None)
  return isinstance(weight, torch.Tensor) and weight.dtype in FP8_DTYPES


def fp8_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
  """The TPU layers holding an FP8 weight. None on GPU or a BF16 sampler."""
  return [module for module in model.modules() if getattr(module, FLIPPED_ATTR, False) and _has_fp8_weight(module)]


def check_fp8_requantized(modules: list[torch.nn.Module], path: str) -> None:
  """Fail if a reload left any of these layers without an FP8 weight and a finite scale.

  A channel's scale is its largest weight magnitude over the FP8 maximum, so a
  NaN or infinite weight in the checkpoint makes that scale non-finite.
  """
  bad = []
  for module in modules:
    scale = getattr(module, SCALE_ATTR, None)
    if (
      not _has_fp8_weight(module)
      or not isinstance(scale, torch.Tensor)
      or not scale.is_floating_point()
      or not bool(torch.isfinite(scale.detach().to("cpu")).all())
    ):
      bad.append(module)
  if bad:
    raise RuntimeError(f"{len(bad)} of {len(modules)} TPU FP8 layers have no FP8 weight with a finite {SCALE_ATTR} after reloading {path}")


def check_fp8_matches_sampler_dtype(model: torch.nn.Module, sampler_dtype: str | None) -> int:
  """Fail if the platform's quantization differs from the dtype this sampler was asked to run. Returns the FP8 layer count."""
  count = len(fp8_modules(model))
  requested = (sampler_dtype or "").strip().lower()
  if requested == TPU_FP8_SAMPLER_DTYPE and not count:
    raise RuntimeError(
      f"OPEN_RL_SAMPLER_DTYPE={TPU_FP8_SAMPLER_DTYPE} but the TPU platform quantized no layer to FP8, so this sampler would serve BF16 weights"
    )
  if requested and requested != TPU_FP8_SAMPLER_DTYPE and count:
    raise RuntimeError(f"OPEN_RL_SAMPLER_DTYPE={requested} but the TPU platform holds {count} FP8 layers; set it to {TPU_FP8_SAMPLER_DTYPE}")
  return count
