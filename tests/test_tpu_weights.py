import unittest

import torch

from server.tpu_weights import (
  FLIPPED_ATTR,
  SCALE_ATTR,
  check_flipped_again,
  check_fp8_matches_sampler_dtype,
  check_fp8_requantized,
  clear_flipped,
  flipped_modules,
  fp8_modules,
  remember_flipped,
)


def model_with_flags(*flags: bool) -> torch.nn.Sequential:
  model = torch.nn.Sequential(*(torch.nn.Linear(2, 2) for _ in flags))
  for layer, flag in zip(model, flags, strict=True):
    setattr(layer, FLIPPED_ATTR, flag)
  return model


class FlippedModulesTest(unittest.TestCase):
  def test_finds_only_flagged_layers(self) -> None:
    model = model_with_flags(True, False, True)
    self.assertEqual(flipped_modules(model), [model[0], model[2]])

  def test_a_gpu_model_has_none(self) -> None:
    self.assertEqual(flipped_modules(torch.nn.Linear(2, 2)), [])

  def test_check_fails_until_every_cleared_layer_is_flagged_again(self) -> None:
    model = model_with_flags(True, True)
    layers = flipped_modules(model)
    clear_flipped(layers)
    self.assertEqual(flipped_modules(model), [])
    with self.assertRaisesRegex(RuntimeError, "2 of 2 TPU linear layers were not reloaded from /ckpt"):
      check_flipped_again(layers, "/ckpt")
    setattr(model[0], FLIPPED_ATTR, True)
    with self.assertRaisesRegex(RuntimeError, "1 of 2"):
      check_flipped_again(layers, "/ckpt")
    setattr(model[1], FLIPPED_ATTR, True)
    check_flipped_again(layers, "/ckpt")

  def test_nothing_to_check_on_gpu(self) -> None:
    check_flipped_again([], "/ckpt")

  def test_remember_flipped_preserves_layers_cleared_by_failed_reload(self) -> None:
    model = model_with_flags(True, True)
    known = flipped_modules(model)
    clear_flipped(known)
    # Only the first layer gets re-flipped on a partial reload; the second stays clear.
    setattr(model[0], FLIPPED_ATTR, True)
    self.assertEqual(flipped_modules(model), [model[0]])
    tracked = remember_flipped(model, known)
    self.assertEqual(tracked, [model[0], model[1]])
    with self.assertRaisesRegex(RuntimeError, "1 of 2 TPU linear layers were not reloaded from /ckpt"):
      check_flipped_again(tracked, "/ckpt")
    setattr(model[1], FLIPPED_ATTR, True)
    check_flipped_again(remember_flipped(model, known), "/ckpt")

  def test_remember_flipped_adds_newly_flagged_layers_once(self) -> None:
    model = model_with_flags(True, False)
    known = flipped_modules(model)
    setattr(model[1], FLIPPED_ATTR, True)
    self.assertEqual(remember_flipped(model, known), [model[0], model[1]])
    self.assertEqual(remember_flipped(model, known), [model[0], model[1]])


def _make_fp8_layer(scale_value: float = 1.0, flipped: bool = True) -> torch.nn.Module:
  layer = torch.nn.Linear(2, 2, bias=False)
  layer.weight = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.float8_e4m3fn), requires_grad=False)
  setattr(layer, SCALE_ATTR, torch.full((2,), scale_value, dtype=torch.float32))
  if flipped:
    setattr(layer, FLIPPED_ATTR, True)
  return layer


class Fp8WeightsTest(unittest.TestCase):
  def test_fp8_modules_finds_only_tpu_fp8_layers(self) -> None:
    gpu_fp8 = _make_fp8_layer(flipped=False)
    delattr(gpu_fp8, SCALE_ATTR)
    gpu_fp8.weight_scale_inv = torch.ones((1, 1), dtype=torch.float32)
    model = torch.nn.Sequential(_make_fp8_layer(), torch.nn.Linear(2, 2, dtype=torch.bfloat16), gpu_fp8, _make_fp8_layer())
    self.assertEqual(fp8_modules(model), [model[0], model[3]])

  def test_check_fp8_requantized_passes_with_finite_scales(self) -> None:
    layers = [_make_fp8_layer(0.5), _make_fp8_layer(2.0)]
    check_fp8_requantized(layers, "/ckpt")
    check_fp8_requantized([], "/ckpt")

  def test_check_fp8_requantized_fails_on_bf16_fallback(self) -> None:
    layers = [_make_fp8_layer(), torch.nn.Linear(2, 2, dtype=torch.bfloat16)]
    setattr(layers[1], SCALE_ATTR, torch.ones(2, dtype=torch.float32))
    with self.assertRaisesRegex(RuntimeError, "1 of 2 TPU FP8 layers"):
      check_fp8_requantized(layers, "/ckpt")

  def test_check_fp8_requantized_fails_on_missing_or_nonfinite_scale(self) -> None:
    missing_scale = _make_fp8_layer()
    delattr(missing_scale, SCALE_ATTR)
    with self.assertRaisesRegex(RuntimeError, "1 of 1 TPU FP8 layers"):
      check_fp8_requantized([missing_scale], "/ckpt")

    nan_scale = _make_fp8_layer(float("nan"))
    with self.assertRaisesRegex(RuntimeError, "1 of 1 TPU FP8 layers"):
      check_fp8_requantized([nan_scale], "/ckpt")

    inf_scale = _make_fp8_layer(float("inf"))
    with self.assertRaisesRegex(RuntimeError, "1 of 1 TPU FP8 layers"):
      check_fp8_requantized([inf_scale], "/ckpt")

  def test_check_fp8_matches_sampler_dtype(self) -> None:
    fp8_model = torch.nn.Sequential(_make_fp8_layer(), torch.nn.LayerNorm(2))
    bf16_model = torch.nn.Sequential(torch.nn.Linear(2, 2, dtype=torch.bfloat16))

    self.assertEqual(check_fp8_matches_sampler_dtype(fp8_model, "fp8"), 1)
    self.assertEqual(check_fp8_matches_sampler_dtype(bf16_model, "bfloat16"), 0)
    self.assertEqual(check_fp8_matches_sampler_dtype(fp8_model, None), 1)
    self.assertEqual(check_fp8_matches_sampler_dtype(bf16_model, ""), 0)

    with self.assertRaisesRegex(RuntimeError, "quantized no layer to FP8"):
      check_fp8_matches_sampler_dtype(bf16_model, "fp8")
    with self.assertRaisesRegex(RuntimeError, "holds 1 FP8 layers"):
      check_fp8_matches_sampler_dtype(fp8_model, "bfloat16")


if __name__ == "__main__":
  unittest.main()
