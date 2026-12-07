import unittest

import torch

from server.tpu_weights import FLIPPED_ATTR, check_flipped_again, clear_flipped, flipped_modules, remember_flipped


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


if __name__ == "__main__":
  unittest.main()
