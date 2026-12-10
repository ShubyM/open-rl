"""Unit tests for aligned pass planning, loss scaling, barrier(), and TPU chunked logprob sync."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from training import distributed
from training.trainer_worker import BaseTrainerWorker, chunk_target_logprobs
from training.types import Datum


def make_datum(length: int, target_length: int | None = None) -> Datum:
  tlen = target_length if target_length is not None else length
  return Datum(
    model_input=list(range(1, length + 1)),
    loss_fn_inputs={
      "target_tokens": {"data": list(range(1, tlen + 1))},
      "weights": {"data": [1.0] * tlen},
    },
  )


class AlignedWorker(BaseTrainerWorker):
  aligned_shapes = True
  backward_runs_collectives = True

  def __init__(self, rank: int, world: int, bucketing: bool = False, gathered_budgets: list[int] | None = None):
    super().__init__()
    self._rank = rank
    self._world = world
    self._bucketing = bucketing
    self._gathered_budgets = gathered_budgets

  def shard_rank(self) -> int:
    return self._rank

  def shard_count(self) -> int:
    return self._world

  def shard_all_gather_object(self, value: object) -> list[object]:
    if self._gathered_budgets is not None:
      return list(self._gathered_budgets)
    return [value]

  def shape_bucketing_enabled(self) -> bool:
    return self._bucketing


class TrainerPassPlanTest(unittest.TestCase):
  def test_aligned_passes_give_identical_shapes_across_ranks_even_with_remainder(self) -> None:
    data = [make_datum(10), make_datum(20), make_datum(15), make_datum(12), make_datum(18)]
    plans = [AlignedWorker(r, 4, bucketing=True).plan_passes(data, token_budget=512) for r in range(4)]

    # Every rank has the same pass count and identical padded shapes on every pass.
    self.assertEqual(len({len(p) for p in plans}), 1)
    for pass_idx in range(len(plans[0])):
      shapes = {(p[pass_idx].rows, p[pass_idx].input_width, p[pass_idx].target_width) for p in plans}
      self.assertEqual(len(shapes), 1)
      rows, input_width, target_width = next(iter(shapes))
      self.assertEqual(rows, 2)
      self.assertEqual(input_width, 64)
      self.assertEqual(target_width, 64)

    # Every datum index is covered exactly once across all ranks.
    covered = sorted(idx for p in plans for training_pass in p for idx in training_pass.indices)
    self.assertEqual(covered, list(range(len(data))))

  def test_aligned_passes_pad_short_ranks_when_fewer_datums_than_ranks(self) -> None:
    data = [make_datum(8), make_datum(16)]
    plans = [AlignedWorker(r, 4, bucketing=False).plan_passes(data, token_budget=512) for r in range(4)]
    for r, plan in enumerate(plans):
      self.assertEqual(len(plan), 1)
      self.assertEqual(plan[0].rows, 1)
      self.assertEqual(plan[0].input_width, 16)
      self.assertEqual(plan[0].target_width, 16)
      self.assertEqual(plan[0].indices, [r] if r < 2 else [])

  def test_aligned_passes_uses_minimum_token_budget_across_ranks(self) -> None:
    data = [make_datum(16) for _ in range(4)]
    # Without agreement, rank 0 (budget 25 -> 50 total, 3 datums + 1 datum) and rank 1
    # (budget 16 -> 32 total, 2 + 2) would cut different plans and duplicate datum 3.
    budgets = [25, 16]
    plans = [AlignedWorker(r, 2, bucketing=False, gathered_budgets=budgets).plan_passes(data, token_budget=budgets[r]) for r in range(2)]

    self.assertEqual([len(p) for p in plans], [2, 2])
    for pass_idx in range(2):
      shapes = {(p[pass_idx].rows, p[pass_idx].input_width, p[pass_idx].target_width) for p in plans}
      self.assertEqual(shapes, {(1, 16, 16)})
    covered = sorted(idx for p in plans for training_pass in p for idx in training_pass.indices)
    self.assertEqual(covered, list(range(len(data))))

  def test_chunk_target_logprobs_synchronizes_only_on_tpu(self) -> None:
    head = torch.nn.Linear(4, 8, bias=False)
    hidden = torch.randn(3, 4)
    targets = torch.tensor([0, 1, 2])

    with patch("torch.accelerator.synchronize") as sync:
      out = chunk_target_logprobs(head, None, hidden, targets)
    self.assertEqual(tuple(out.shape), (3,))
    sync.assert_not_called()

    fake_tpu_hidden = SimpleNamespace(device=SimpleNamespace(type="tpu"))
    with patch("torch.accelerator.synchronize") as sync:
      out = chunk_target_logprobs(lambda _: head(hidden), None, fake_tpu_hidden, targets)  # type: ignore[arg-type]
    self.assertEqual(tuple(out.shape), (3,))
    sync.assert_called_once()

  def test_barrier_runs_cpu_all_reduce_only_when_distributed(self) -> None:
    with patch.object(distributed, "is_distributed", return_value=False), patch("torch.distributed.all_reduce") as all_reduce:
      distributed.barrier()
    all_reduce.assert_not_called()

    with patch.object(distributed, "is_distributed", return_value=True), patch("torch.distributed.all_reduce") as all_reduce:
      distributed.barrier()
    all_reduce.assert_called_once()
    tensor = all_reduce.call_args[0][0]
    self.assertEqual(tensor.device.type, "cpu")
    self.assertEqual(tuple(tensor.shape), (1,))


if __name__ == "__main__":
  unittest.main()
