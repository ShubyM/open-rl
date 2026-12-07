import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from server import training_requests_processor as trp
from server.store import InMemoryStore
from training import commands
from training.types import Datum, FFTConfig, TensorData


class PerModelStore(InMemoryStore):
  """The in-memory store, draining one model's queue the way RedisStore does."""

  async def get_requests_for_model(self, model_id):
    queue = self.queues.setdefault(model_id, asyncio.Queue())
    batch = [await queue.get()]
    while not queue.empty():
      batch.append(queue.get_nowait())
    return batch


def tiny_worker() -> trp.FFTTrainingWorker:
  torch.manual_seed(0)
  config = LlamaConfig(
    vocab_size=64,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=2,
    max_position_embeddings=64,
  )
  worker = trp.FFTTrainingWorker()
  worker.device = torch.device("cpu")
  # Already loaded, so create_model skips the hub download.
  worker.model = LlamaForCausalLM(config)
  worker.base_model_name = "tiny"
  return worker


class ExclusiveTrainerTest(unittest.IsolatedAsyncioTestCase):
  """An exclusive FFT trainer runs with no time slicer: it drains its own
  model's queue and saves while resident on the device."""

  async def test_a_full_step_runs_without_a_time_slicer(self) -> None:
    store = PerModelStore()
    row = [3, 5, 8, 13, 21, 34]
    datum = Datum(model_input=row[:-1], loss_fn_inputs={"target_tokens": TensorData(data=row[1:]), "weights": TensorData(data=[1.0] * 5)})
    with tempfile.TemporaryDirectory() as tmp:
      steps = [
        commands.CreateModel(
          request_id="create", model_id="run-a", base_model="tiny", fine_tuning_type="full", full_config=FFTConfig(cpu_offload=False)
        ),
        commands.ForwardBackward(request_id="fb", model_id="run-a", data=[datum]),
        commands.OptimStep(request_id="optim", model_id="run-a", adam_params={"learning_rate": 1e-3}),
        commands.SaveState(request_id="save", model_id="run-a", state_path=os.path.join(tmp, "state")),
      ]
      for step in steps:
        await store.put_request(commands.wire(step))

      with (
        patch.dict(os.environ, {"REDIS_URL": "redis://test", "OPEN_RL_TMP_DIR": tmp, "OPEN_RL_TIME_SLICING": "off"}),
        patch.object(trp, "time_slicer_client_from_env", side_effect=AssertionError("an exclusive trainer must not reach the slicer")),
      ):
        worker = tiny_worker()
        before = worker.model.lm_head.weight.detach().clone()
        processor = asyncio.create_task(trp.run_training_requests_processor(worker, "run-a", store=store))
        try:
          results = {step.request_id: await store.get_result(step.request_id, timeout=60) for step in steps}
        finally:
          processor.cancel()

      for request_id, result in results.items():
        self.assertIsNotNone(result, request_id)
        self.assertNotEqual(result.get("type"), "RequestFailedResponse", f"{request_id}: {result}")
      self.assertFalse(torch.equal(before, worker.model.lm_head.weight))
      self.assertTrue(os.listdir(os.path.join(tmp, "state")))

  async def test_restored_worker_applies_full_config_and_preserves_it_on_plain_load(self) -> None:
    for restore_cmd_factory in (
      lambda ckpt, cfg: commands.CreateModelFromState(
        request_id="restore", model_id="run-b", state_path=ckpt, fine_tuning_type="full", full_config=cfg
      ),
      lambda ckpt, cfg: commands.LoadWeights(request_id="restore", model_id="run-b", state_path=ckpt, full_config=cfg),
    ):
      with self.subTest(cmd=restore_cmd_factory.__name__), tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = os.path.join(tmp, "ckpt")
        seed_worker = tiny_worker()
        seed_worker.cpu_offload = False
        seed_worker.set_weight_sync_strategy("full")
        seed_worker.prepare_model_for_training()
        seed_worker.save_state("run-a", ckpt_dir)

        store = PerModelStore()
        resolved_cfg = FFTConfig(cpu_offload=False, weight_sync_strategy="full")
        save_dir = os.path.join(tmp, "saved")
        steps = [
          restore_cmd_factory(ckpt_dir, resolved_cfg),
          commands.SaveState(request_id="save-1", model_id="run-b", state_path=save_dir),
          commands.LoadWeights(request_id="reload", model_id="run-b", state_path=ckpt_dir),
          commands.SaveState(request_id="save-2", model_id="run-b", state_path=os.path.join(tmp, "saved-2")),
        ]
        for step in steps:
          await store.put_request(commands.wire(step))

        worker = trp.FFTTrainingWorker()
        worker.device = torch.device("cpu")
        self.assertTrue(worker.cpu_offload)
        with (
          patch.dict(os.environ, {"REDIS_URL": "redis://test", "OPEN_RL_TMP_DIR": tmp, "OPEN_RL_TIME_SLICING": "off"}),
          patch("training.fft_trainer_worker.AutoTokenizer.from_pretrained", return_value=None),
          patch.object(trp, "time_slicer_client_from_env", side_effect=AssertionError("an exclusive trainer must not reach the slicer")),
        ):
          processor = asyncio.create_task(trp.run_training_requests_processor(worker, "run-b", store=store))
          try:
            results = {step.request_id: await store.get_result(step.request_id, timeout=60) for step in steps}
          finally:
            processor.cancel()

        for request_id, result in results.items():
          self.assertIsNotNone(result, request_id)
          self.assertNotEqual(result.get("type"), "RequestFailedResponse", f"{request_id}: {result}")
        self.assertFalse(worker.cpu_offload)
        self.assertEqual(worker.weight_sync_cfg.strategy, "full")
        self.assertTrue(os.listdir(save_dir))

  def test_failed_restore_preserves_existing_worker_state(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      ckpt_dir = os.path.join(tmp, "ckpt")
      os.makedirs(ckpt_dir)
      with open(os.path.join(ckpt_dir, "metadata.json"), "w") as f:
        f.write('{"base_model": "other-model"}')

      worker = tiny_worker()
      worker.cpu_offload = True
      worker.set_weight_sync_strategy("delta")
      original_model = worker.model
      original_tokenizer = object()
      worker.tokenizer = original_tokenizer

      with (
        patch("training.fft_trainer_worker.AutoTokenizer.from_pretrained", return_value=object()),
        patch.object(worker, "_load_causal_lm", side_effect=RuntimeError("corrupt checkpoint")),
        self.assertRaisesRegex(RuntimeError, "corrupt checkpoint"),
      ):
        worker.load_from_state("run-b", ckpt_dir, config=FFTConfig(cpu_offload=False, weight_sync_strategy="full"))

      self.assertTrue(worker.cpu_offload)
      self.assertEqual(worker.weight_sync_cfg.strategy, "delta")
      self.assertEqual(worker.base_model_name, "tiny")
      self.assertIs(worker.tokenizer, original_tokenizer)
      self.assertIs(worker.model, original_model)

      with self.assertRaisesRegex(ValueError, "Invalid weight_sync_strategy"):
        worker.load_from_state("run-b", ckpt_dir, config=FFTConfig(cpu_offload=False, weight_sync_strategy="bogus"))

      self.assertTrue(worker.cpu_offload)
      self.assertEqual(worker.weight_sync_cfg.strategy, "delta")


if __name__ == "__main__":
  unittest.main()
