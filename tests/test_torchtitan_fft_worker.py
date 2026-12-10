"""CPU unit tests for the TorchTitan FFT worker helpers, checkpoint export, and worker routing."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import load_file

from server.model_metadata import WeightSyncConfig
from server.training_requests_processor import build_worker
from training.torchtitan_fft_worker import (
  METADATA_PATTERNS,
  WEIGHT_PATTERNS,
  RowAttention,
  TorchTitanFFTTrainingWorker,
  qwen3_flavor,
  split_fused_qkv,
)


class TorchTitanFFTWorkerTest(unittest.TestCase):
  def test_row_attention_enforces_causal_and_sequence_boundaries(self) -> None:
    torch.manual_seed(0)
    attn = RowAttention()
    # Two packed sequences of length 3 each, 2 Q heads, 1 KV head, head_dim 4.
    positions = torch.tensor([0, 1, 2, 0, 1, 2])
    q = torch.randn(6, 2, 4)
    k = torch.randn(6, 1, 4)
    v = torch.randn(6, 1, 4)

    packed = attn(q, k, v, positions=positions)
    seq0 = attn(q[:3], k[:3], v[:3], positions=positions[:3])
    seq1 = attn(q[3:], k[3:], v[3:], positions=positions[3:])

    torch.testing.assert_close(packed[:3], seq0)
    torch.testing.assert_close(packed[3:], seq1)

  def test_split_fused_qkv_matches_interleaved_kv_group_layout(self) -> None:
    # n_heads=4, n_kv_heads=2 -> heads_per_kv=2, r_dim=4; head_dim=3, hidden=5.
    wq = torch.arange(4 * 3 * 5, dtype=torch.float32).reshape(4 * 3, 5)
    wk = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2 * 3, 5) + 1000
    wv = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2 * 3, 5) + 2000
    # Pack in torchtitan's FusedQKVLinear layout: [n_kv, heads_per_kv + 2, head_dim, hidden].
    fused = torch.cat(
      [wq.reshape(2, 2, 3, 5), wk.reshape(2, 1, 3, 5), wv.reshape(2, 1, 3, 5)],
      dim=1,
    ).reshape(-1, 5)

    split = split_fused_qkv(
      {"layers.0.attention.qkv_linear.wqkv.weight": fused, "norm.weight": torch.ones(5)},
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=3,
    )
    self.assertNotIn("layers.0.attention.qkv_linear.wqkv.weight", split)
    torch.testing.assert_close(split["layers.0.attention.qkv_linear.wq.weight"], wq)
    torch.testing.assert_close(split["layers.0.attention.qkv_linear.wk.weight"], wk)
    torch.testing.assert_close(split["layers.0.attention.qkv_linear.wv.weight"], wv)
    torch.testing.assert_close(split["norm.weight"], torch.ones(5))

  def test_qwen3_flavor_matches_dense_sizes_and_rejects_others(self) -> None:
    self.assertEqual(qwen3_flavor(SimpleNamespace(model_type="qwen3", hidden_size=4096, num_hidden_layers=36), "Qwen/Qwen3-8B"), "8B")
    self.assertEqual(qwen3_flavor(SimpleNamespace(model_type="qwen3", hidden_size=5120, num_hidden_layers=64), "Qwen/Qwen3-32B"), "32B")
    with self.assertRaisesRegex(ValueError, "dense Qwen3"):
      qwen3_flavor(SimpleNamespace(model_type="llama", hidden_size=4096, num_hidden_layers=36), "meta/Llama")
    with self.assertRaisesRegex(ValueError, "dense Qwen3"):
      qwen3_flavor(SimpleNamespace(model_type="qwen3", hidden_size=9999, num_hidden_layers=12), "Qwen/Unknown")

  def test_tie_head_links_embedding_to_lm_head_parameter(self) -> None:
    worker = TorchTitanFFTTrainingWorker.__new__(TorchTitanFFTTrainingWorker)
    tied_model = SimpleNamespace(
      enable_weight_tying=True,
      tok_embeddings=SimpleNamespace(_parameters={"weight": torch.zeros(4, 2)}),
      lm_head=SimpleNamespace(_parameters={"weight": torch.ones(4, 2)}),
    )
    worker.tie_head(tied_model)  # type: ignore[arg-type]
    self.assertIs(tied_model.tok_embeddings._parameters["weight"], tied_model.lm_head._parameters["weight"])

    untied_model = SimpleNamespace(
      enable_weight_tying=False,
      tok_embeddings=SimpleNamespace(_parameters={"weight": torch.zeros(4, 2)}),
      lm_head=SimpleNamespace(_parameters={"weight": torch.ones(4, 2)}),
    )
    worker.tie_head(untied_model)  # type: ignore[arg-type]
    self.assertIsNot(untied_model.tok_embeddings._parameters["weight"], untied_model.lm_head._parameters["weight"])

  def test_check_full_weight_sync_rejects_delta(self) -> None:
    worker = TorchTitanFFTTrainingWorker.__new__(TorchTitanFFTTrainingWorker)
    worker.weight_sync_cfg = WeightSyncConfig(strategy="delta")
    with self.assertRaisesRegex(ValueError, "weight_sync=full"):
      worker.check_full_weight_sync()
    worker.weight_sync_cfg = WeightSyncConfig(strategy="full")
    worker.check_full_weight_sync()

  def test_write_hf_checkpoint_splits_qkv_and_handles_tied_head(self) -> None:
    worker = TorchTitanFFTTrainingWorker.__new__(TorchTitanFFTTrainingWorker)
    worker.base_model_name = "Qwen/Qwen3-0.6B"
    worker.hf_config = SimpleNamespace(
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=2,
      tie_word_embeddings=True,
      save_pretrained=MagicMock(),
    )
    worker.generation_config = None
    worker.tokenizer = None
    worker.adapter = SimpleNamespace(
      to_hf=lambda sd: {
        "model.layers.0.self_attn.q_proj.weight": sd["layers.0.attention.qkv_linear.wq.weight"],
        "model.layers.0.self_attn.k_proj.weight": sd["layers.0.attention.qkv_linear.wk.weight"],
        "model.layers.0.self_attn.v_proj.weight": sd["layers.0.attention.qkv_linear.wv.weight"],
        "lm_head.weight": sd["lm_head.weight"],
      }
    )

    fused = torch.randn(2 * 4 * 2, 4)
    head = torch.randn(10, 4)
    with tempfile.TemporaryDirectory() as tmpdir:
      worker.write_hf_checkpoint(
        "job-1",
        tmpdir,
        "sampler",
        {"layers.0.attention.qkv_linear.wqkv.weight": fused, "lm_head.weight": head},
      )
      saved = load_file(os.path.join(tmpdir, "model.safetensors"))
      self.assertIn("model.embed_tokens.weight", saved)
      self.assertNotIn("lm_head.weight", saved)
      torch.testing.assert_close(saved["model.embed_tokens.weight"], head)
      self.assertEqual(tuple(saved["model.layers.0.self_attn.q_proj.weight"].shape), (8, 4))
      self.assertEqual(tuple(saved["model.layers.0.self_attn.k_proj.weight"].shape), (4, 4))
      self.assertEqual(tuple(saved["model.layers.0.self_attn.v_proj.weight"].shape), (4, 4))
      with open(os.path.join(tmpdir, "metadata.json")) as f:
        meta = json.load(f)
      self.assertEqual(meta["model_id"], "job-1")
      self.assertEqual(meta["kind"], "sampler")

  def test_snapshot_downloads_on_primary_and_broadcasts_folder(self) -> None:
    worker = TorchTitanFFTTrainingWorker.__new__(TorchTitanFFTTrainingWorker)
    events: list[str] = []

    def fake_download(name: str, allow_patterns: list[str]) -> str:
      events.append(f"download:{name}:{allow_patterns}")
      return "/cache/model"

    def fake_broadcast(value: object) -> object:
      events.append("broadcast")
      return value

    with (
      patch("training.torchtitan_fft_worker.is_primary", return_value=True),
      patch("training.torchtitan_fft_worker.snapshot_download", side_effect=fake_download),
      patch("training.torchtitan_fft_worker.broadcast_object", side_effect=fake_broadcast),
    ):
      self.assertEqual(worker.snapshot("Qwen/Qwen3-8B"), "/cache/model")
    self.assertEqual(events, [f"download:Qwen/Qwen3-8B:{WEIGHT_PATTERNS}", "broadcast"])

    events.clear()
    with (
      patch("training.torchtitan_fft_worker.is_primary", return_value=False),
      patch("training.torchtitan_fft_worker.snapshot_download", side_effect=fake_download) as download_mock,
      patch("training.torchtitan_fft_worker.broadcast_object", return_value=("/cache/model", None)),
    ):
      self.assertEqual(worker.snapshot("Qwen/Qwen3-8B"), "/cache/model")
      download_mock.assert_not_called()

    with (
      tempfile.TemporaryDirectory() as tmpdir,
      patch("training.torchtitan_fft_worker.snapshot_download") as download_mock,
      patch("training.torchtitan_fft_worker.broadcast_object") as broadcast_mock,
    ):
      self.assertEqual(worker.snapshot(tmpdir), tmpdir)
      download_mock.assert_not_called()
      broadcast_mock.assert_not_called()

  def test_snapshot_propagates_primary_download_error_without_non_primary_fallback(self) -> None:
    worker = TorchTitanFFTTrainingWorker.__new__(TorchTitanFFTTrainingWorker)
    with (
      patch("training.torchtitan_fft_worker.is_primary", return_value=True),
      patch("training.torchtitan_fft_worker.snapshot_download", side_effect=OSError("hub unreachable")),
      patch("training.torchtitan_fft_worker.broadcast_object", side_effect=lambda v: v),
      self.assertRaisesRegex(OSError, "hub unreachable"),
    ):
      worker.snapshot("Qwen/Qwen3-8B")

    with (
      patch("training.torchtitan_fft_worker.is_primary", return_value=False),
      patch("training.torchtitan_fft_worker.snapshot_download") as download_mock,
      patch("training.torchtitan_fft_worker.broadcast_object", return_value=(None, "OSError: hub unreachable")),
    ):
      with self.assertRaisesRegex(RuntimeError, "Primary rank failed to download Qwen/Qwen3-8B: OSError: hub unreachable"):
        worker.snapshot("Qwen/Qwen3-8B")
      download_mock.assert_not_called()

  def test_load_base_model_snapshots_metadata_before_tokenizer_and_model(self) -> None:
    worker = TorchTitanFFTTrainingWorker.__new__(TorchTitanFFTTrainingWorker)
    worker.model = None
    worker.base_model_name = None
    worker.device = torch.device("cpu")
    worker.weight_sync_cfg = WeightSyncConfig(strategy="full")
    events: list[tuple[str, object]] = []
    sentinel_tok = object()
    sentinel_model = object()

    def fake_snapshot(name: str, allow_patterns: list[str] | None = None) -> str:
      events.append(("snapshot", (name, allow_patterns)))
      return "/cache/qwen3-meta"

    def fake_tokenizer(path: str) -> object:
      events.append(("tokenizer", path))
      return sentinel_tok

    def fake_load_causal_lm(path: str, metadata_folder: str | None = None) -> object:
      events.append(("load_causal_lm", (path, metadata_folder)))
      return sentinel_model

    with (
      patch.object(worker, "snapshot", side_effect=fake_snapshot),
      patch("training.torchtitan_fft_worker.AutoTokenizer.from_pretrained", side_effect=fake_tokenizer),
      patch.object(worker, "_load_causal_lm", side_effect=fake_load_causal_lm),
    ):
      worker.load_base_model("Qwen/Qwen3-8B")

    self.assertEqual(worker.base_model_name, "Qwen/Qwen3-8B")
    self.assertIs(worker.tokenizer, sentinel_tok)
    self.assertIs(worker.model, sentinel_model)
    self.assertEqual(
      events,
      [
        ("snapshot", ("Qwen/Qwen3-8B", METADATA_PATTERNS)),
        ("tokenizer", "/cache/qwen3-meta"),
        ("load_causal_lm", ("Qwen/Qwen3-8B", "/cache/qwen3-meta")),
      ],
    )

  def test_load_causal_lm_reads_configs_from_snapshot_and_validates_before_weights(self) -> None:
    worker = TorchTitanFFTTrainingWorker.__new__(TorchTitanFFTTrainingWorker)
    worker.weight_sync_cfg = WeightSyncConfig(strategy="full")
    fake_torchtitan = {
      "torchtitan": MagicMock(),
      "torchtitan.components": MagicMock(),
      "torchtitan.components.checkpointer": MagicMock(),
      "torchtitan.distributed": MagicMock(),
      "torchtitan.distributed.activation_checkpoint": MagicMock(),
      "torchtitan.experiments": MagicMock(),
      "torchtitan.experiments.tpu": MagicMock(),
      "torchtitan.experiments.tpu.kernels": MagicMock(),
      "torchtitan.experiments.tpu.kernels.splash_attention": MagicMock(),
      "torchtitan.experiments.tpu.qwen3": MagicMock(),
      "torchtitan.experiments.tpu.qwen3.infra": MagicMock(),
      "torchtitan.experiments.tpu.qwen3.infra.parallelize": MagicMock(),
      "torchtitan.models": MagicMock(),
      "torchtitan.models.qwen3": MagicMock(),
      "torchtitan.tools": MagicMock(),
      "torchtitan.tools.utils": MagicMock(),
    }
    unsupported_cfg = SimpleNamespace(model_type="llama", hidden_size=4096, num_hidden_layers=36)
    with (
      patch.dict("sys.modules", fake_torchtitan),
      patch.object(worker, "snapshot", return_value="/cache/llama-meta") as snapshot_mock,
      patch("training.torchtitan_fft_worker.AutoConfig.from_pretrained", return_value=unsupported_cfg) as config_mock,
      patch("training.torchtitan_fft_worker.GenerationConfig.from_pretrained", side_effect=OSError("missing")) as gen_mock,
      self.assertRaisesRegex(ValueError, "dense Qwen3"),
    ):
      worker._load_causal_lm("meta/Llama-3-8B")
    snapshot_mock.assert_called_once_with("meta/Llama-3-8B", allow_patterns=METADATA_PATTERNS)
    config_mock.assert_called_once_with("/cache/llama-meta")
    gen_mock.assert_called_once_with("/cache/llama-meta")

  def test_build_worker_routes_torchtitan_and_rejects_lora(self) -> None:
    sentinel = object()
    with (
      patch.dict(os.environ, {"OPEN_RL_TRAINER_BACKEND": "torchtitan"}),
      patch("training.torchtitan_fft_worker.TorchTitanFFTTrainingWorker", return_value=sentinel),
    ):
      self.assertIs(build_worker(is_lora=False), sentinel)
      with self.assertRaisesRegex(ValueError, "full fine-tuning only"):
        build_worker(is_lora=True)


if __name__ == "__main__":
  unittest.main()
