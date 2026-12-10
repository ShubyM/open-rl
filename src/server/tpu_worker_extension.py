"""Weight updates for the TPU platform's worker, mixed in through vLLM's worker_extension_cls.

The TPU worker has none of the GPU worker's weight-transfer methods. These
mirror vLLM's GPU worker for one model with no draft model.
"""

import logging
import os
from typing import Any

from vllm.config import set_current_vllm_config
from vllm.distributed.weight_transfer.base import WeightTransferEngine
from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

from server.tpu_weights import FLIPPED_ATTR, check_fp8_matches_sampler_dtype, flipped_modules

logger = logging.getLogger(__name__)


class TPUWeightTransferExtension:
  _open_rl_transfer_engine: WeightTransferEngine | None = None
  _weight_update_active: bool = False

  def _open_rl_engine(self) -> WeightTransferEngine:
    # Created on first use: the TPU worker builds no engine at load time and keeps no self.device.
    if self._open_rl_transfer_engine is None:
      config = self.vllm_config.weight_transfer_config
      if config is None:
        raise RuntimeError("Weight transfer not configured. Please set weight_transfer_config to enable weight transfer.")
      model = self.model_runner.get_model()
      # A full reload relies on the platform marking its transposed layers; no marks means the flag was renamed.
      flipped = flipped_modules(model)
      if not flipped:
        raise RuntimeError(f"The TPU platform marked no layers with {FLIPPED_ATTR}, so a full reload would serve untransposed weights")
      # The platform quantizes at load time and falls back to BF16 without an error, so the weights say what this sampler runs.
      quantized = check_fp8_matches_sampler_dtype(model, os.getenv("OPEN_RL_SAMPLER_DTYPE"))
      logger.info("TPU sampler weights: %d transposed linear layers, %d of them FP8", len(flipped), quantized)
      device = next(model.parameters()).device
      self._open_rl_transfer_engine = WeightTransferEngineFactory.create_engine(config, self.vllm_config, device, model)
    return self._open_rl_transfer_engine

  def start_weight_update(self) -> None:
    if self._weight_update_active:
      raise RuntimeError("start_weight_update called while a weight update is already active.")
    with set_current_vllm_config(self.vllm_config):
      self._open_rl_engine().start_weight_update()
      self._weight_update_active = True

  def update_weights(self, update_info: dict[str, Any]) -> None:
    if not self._weight_update_active:
      raise RuntimeError("update_weights called without a matching start_weight_update.")
    try:
      with set_current_vllm_config(self.vllm_config):
        self._open_rl_engine().update_weights(update_info)
    except BaseException:
      self._weight_update_active = False
      raise

  def finish_weight_update(self) -> None:
    if not self._weight_update_active:
      raise RuntimeError("finish_weight_update called without a matching start_weight_update.")
    try:
      with set_current_vllm_config(self.vllm_config):
        self._open_rl_engine().finish_weight_update()
    finally:
      self._weight_update_active = False
