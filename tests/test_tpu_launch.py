"""Unit tests for the multi-chip TPU trainer launcher."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from training import tpu_launch


class TpuLaunchTest(unittest.TestCase):
  def test_slice_env_parses_exports_quotes_and_ignores_noise(self) -> None:
    output = "\n".join(
      [
        "# slice config",
        "export WORLD_SIZE=4",
        'TORCH_TPU_TOPOLOGY="2x2"',
        "export MASTER_ADDR='10.0.0.1'",
        "not an assignment",
        "123INVALID=foo",
      ]
    )
    self.assertEqual(
      tpu_launch.slice_env(output),
      {"WORLD_SIZE": "4", "TORCH_TPU_TOPOLOGY": "2x2", "MASTER_ADDR": "10.0.0.1"},
    )

  def test_check_world_requires_exact_match(self) -> None:
    self.assertEqual(tpu_launch.check_world({"WORLD_SIZE": "4"}, 4), 4)
    with self.assertRaisesRegex(RuntimeError, "printed no WORLD_SIZE"):
      tpu_launch.check_world({}, 4)
    with self.assertRaisesRegex(RuntimeError, "openrl.trainer_device_count=4.*8 TPU devices"):
      tpu_launch.check_world({"WORLD_SIZE": "8"}, 4)

  def test_main_execs_torchrun_with_discovered_env_and_args(self) -> None:
    fake_result = subprocess.CompletedProcess(
      args=[sys.executable, "-m", "torch.tpu.distributed"],
      returncode=0,
      stdout="export WORLD_SIZE=4\nexport TORCH_TPU_TOPOLOGY=2x2\nexport MASTER_PORT=29500\n",
    )
    with (
      patch.dict(os.environ, {"OPEN_RL_TRAINER_DEVICE_COUNT": "4", "KEEP": "1"}, clear=True),
      patch.object(sys, "argv", ["tpu_launch", "--model-id", "job-1"]),
      patch("subprocess.run", return_value=fake_result) as run_mock,
      patch("os.execvpe") as exec_mock,
    ):
      tpu_launch.main()

    run_mock.assert_called_once()
    exec_mock.assert_called_once()
    executable, command, env = exec_mock.call_args[0]
    self.assertEqual(executable, sys.executable)
    self.assertEqual(
      command,
      [sys.executable, "-u", "-m", "torch.distributed.run", "--nproc-per-node=4", "-m", "server.training_requests_processor", "--model-id", "job-1"],
    )
    self.assertEqual(env["WORLD_SIZE"], "4")
    self.assertEqual(env["TORCH_TPU_TOPOLOGY"], "2x2")
    self.assertEqual(env["MASTER_PORT"], "29500")
    self.assertEqual(env["KEEP"], "1")


if __name__ == "__main__":
  unittest.main()
