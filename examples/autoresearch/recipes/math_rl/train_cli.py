"""CLI wrapper around tinker_cookbook.recipes.math_rl.train that ensures Open-RL custom strategy headers are patched on startup."""

import asyncio

import chz
from tinker.types import LossFnType
from tinker_cookbook.recipes.math_rl.train import CLIConfig, cli_main


@chz.chz
class OpenRLCLIConfig(CLIConfig):
  # tinker-cookbook 0.7.1 defaults to stable_reinforce, which OpenRL's trainer does not implement.
  loss_fn: LossFnType = "importance_sampling"


if __name__ == "__main__":
  cli_config = chz.entrypoint(OpenRLCLIConfig)
  asyncio.run(cli_main(cli_config))
