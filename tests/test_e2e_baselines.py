import json
import math
import os
from pathlib import Path

import pytest

from tests.e2e.test_gsm8k import BASELINES_PATH, check_baseline

REQUIRED_NUMERIC = (
  "kl_v1_max",
  "kl_v2_max",
  "max_abs_diff",
  "eval_corr_start",
  "eval_corr_end",
  "eval_fmt_start",
  "eval_fmt_end",
  "warm_step_s",
  "warm_sync_s",
)


def test_checked_in_baselines_schema() -> None:
  data = json.loads(BASELINES_PATH.read_text())
  assert data, "baselines.json should contain at least one baseline"
  for key, entry in data.items():
    assert isinstance(entry.get("hardware"), str) and entry["hardware"], key
    for field in REQUIRED_NUMERIC:
      val = float(entry[field])
      assert math.isfinite(val) and val >= 0.0, f"{key}.{field}={val!r}"
    assert entry["eval_corr_end"] > entry["eval_corr_start"], key


def test_check_baseline_detects_kl_regression_and_skips_unknown() -> None:
  data = json.loads(BASELINES_PATH.read_text())
  key, base = next(iter(data.items()))
  measured = {k: float(base[k]) for k in REQUIRED_NUMERIC}

  note = check_baseline(key, measured)
  assert base["hardware"] in note
  assert check_baseline("lora/unknown/model/tpu/bfloat16->bfloat16", measured) == ""

  with pytest.raises(AssertionError, match="kl_v2 regressed"):
    check_baseline(key, {**measured, "kl_v2_max": 0.015})


def test_check_baseline_updates_file(tmp_path: Path) -> None:
  out = tmp_path / "baselines.json"
  prev_u, prev_h = os.environ.get("UPDATE_BASELINES"), os.environ.get("HARDWARE")
  os.environ["UPDATE_BASELINES"] = "1"
  os.environ["HARDWARE"] = "tpu-v6e-1x1"
  try:
    msg = check_baseline("lora/m/tpu/bfloat16->bfloat16", {"kl_v2_max": 0.00083, "warm_step_s": 12.2}, path=out)
  finally:
    os.environ.pop("UPDATE_BASELINES", None) if prev_u is None else os.environ.__setitem__("UPDATE_BASELINES", prev_u)
    os.environ.pop("HARDWARE", None) if prev_h is None else os.environ.__setitem__("HARDWARE", prev_h)

  assert "updated" in msg
  written = json.loads(out.read_text())
  assert written["lora/m/tpu/bfloat16->bfloat16"] == {"hardware": "tpu-v6e-1x1", "kl_v2_max": 0.00083, "warm_step_s": 12.2}
