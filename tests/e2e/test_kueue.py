"""Opt-in E2E test for multi-team Kueue Cohort borrowing, gang gating, preemption, and resume.

Expects a cluster configured per docs/setup/kueue.md (with `<prefix>team-a`, `<prefix>team-b`,
and `<prefix>openrl-cq` in the same Cohort, and `OPEN_RL_KUEUE_QUEUE=<prefix>openrl-lq`).
Skips automatically if Kueue or the configured ClusterQueues are absent.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Any, cast

import pytest

from tests.e2e.helpers import base_url, model_name, tinker, types

pytestmark = [pytest.mark.e2e, pytest.mark.kueue]

CTX = os.getenv("KUEUE_CONTEXT", "")
NS = os.getenv("KUEUE_NAMESPACE", "openrl-system")
PREFIX = os.getenv("KUEUE_PREFIX", "")
GPU_MODE = os.getenv("KUEUE_GPU_MODE", "dra")
RL_META = {"openrl.exclusive": True, "openrl.recipe": "rl"}


def kctl(*args: str, stdin: str | None = None, check: bool = True) -> str:
  cmd = ["kubectl", *([f"--context={CTX}"] if CTX else []), *args]
  res = subprocess.run(cmd, input=stdin, text=True, capture_output=True)
  if check and res.returncode != 0:
    raise RuntimeError(f"{' '.join(cmd)} failed:\n{res.stderr}")
  return res.stdout


def kctl_json(*args: str) -> Any:
  return json.loads(kctl(*args, "-o", "json"))


def cq_usage(name: str) -> dict[str, int]:
  st = kctl_json("get", "clusterqueue", name).get("status", {})
  total = borrowed = 0
  for fl in st.get("flavorsReservation", []):
    for r in fl.get("resources", []):
      if r.get("name") == "nvidia.com/gpu":
        total, borrowed = int(r.get("total", "0")), int(r.get("borrowed", "0"))
  return {"pending": st.get("pendingWorkloads", 0), "gpu_total": total, "gpu_borrowed": borrowed}


def cq_nominal_gpus(name: str) -> int:
  spec = kctl_json("get", "clusterqueue", name).get("spec", {})
  for rg in spec.get("resourceGroups", []):
    for fl in rg.get("flavors", []):
      for r in fl.get("resources", []):
        if r.get("name") == "nvidia.com/gpu":
          return int(r.get("nominalQuota", "0"))
  return 0


def wait_for(desc: str, pred, timeout: float = 180.0) -> Any:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if res := pred():
      return res
    time.sleep(2.0)
  raise TimeoutError(f"Timed out waiting for {desc}")


def submit_team_job(ns: str, name: str, gpus: int) -> None:
  if GPU_MODE == "device-plugin":
    pod_extra, container_gpu = "", 'limits: { nvidia.com/gpu: "1" }'
  else:
    pod_extra = (
      "      tolerations:\n"
      "        - { key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }\n"
      "      resourceClaims:\n"
      "        - { name: gpu, resourceClaimTemplateName: single-gpu }\n"
    )
    container_gpu = "claims: [{ name: gpu }]"
  manifest = (
    f"apiVersion: batch/v1\nkind: Job\n"
    f"metadata:\n  name: {name}\n  namespace: {ns}\n"
    f"  labels:\n    kueue.x-k8s.io/queue-name: {ns}-lq\n"
    f"spec:\n  parallelism: {gpus}\n  completions: {gpus}\n"
    f"  template:\n    spec:\n      restartPolicy: Never\n{pod_extra}"
    f"      containers:\n        - name: gpu-worker\n          image: busybox:1.36\n"
    f'          command: ["sh", "-c", "sleep 1800"]\n'
    f'          resources:\n            requests: {{ cpu: "100m", memory: "128Mi" }}\n            {container_gpu}\n'
  )
  kctl("apply", "-f", "-", stdin=manifest)


def make_datum(tok: Any) -> Any:
  prompt = tok.encode("Question: What is 7 + 5?\nAnswer:", add_special_tokens=True)
  answer = tok.encode(" 12", add_special_tokens=False)
  ids = prompt + answer
  weights = [0.0] * len(prompt) + [1.0] * len(answer)
  return types.Datum(model_input=types.ModelInput.from_ints(ids[:-1]), loss_fn_inputs=cast(Any, {"target_tokens": ids[1:], "weights": weights[1:]}))


def test_kueue_cohort_borrow_preempt_and_resume() -> None:
  assert tinker is not None, "Run via `./tests/e2e/run.sh test -- tests/e2e/test_kueue.py`"
  team_a, team_b, openrl_cq = f"{PREFIX}team-a", f"{PREFIX}team-b", f"{PREFIX}openrl-cq"
  cqs = (f"{team_a}-cq", f"{team_b}-cq", openrl_cq)
  for cq in cqs:
    if not kctl("get", "clusterqueue", cq, check=False).strip():
      pytest.skip(f"ClusterQueue {cq} not found; configure Kueue per docs/setup/kueue.md")
  a_gpus, b_gpus = cq_nominal_gpus(f"{team_a}-cq"), cq_nominal_gpus(f"{team_b}-cq")
  if a_gpus < 2 or b_gpus < 1:
    pytest.skip(f"Need >=2 GPUs on {team_a}-cq and >=1 on {team_b}-cq (got {a_gpus}, {b_gpus})")

  def orw_pods() -> list[dict[str, Any]]:
    return [p for p in kctl_json("get", "pods", "-n", NS)["items"] if p["metadata"]["name"].startswith("orw-")]

  def cleanup() -> None:
    for ns in (team_a, team_b):
      kctl("delete", "jobs", "-n", ns, "--all", "--ignore-not-found=true", "--wait=false", check=False)
    kctl("delete", "workloads.openrl.io", "-n", NS, "--all", "--ignore-not-found=true", "--wait=false", check=False)
    wait_for("queues and worker pods idle", lambda: not orw_pods() and all(cq_usage(q)["gpu_total"] == 0 for q in cqs), timeout=120)

  cleanup()
  sc = tinker.ServiceClient(base_url=base_url(), api_key=os.getenv("TINKER_API_KEY", "tml-dummy-key"))
  try:
    # 1. Leave 1 GPU free; a 2-GPU exclusive RL PodGroup must stay SchedulingGated with 0 borrowed.
    submit_team_job(team_a, "team-a-train", a_gpus)
    if b_gpus > 1:
      submit_team_job(team_b, "team-b-eval", b_gpus - 1)
    wait_for(
      "team jobs running with 1 GPU free",
      lambda: cq_usage(f"{team_a}-cq")["gpu_total"] == a_gpus and cq_usage(f"{team_b}-cq")["gpu_total"] == b_gpus - 1,
    )
    tc_fut = sc.create_lora_training_client(base_model=model_name(), rank=16, user_metadata=cast(Any, RL_META))
    wait_for("2-GPU RL gang SchedulingGated", lambda: len(orw_pods()) >= 2 and all(p["spec"].get("schedulingGates") for p in orw_pods()), timeout=90)
    assert cq_usage(openrl_cq)["gpu_total"] == 0 and cq_usage(openrl_cq)["pending"] == 1

    # 2. Free team-a; OpenRL borrows 2 GPUs atomically, trains, samples, and saves state.
    kctl("delete", "job", "team-a-train", "-n", team_a, "--wait=true")
    wait_for("OpenRL borrowed 2 GPUs", lambda: cq_usage(openrl_cq)["gpu_total"] == 2 and cq_usage(openrl_cq)["gpu_borrowed"] == 2)
    tc = tc_fut.result()
    tok = tc.get_tokenizer()
    datum = make_datum(tok)
    loss1 = tc.forward_backward([datum], "cross_entropy").result().metrics["loss:mean"]
    tc.optim_step(types.AdamParams(learning_rate=1e-4)).result()
    sampler = tc.save_weights_and_get_sampling_client().result()
    prompt = types.ModelInput.from_ints(tok.encode("Question: What is 7 + 5?\nAnswer:", add_special_tokens=True))
    assert sampler.sample(prompt=prompt, num_samples=1, sampling_params=types.SamplingParams(max_tokens=8, temperature=0.0)).result().sequences
    ckpt = tc.save_state(name="kueue-preempt-ckpt").result().path

    # 3. Reclaim all nominal GPUs; OpenRL fails fast with RequestFailedError and 0 respawned pods.
    submit_team_job(team_a, "team-a-reclaim", a_gpus)
    submit_team_job(team_b, "team-b-reclaim", 1)
    caught: list[BaseException] = []

    def poll_until_preempted() -> None:
      for _ in range(30):
        try:
          tc.forward_backward([datum], "cross_entropy").result()
          time.sleep(1.0)
        except BaseException as exc:
          caught.append(exc)
          return

    th = threading.Thread(target=poll_until_preempted, daemon=True)
    th.start()
    th.join(timeout=60)
    assert caught and isinstance(caught[0], tinker.RequestFailedError), f"Expected RequestFailedError, got {caught!r}"
    wait_for("teams reclaimed all GPUs", lambda: cq_usage(f"{team_a}-cq")["gpu_total"] == a_gpus and cq_usage(openrl_cq)["gpu_total"] == 0)
    time.sleep(5)
    assert not orw_pods(), f"Preempted OpenRL gang respawned pods: {[p['metadata']['name'] for p in orw_pods()]}"

    # 4. Free team-a again; resume weights + optimizer state on a fresh PodGroup.
    kctl("delete", "job", "team-a-reclaim", "-n", team_a, "--wait=true")
    resumed = sc.create_training_client_from_state_with_optimizer(ckpt, user_metadata=cast(Any, RL_META)).result()
    loss2 = resumed.forward_backward([datum], "cross_entropy").result().metrics["loss:mean"]
    resumed.optim_step(types.AdamParams(learning_rate=1e-4)).result()
    assert loss2 < loss1, f"Expected resumed loss ({loss2}) < initial loss ({loss1})"
    sc.close("success").result()
  finally:
    cleanup()
