"""What differs between GPU and TPU workers.

A client names the accelerator a model's trainer and sampler run on with the
openrl.trainer_accel_prefs and openrl.sampler_accel_prefs settings. Each takes
one accelerator and defaults to gpu. Both are fixed at creation and stored on
the model's metadata record.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from training.types import FineTuningType

Accelerator = Literal["gpu", "tpu"]


# Kubernetes' IsQualifiedName with a required domain, as the scheduler checks it.
DNS_LABEL = r"[a-z0-9]([-a-z0-9]*[a-z0-9])?"
QUALIFIED_NAME = re.compile(rf"(?=[^/]{{1,253}}/){DNS_LABEL}(\.{DNS_LABEL})*/(?=.{{1,63}}$)[A-Za-z0-9]([-\w.]*[A-Za-z0-9])?", re.ASCII)


def gpu_plugin_resource() -> str:
  """Return the configured GPU device-plugin resource, or '' when using DRA."""
  allocator = os.getenv("OPEN_RL_GPU_ALLOCATOR", "dra").strip().lower() or "dra"
  resource = os.getenv("OPEN_RL_GPU_RESOURCE", "").strip()
  if allocator == "dra":
    if resource:
      raise ValueError("OPEN_RL_GPU_RESOURCE requires OPEN_RL_GPU_ALLOCATOR=device-plugin")
    return ""
  if allocator != "device-plugin":
    raise ValueError(f"OPEN_RL_GPU_ALLOCATOR must be 'dra' or 'device-plugin', got {allocator!r}")
  resource = resource or "nvidia.com/gpu"
  domain = resource.partition("/")[0]
  if (
    not QUALIFIED_NAME.fullmatch(resource)
    or resource.startswith("requests.")
    or domain in ("kubernetes.io", "k8s.io")
    or domain.endswith((".kubernetes.io", ".k8s.io"))
  ):
    raise ValueError(f"invalid OPEN_RL_GPU_RESOURCE {resource!r}")
  return resource


def parse_accelerator(value: Any) -> Any:
  """Case and surrounding whitespace do not matter in a tag or user_metadata value."""
  return value.strip().lower() if isinstance(value, str) else value


def check_supported(
  fine_tuning_type: FineTuningType,
  trainer_backend: str,
  trainer: Accelerator,
  sampler: Accelerator,
  exclusive: bool,
  trainer_device_count: int = 1,
  sampler_device_count: int = 1,
) -> None:
  """Refuse a model whose workers could land where they cannot run."""
  # Time slicing parks FFT workers with vLLM sleep mode and CPU offload, which TPU workers lack.
  # Multi-device workers are always exclusive and never time-sliced.
  if fine_tuning_type == "full" and not exclusive and trainer_device_count == 1 and sampler_device_count == 1 and "tpu" in (trainer, sampler):
    raise ValueError("Full fine-tuning on TPU needs openrl.exclusive=true")
  # A job's own trainer image may run on TPU if it carries torch_tpu.
  if trainer_backend == "automodel" and trainer == "tpu":
    raise ValueError("openrl.trainer_backend=automodel needs a GPU trainer")
  # torchtitan's TPU stack shards full fine-tuning over the chips of a node.
  if trainer_backend == "torchtitan" and not (trainer == "tpu" and trainer_device_count > 1):
    raise ValueError("openrl.trainer_backend=torchtitan needs a TPU trainer with openrl.trainer_device_count above 1")
  # vllm-torchtpu does not yet serve LoRA across tensor-parallel ranks (vllm-project/vllm-torchtpu#3605).
  if fine_tuning_type == "lora" and sampler == "tpu" and sampler_device_count > 1:
    raise ValueError("openrl.sampler_device_count above 1 on TPU supports full fine-tuning only")


@dataclass(frozen=True)
class PodSpec:
  """What a scheduler-mode worker pod needs for its accelerator."""

  image_env: str
  default_image: str
  toleration_key: str
  workload_type: str | None  # None leaves the Workload CRD's default, GPU
  env_configmap_env: str  # names an optional ConfigMap of worker env vars
  env: dict[str, str] = field(default_factory=dict)
  volumes: list[dict[str, Any]] = field(default_factory=list)
  volume_mounts: list[dict[str, Any]] = field(default_factory=list)


def pod_spec(accelerator: Accelerator, role: str) -> PodSpec:
  if accelerator == "gpu":
    # GKE taints every NVIDIA pool nvidia.com/gpu, including ones that advertise another nvidia.com resource such as a MIG slice.
    resource = gpu_plugin_resource()
    toleration_key = resource if resource and not resource.startswith("nvidia.com/") else "nvidia.com/gpu"
    return PodSpec("OPEN_RL_WORKER_IMAGE", "ghcr.io/openrl-dev/openrl/server:latest", toleration_key, None, "OPEN_RL_GPU_WORKER_ENV_CONFIGMAP")
  # GKE taints TPU nodes with google.com/tpu. Both roles outgrow a container's 64 MB /dev/shm: torch_tpu writes a
  # copy of every compiled program there (its tier-2 cache, always on with the tier-3 cache), and vLLM on TPU uses
  # it for its own shared memory too. Leave sizeLimit unset (matching multi-GPU dshm) so tmpfs scales with the
  # whole-node pod's memory cgroup instead of hitting a fixed 4 GiB ceiling on large multi-chip models.
  shm = [{"name": "dshm", "emptyDir": {"medium": "Memory"}}]
  shm_mounts = [{"name": "dshm", "mountPath": "/dev/shm"}]
  # OPEN_RL_DEVICE stays on the pod spec so custom user trainer images also
  # pick TPU; TORCH_TPU_DEFER_AND_FUSE defaults in Dockerfile.tpu so the
  # worker ConfigMap (envFrom) can override it.
  if role == "trainer":
    return PodSpec(
      "OPEN_RL_TPU_TRAINER_IMAGE",
      "ghcr.io/openrl-dev/openrl/tpu-trainer:latest",
      "google.com/tpu",
      "TPU",
      "OPEN_RL_TPU_WORKER_ENV_CONFIGMAP",
      env={"OPEN_RL_DEVICE": "tpu"},
      volumes=shm,
      volume_mounts=shm_mounts,
    )
  return PodSpec(
    "OPEN_RL_TPU_SAMPLER_IMAGE",
    "ghcr.io/openrl-dev/openrl/tpu-sampler:latest",
    "google.com/tpu",
    "TPU",
    "OPEN_RL_TPU_WORKER_ENV_CONFIGMAP",
    volumes=shm,
    volume_mounts=shm_mounts,
  )
