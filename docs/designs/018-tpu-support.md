# TPU support

**Status:** Single-chip implemented, multi-chip FFT design added
**Author:** Hoda Mohammadi
**Last updated:** 2026-12-08

## 1. Summary

OpenRL runs its trainer and sampler workers on Cloud TPU nodes. On the training
side, OpenRL supports two backends on TorchTPU (Google's native PyTorch backend
for TPU): the PyTorch trainer (Hugging Face `transformers` and `peft`, for
single-chip LoRA and full fine-tuning) and the newly supported **TorchTitan
trainer backend** (`openrl.trainer_backend=torchtitan`, backed by
`google-pytorch/torchtitan`), which runs full fine-tuning sharded across the
chips of a TPU host and is positioned to become the primary TPU trainer once
TorchTitan adds LoRA support. On the sampling side, OpenRL runs its vLLM
sampler on `vllm-torchtpu`, on one chip or tensor-parallel across the chips of
one host (`openrl.sampler_device_count`). Both trainers and the sampler read
and write standard Hugging Face files (PEFT adapter directories for LoRA,
safetensors checkpoints for full fine-tuning), so no weight format is converted
at the sampler boundary.

A client asks for TPU with a preference on the model, and the API server and
the scheduler do the rest: the API server builds the worker from a TPU image
and the scheduler places it on a TPU node through GKE's TPU device plugin
rather than the TPU DRA driver (section 4 explains why).
GPU code paths are unchanged, and a cluster can hold GPU and TPU nodes under
one deployment.

What runs: shared and exclusive single-chip LoRA and exclusive single-chip full
fine-tuning on the PyTorch trainer, and single-host multi-chip exclusive full
fine-tuning on the TorchTitan trainer paired with a tensor-parallel vLLM
sampler. Multi-chip LoRA and multi-host training are out of scope for now
(section 10). See [OpenRL on GKE TPU nodes](../setup/tpu-on-gke.md) for the
setup on GKE.

## 2. Overview

```mermaid
flowchart LR
  Client["Client (Tinker SDK)<br/>asks for TPU"]
  subgraph CP["Control plane (CPU nodes)"]
    API["API server<br/>validates the request,<br/>picks the TPU images"]
    Sched["Scheduler<br/>sizes by TPU generation,<br/>requests a whole node"]
    Redis[(Redis)]
  end
  subgraph T["TPU node"]
    Trainer["Trainer<br/>PyTorch or TorchTitan<br/>on TorchTPU"]
  end
  subgraph S["TPU node"]
    Sampler["Sampler<br/>vLLM on TorchTPU<br/>adapters or full reload"]
  end
  FS[("Shared volume<br/>adapters, checkpoints, HF cache")]
  Client -->|HTTP| API
  API -->|Workload| Sched
  Sched -->|Pod| Trainer
  Sched -->|Pod| Sampler
  API <--> Redis
  Trainer <--> Redis
  Sampler <--> Redis
  Trainer -->|writes| FS
  Sampler -->|reads| FS
```

The design rests on three ideas:

- **The accelerator is a property of the model, chosen by the client.** It
  is set when the model is created and never changes. Everything downstream,
  from the worker image to the node the pod lands on, follows from it. A model
  that says nothing runs on GPU.
- **TPU is a second accelerator type in the scheduler, not a second
  scheduler.** The same Workload and the same placement controller serve
  both. A GPU worker gets a DRA claim; a TPU worker gets a pod that requests
  a whole node. What TPU adds is a way to read TPU nodes, a way to know how
  much memory a chip has, and that whole-node rule.
- **Two supported TPU trainer backends, one shared sampler.** The PyTorch
  trainer and the vLLM sampler reuse OpenRL's GPU worker code on TorchTPU with
  small TPU-specific seams at the edges. Alongside it, OpenRL adds
  `torchtitan` as a first-class TPU trainer backend so TorchTitan owns the
  model definitions and TPU parallelism stack (parameter sharding today, and
  future TP/CP, LoRA, and multi-host recipes) instead of OpenRL maintaining a
  separate parallelism stack of its own.

Supported TPU configurations on a single host:

| Trainer backend | Fine-tuning | Trainer size | Sampler (`vllm-torchtpu`) |
| --- | --- | --- | --- |
| `pytorch` | LoRA, full fine-tuning | One chip | One chip |
| `torchtitan` | Full fine-tuning (dense Qwen3) | Several chips, one host | One chip or tensor-parallel over one host |
| Multi-chip LoRA | Not supported yet | — | Not supported yet |

## 3. Choosing an accelerator

A model carries an accelerator setting per role, trainer and sampler, with
GPU as the default. The client passes them as model settings, like the other
OpenRL settings. Clients select the TorchTitan trainer backend with
`openrl.trainer_backend=torchtitan` alongside `openrl.trainer_accel_prefs=tpu`,
`openrl.fine_tuning_type=full`, `openrl.exclusive=true`, and
`openrl.trainer_device_count=<N>` (`N > 1`). To place the sampler on TPU as
well, clients pass `openrl.sampler_accel_prefs=tpu`, along with
`openrl.sampler_device_count=<N>` when the sampler must also be
tensor-parallelized across a host.

Combinations refused when the model is created, because they cannot work:

- **Full fine-tuning on TPU that is not exclusive.** A shared FFT worker on
  GPU is parked by the time slicer between its turns. Nothing can park a TPU
  worker, so an FFT model on TPU must own its chips.
- **The automodel trainer backend on TPU.** It is a CUDA trainer. A job's own
  trainer image is allowed, on the assumption that it brings TorchTPU.
- **Unsupported `torchtitan` configurations.** In its initial scope,
  `openrl.trainer_backend=torchtitan` supports multi-chip TPU full fine-tuning
  only: it requires `fine_tuning_type=full`, `openrl.trainer_accel_prefs=tpu`,
  and `openrl.trainer_device_count > 1`, and refuses `openrl.trainer_cp > 1`.
- **Multi-chip LoRA on TPU.** Neither `torchtitan` nor `vllm-torchtpu`
  supports multi-chip LoRA yet, so `openrl.trainer_device_count > 1` and
  `openrl.sampler_device_count > 1` are refused for LoRA on TPU.

Two consequences follow from the preference without the client asking:

- An FFT model whose sampler is on TPU or whose trainer is `torchtitan` syncs
  weights as full checkpoints, never as sparse deltas (section 7 says why).
- An exclusive trainer keeps its optimizer state on the chip rather than
  offloading it to the host, so every TPU FFT trainer does. Setting
  `openrl.trainer_device_count > 1` or `openrl.sampler_device_count > 1`
  makes the model exclusive and non-shared.

**Shared runtimes stay on one kind of accelerator.** LoRA jobs on the same
base model share a trainer and a sampler. A TPU job must not join a GPU
runtime, so the runtime identity includes the accelerator when it is TPU. TPU
and GPU jobs on one base model therefore get separate workers and separate
sampling pools, and a GPU trainer never serves an adapter a TPU sampler reads.

## 4. Placement

The scheduler places GPU workers by reading the DRA driver's device
inventory, estimating each worker's memory, and building a ResourceClaim that
asks for devices of the right size. TPU keeps the estimate and the fit check
and replaces the claim with a plain pod request, served by the TPU device
plugin that GKE runs on every TPU node. No driver is installed for TPU.

**Why the device plugin instead of DRA.** GPU placement uses DRA, but TPU
placement does not use the community TPU DRA driver
(`kubernetes-sigs/dra-driver-google-tpu`) for three reasons:

- **No TPU v7 support.** Upstream does not support v7 and is not prioritizing
  it; running v7 on the driver requires maintaining a fork and turning node
  auto-repair off.
- **Alpha maturity.** It is an extra component to install from a staging image,
  whereas GKE's TPU device plugin is built into every TPU node.
- **No practical benefit today.** The driver still grants whole nodes only, and
  TPU workers use none of the DRA features GPU workers rely on (shared claims,
  seats, time slicing).

TPU placement can switch to DRA once those gaps are closed: when the upstream
driver matures past alpha, supports current TPU generations (including v7)
without a fork, and provides capabilities the device plugin cannot (such as
per-chip allocation or device sharing).

**TPU nodes are read from the nodes themselves.** GKE publishes a TPU node's
chips as a resource on the node and its generation and topology as node
labels. The scheduler reads those for every enrolled node, next to the GPU
driver's inventory, and tags each node with its type. A TPU request is
matched only against TPU nodes and a GPU request only against GPU nodes. Role
labels (trainer-only, sampler-only nodes) work the same for both.

**Memory by generation.** A node does not say how much memory its chips have.
TPU memory is fixed per generation, so the scheduler keeps a small table from
the generation label to the HBM of one chip and uses it to check that a
worker fits.

**A whole node per worker.** GKE admits a TPU pod only if it names the
generation and topology of a node and requests every chip on it. For a
single-chip worker (`mode: SingleDevice`), the scheduler picks the node shape with
the smallest chips (then fewest chips) that hold the worker and requests every
chip on that node; the worker uses the first chip. For a multi-chip worker
(`mode: MultiDevice`, `devices: N`), the scheduler requires an **exact** match
(`node.DeviceCount == N`) so a 4-chip trainer or sampler never lands on an
8-chip node and fails chip-count verification at startup.

**Kubernetes picks the node.** The scheduler decides which shape a worker
needs, not which node is free. A pod whose shape has no free node waits in
the Kubernetes queue until one frees up. The scheduler keeps no record of
which TPU nodes are taken, so on a cluster with several shapes that fit, a
worker can wait on its chosen shape while another sits idle.

**No sharing.** Shared claims, seats and the time-slice ledger exist so FFT
workers can take turns on a GPU. Every TPU worker is exclusive, LoRA by
construction and FFT by the rule above, so none of that applies and time
slicing is switched off on its pods.

**Fit and waiting.** A single-chip worker must fit one chip. A multi-chip
`torchtitan` trainer is sized per chip: weights, gradients, and optimizer state
are divided by the chip count while the activation reserve stays unsharded. A
tensor-parallel sampler divides its weights and KV cache evenly by its chip
count. When nothing fits, no enrolled node of the type exists, or no node has
the exact requested chip count, the Workload stays pending with the reason, and
the release deployments set no placement deadline.

**Host memory** is sized as on GPU, parameters times a per-kind figure plus a
per-role overhead, with the limit equal to the request. The TPU overheads were
measured rather than derived, because the hosts differ from GPU hosts in what
they hold: the trainer's resident memory grows slowly over a run, and
the sampler's working set is mostly checkpoint page cache. For a sharded
`torchtitan` trainer, weights are loaded shard-by-shard rather than replicated
on every rank (section 6), so host memory is sized for the sharded ranks plus
one full bf16 gather buffer on rank 0 during checkpoint saves instead of
multiplying the single-chip full-offload figure by the device count.

## 5. Worker pods

The TPU pod template is similar to the GPU one, with a few substitutions: a TPU
image per role, the TPU node taint tolerated, the device named for the trainer,
and more shared memory for the sampler (avoiding duplicate `/dev/shm` mounts
when `devices > 1`). Per-cluster knobs (the sampler's maximum sequence length
and batch size, the trainer's token budget) come from a ConfigMap the operator
names, applied to TPU pods only, so the same API server serves GPU and TPU pods
with different settings.

A multi-chip `torchtitan` trainer uses its own image
(`OPEN_RL_TORCHTITAN_IMAGE`) and starts through `training.tpu_launch`: the
launcher runs `python -m torch.tpu.distributed`, verifies that the node's
reported `WORLD_SIZE` equals `OPEN_RL_TRAINER_DEVICE_COUNT`, and execs
`torch.distributed.run --nproc-per-node=<N> -m server.training_requests_processor`
with `OPEN_RL_CONTROL_BACKEND=cpu:gloo,tpu:tpu_dist`.

The sampler is started the same way as on GPU: vLLM inside the sampler
process when one job owns the pool, a `vllm serve` replica behind the
dispatcher when a pool is shared or has several replicas. When
`openrl.sampler_device_count > 1`, the API server passes
`VLLM_TENSOR_PARALLEL_SIZE=<N>` to the sampler pod. The same sampler image is
used in both cases, and for LoRA and full fine-tuning jobs alike.

## 6. Trainer

The training algorithm, the loss functions, the optimizer, the adapter
lifecycle and the checkpoint writer are shared with GPU across both TPU trainer
backends (`pytorch` and `torchtitan`). TPU adds four shared mechanics at the
base trainer layer.

**One device seam.** The worker resolves its device once, at start, and the
TPU backend is chosen only when asked for; it is never picked automatically.
Everything after that point is written against `torch.device`, keeping the
base trainer logic unified across GPU and TPU.

**Shape bucketing.** TorchTPU compiles a program per distinct batch shape, and
each compile costs on the order of a minute. RL batches have arbitrary shapes,
so without intervention every step compiled. On TPU the trainer pads each
batch to power-of-two lengths and row counts, with a floor so tiny batches do
not fragment into many shapes, and fills the padding with zero-weight rows.
The loss is a weighted sum over unmasked tokens, so the result is identical;
only the shape set is bounded. After the first few steps nothing recompiles,
and switching adapters does not either, since the compiled program is shared
across them.

**Chunked logprob sync.** `chunk_target_logprobs` computes token log-probabilities
one chunk at a time so the full `[tokens x vocab]` logits table is never live at
once. Under TorchTPU's fused-eager mode, deferred execution otherwise fuses all
chunks into one program and keeps every chunk's logits alive simultaneously.
Synchronizing on TPU before each chunk saves about 7 GiB of HBM per chip for
both the `pytorch` and `torchtitan` TPU trainers.

**Host allocator.** The TPU runtime runs many host threads, and under the
default allocator the trainer's resident memory grew every step. The TPU trainer
images preload tcmalloc, which halves the growth; the rest is what the
measured host sizing covers.

### 6.1 TorchTitan trainer backend

TorchTitan (`openrl.trainer_backend=torchtitan`, backed by
`google-pytorch/torchtitan`) is a newly supported TPU trainer backend in
OpenRL. It launches with single-host full fine-tuning sharded across a node's
chips via SimpleFSDP and is intended to become the main TPU trainer once
TorchTitan adds LoRA support. The motivation is ownership of the model and
parallelism recipes (sharding, attention kernels, and future TP/CP, LoRA, and
multi-host support), not single-node step speed.

- **Client-owned step loop.** OpenRL keeps its own request loop, cross-rank
  batch alignment, RL loss functions, optimizer step, and Hugging Face
  checkpoint writing. TorchTitan provides the model and sharding; its own
  training loop, dataloader, and learning-rate scheduler are not used.
- **Regular trainer over graph trainer.** TorchTitan offers both a
  layer-by-layer regular trainer and a whole-step graph trainer. OpenRL uses the
  regular trainer because RL batches arrive with varying shapes and losses
  (which would force expensive whole-step recompiles under the graph trainer),
  it integrates cleanly with OpenRL's existing loss and step loop, and it uses
  less chip memory. Whole-step graph compilation remains an optional
  optimization for later.
- **Attention.** TorchTitan's default attention does not reliably preserve
  boundaries between packed sequences under activation checkpointing and
  produced unstable gradients in testing. Every layer therefore uses
  TorchTitan's splash attention kernel, which respects packed sequence
  boundaries from position IDs, falling back to dense causal attention for very
  short inputs and CPU tests.
- **Tied output head.** For models whose input embeddings and output head share
  weights, TorchTitan's built-in weight tying fails once parameters are sharded
  across chips. The worker skips that step during initialization and re-links
  the embedding and output weights explicitly after sharding and checkpoint
  loading.
- **Sharded Hugging Face load.** Loading a full copy of the model into host
  memory on every rank quickly exhausts host RAM on multi-chip nodes. Instead,
  rank 0 downloads the Hugging Face checkpoint once so ranks do not race on the
  shared cache, and each rank builds an empty sharded model and loads only its
  own shard directly onto its chip.
- **Checkpoint save.** All ranks gather the sharded weights back to rank 0,
  which converts TorchTitan's internal layout and parameter names (including
  splitting fused attention projections) back into standard Hugging Face
  safetensors checkpoints so the vLLM sampler can reload them unchanged.

## 7. Sampler

The sampler, the dispatcher and the serve entry point are the GPU code. The
TPU platform is detected at engine start and changes a few engine options
(no CUDA-graph capture list, a worker extension for full fine-tuning).

**Tensor-parallel multi-chip sampling.** For full fine-tuning models larger
than one chip, `openrl.sampler_device_count=<N>` runs vllm-torchtpu with
`tensor_parallel_size=N` over the chips of one host and scales automatic batch
limits (`max_num_seqs`, `max_num_batched_tokens`) by `N`. Before spawning TP
workers, the sampler runs `snapshot_download` once so workers do not race on
Hugging Face cache lock files on a shared volume. Weight reloads are unchanged:
every TP rank reloads its slice of the trainer's full checkpoint in place.
Multi-chip LoRA sampling is refused until `vllm-torchtpu` supports TP LoRA
(`vllm-project/vllm-torchtpu#3605`).

**Start-up compiles a ladder.** Where the trainer compiles shapes as it meets
them, the TPU platform compiles a full ladder of batch and sequence shapes up
to the configured maximums before serving, and a LoRA engine compiles the
adapter kernels' shapes as well. Start-up takes minutes and generation then
runs without compile pauses. The ladder's size is the operator's main knob,
and sampling requests wait in the pool while the sampler starts rather than
failing.

**LoRA is unchanged.** Adapters are plain PEFT directories on the shared
volume, loaded through vLLM's LoRA request path, in-process or at run time on
a serve replica. The multi-LoRA implementation itself lives in vllm-torchtpu.

**Full fine-tuning reloads in place.** After each optimizer step the sampler
must take the whole updated model. Three properties of the TPU platform shape
how:

1. Its worker lacks the weight-update entry points the GPU worker has, and the
   cache reset the sampler calls afterwards. A small extension, mixed into the
   worker through vLLM's extension hook, supplies them, and routes the update
   to the same delta-snapshot transfer engine the GPU sampler uses. It is
   inert on a model without TPU-specific layout.
2. Once loaded, the platform stores each linear weight transposed and marks
   the layer as flipped. A reload rebuilds the weight in checkpoint layout, and
   the platform transposes it again only if the mark is clear. The reload
   therefore clears the mark on every such layer first and checks afterwards
   that each was set again, so a layer the checkpoint missed fails the update
   rather than serving a weight in the wrong layout. Parameters keep their
   storage, so nothing recompiles.
3. Sparse deltas are indexed in checkpoint layout and cannot patch transposed
   weights, which is why an FFT model with a TPU sampler always syncs full
   checkpoints (section 3).

With time slicing off there is no sleep mode and no turn-taking: the trainer
and the sampler of an FFT job are on separate nodes and run concurrently,
with the reload as the only coupling.

## 8. Packaging

TorchTPU and vllm-torchtpu are ordinary PyPI dependencies, in two extras: one
for the trainer, one for the sampler. They cannot share an environment with
each other or with the GPU extras, which is the split the repository already
had between the GPU trainer and vLLM. Each has a plain Ubuntu image with no
CUDA, and the trainer runs the same PyTorch version the sampler's vLLM pins,
so one TorchTPU build serves both roles.

`google-pytorch/torchtitan` has no PyPI releases and pulls in extra packages
(`jax`, `tokamax`, `triton`, `torchao`, `torch_remat`) that must not enter the
project lock. It therefore lives in a third TPU image
(`src/server/Dockerfile.torchtitan`), built on the locked `tpu` extra with
constraints protecting `torch`, `torch-tpu`, and `libtpu`, fetching TorchTitan
at a pinned commit.

## 9. Deployment

The base deployment wires the TPU images (`tpu-trainer`, `tpu-sampler`, and
`tpu-torchtitan-trainer`) into `open-rl-images` and passes them to the API
server as optional env vars (`OPEN_RL_TPU_TRAINER_IMAGE`,
`OPEN_RL_TPU_SAMPLER_IMAGE`, `OPEN_RL_TORCHTITAN_IMAGE`). The scheduler's TPU
defaults are built in, TPU nodes need no driver beyond what GKE runs on them,
and the GPU-only DaemonSets (time slicer, snapshot agent, metrics) select GPU
nodes and place no pods on TPU nodes. The same deployment therefore serves a
TPU-only cluster and a cluster with both kinds of node.

On a mixed cluster a model that prefers TPU runs on TPU and every other model
on GPU, TPU and GPU jobs on one base model keep separate runtimes, and a
preference no node can currently serve waits for placement rather than being
refused.

## 10. Limitations

- **Multi-host workers.** Multi-chip training and sampling are single-host
  only. Spanning a multi-host TPU slice requires multi-pod group Workloads and
  slice-aware placement in the scheduler, tracked in a separate design covering
  both GPU and TPU.
- **Multi-chip LoRA.** Refused until TorchTitan supports LoRA training and
  vllm-torchtpu supports tensor-parallel LoRA (`vllm-project/vllm-torchtpu#3605`).
  A LoRA base model must fit one chip.
- **TorchTitan model families.** Dense Qwen3 sizes supported by TorchTitan's
  registry (`0.6B`, `1.7B`, `4B`, `8B`, `14B`, `32B`) only; more families
  follow as TorchTitan adds TPU recipes.
- **Per-chip placement.** GKE's device plugin grants whole nodes only, so a
  single-chip worker on a four-chip node leaves three idle, and a multi-chip
  worker requires a node with the exact requested chip count.
- **Free-node tracking.** The scheduler picks a node shape without knowing
  which nodes are busy (section 4).
- **Time-sliced full fine-tuning.** The GPU time slicer checkpoints CUDA
  processes; nothing equivalent exists for the TPU runtime.
- **Delta weight sync on TPU.** Blocked by the sampler's transposed linear
  weight layout and tracked separately for both trainers and the sampler.
- **Local mode.** TPU workers run only through the Kubernetes scheduler.
