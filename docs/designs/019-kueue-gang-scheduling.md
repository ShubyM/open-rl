# 019: Gang scheduling with Kueue

A dedicated RL trainer and its samplers can partially start and deadlock under GPU contention. OpenRL delegates group admission, quota and preemption to Kueue's plain Pod integration.

## GPU device plugins

The [Kueue overlay](../../k8s/deploy/kueue/README.md) sets the same `OPEN_RL_KUEUE_QUEUE` and `OPEN_RL_GPU_ALLOCATOR=device-plugin` on the API server and scheduler (with `OPEN_RL_GPU_RESOURCE` defaulting to `nvidia.com/gpu`). The scheduler requests whole GPUs on the worker container with equal requests and limits. It can submit pods with zero live GPU nodes. Kueue chooses the pool, and Kubernetes binds the pod. Queued GPU workers need no OpenRL node labels, DRA objects or ledger seats.

For mixed GPU sizes, uncomment `OPEN_RL_GPU_MEMORY_LABEL=nvidia.com/gpu.memory` in the overlay and publish that key in MiB on every GPU flavor and its nodes so required affinity filters the flavors **before** quota reservation and the nodes at binding. A worker requesting 34 GiB skips a 24 GiB flavor even if the smaller pool has idle quota. It stays commented out by default so homogeneous pools and GKE pools without GPU Feature Discovery schedule out of the box.

Full fine-tuning uses dedicated devices, including when evaluating a checkpoint saved under shared DRA placement. An evaluation sampler queues alone after training ends. LoRA adapters can still share a process, with one quota request per worker pod.

On a shared cluster the GPU pool often carries its own taint. OpenRL workers tolerate only the GPU resource's taint, so the pool's `ResourceFlavor` lists the extra toleration in `spec.tolerations` and Kueue adds it to each pod it admits to that flavor. The taint keeps out pods that skip Kueue, and the queue's quota decides who gets in. DRA pools outside Kueue have no flavor to supply the toleration, so they still need the worker customization in #594.

## Default DRA backend

Exclusive and multi-GPU workloads use Kubernetes `ResourceClaimTemplate`s so Kueue can account DRA GPUs natively and Kubernetes garbage-collects claims with their pods. Shared 1-GPU FFT stays on `ClaimLedger` untouched.

`WorkloadSpec` gains optional, immutable `queueName`, `podGroup`, `podGroupSize`, and `priorityClassName` fields. The controller translates these into Kueue pod labels and annotations, reports `SchedulingGated` while admission gates are held, and pauses `PlacementTimeout` while waiting in queue.

DRA GPU nodes split strictly on `openrl.io/kueue=true` in both fleet planning and pod `NodeAffinity`. Queued workloads only run on `openrl.io/kueue=true` nodes; non-queued workloads (including shared 1-GPU FFT) only run on unlabeled nodes. Both fail closed as `Pending` if their pool has no matching nodes, preventing GPU quota split-brain.

In the API server, `OPEN_RL_KUEUE_QUEUE` routes exclusive workloads through Kueue with no client changes, grouping active dedicated RL trainers and samplers into one gang while leaving SFT, shared LoRA runtimes, completed-model eval samplers, and shared 1-GPU FFT single-pod or off-queue.

## DRA configuration and pool isolation

To enable Kueue, set `OPEN_RL_KUEUE_QUEUE` on the API server to your Kueue `LocalQueue` name and label Kueue-managed GPU nodes with `openrl.io/kueue=true` (in addition to `openrl.io/enabled=true`). Leaving both unset preserves today's non-Kueue behavior. For a Kueue-only cluster, label all GPU nodes `openrl.io/kueue=true`. For a mixed cluster that also runs time-sliced shared 1-GPU FFT, label the Kueue node pool `openrl.io/kueue=true` and leave the shared-FFT pool unlabeled.

Kueue ignores unlabeled nodes because you size `ClusterQueue` `nominalQuota` to only the GPUs on `openrl.io/kueue=true` nodes, match that label on the `ResourceFlavor`, and only queued pods carry a Kueue queue label. On the OpenRL side, `open-rl-scheduler` enforces the same boundary symmetrically via required pod `NodeAffinity`.

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: { name: kueue-gpu-pool }
spec:
  nodeLabels: { openrl.io/kueue: "true" }
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata: { name: openrl-cq }
spec:
  namespaceSelector: {}
  resourceGroups:
    - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
      flavors:
        - name: kueue-gpu-pool
          resources:
            - { name: "cpu", nominalQuota: "64" }
            - { name: "memory", nominalQuota: "512Gi" }
            - { name: "nvidia.com/gpu", nominalQuota: "8" }
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata: { name: gang-lq, namespace: openrl-system }
spec: { clusterQueue: openrl-cq }
```

See [Gang Scheduling with Kueue](../setup/kueue.md) for Kueue installation and DRA `deviceClassMappings` setup.

## Caveats

On TPU, bare-Pod placement requires live TPU nodes and pre-selects a single `(gke-tpu-accelerator, gke-tpu-topology)` shape at Pod creation, so cross-chip-count flavor fallback and scale-from-zero from `ResourceFlavor`s are not supported. In a hybrid GPU+TPU RL gang (`PodGroupSize=2`) where GPU nodes are live but no `openrl.io/kueue=true` TPU node exists, the TPU member fails `Unsatisfiable` after `PlacementTimeout` without creating a pod while the gated GPU trainer remains `Pending (SchedulingGated)`; because `_sweep_failed_owner_locked()` only fails pending sampling requests when a sampler pool fails, a client blocked on `forward_backward` before its first `sample` will hang until the session expires or the trainer is deleted. On mixed GPU/TPU clusters, configure the shared `ClusterQueue` with `queueingStrategy: BestEffortFIFO` and separate `nvidia.com/gpu` and `google.com/tpu` `resourceGroups` (with the `cpu`/`memory` group sized for both pools and free of GPU-only `nodeLabels`/`nodeTaints`). Kueue node-level TAS is also omitted for now because Kueue v0.21 TAS reads `node.Status.Allocatable` instead of DRA `ResourceSlices`.
