# 019: Gang scheduling with Kueue

A dedicated RL trainer and its samplers can partially start and deadlock under GPU contention. OpenRL delegates group admission, quota and preemption to Kueue's plain Pod integration.

## GPU device plugins

The [team overlay](../../k8s/deploy/kueue/README.md) configures one LocalQueue per OpenRL installation. With `OPEN_RL_GPU_RESOURCE` set, the scheduler places equal integer requests and limits on the worker container and enforces the estimator's memory floor through required node affinity. GPU requests enter Kueue even at zero nodes. This path uses no DRA objects or ledger seats. Set the queue on both the API server and scheduler to enforce team routing.

## Default DRA backend

Exclusive and multi-GPU workloads use Kubernetes `ResourceClaimTemplate`s so Kueue can account DRA GPUs natively and Kubernetes garbage-collects claims with their pods. Shared 1-GPU FFT stays on `ClaimLedger` untouched.

`WorkloadSpec` gains optional, immutable `queueName`, `podGroup`, `podGroupSize`, and `priorityClassName` fields. The controller translates these into Kueue pod labels and annotations, reports `SchedulingGated` while admission gates are held, and pauses `PlacementTimeout` while waiting in queue.

DRA GPU nodes split strictly on `openrl.io/kueue=true` in both fleet planning and pod `NodeAffinity`. Queued workloads only run on `openrl.io/kueue=true` nodes; non-queued workloads (including shared 1-GPU FFT) only run on unlabeled nodes. Both fail closed as `Pending` if their pool has no matching nodes, preventing GPU quota split-brain.

In the API server, `OPEN_RL_KUEUE_QUEUE` routes exclusive workloads through Kueue with no client changes, grouping active dedicated RL trainers and samplers into one gang while leaving SFT, shared LoRA runtimes, completed-model eval samplers, and shared 1-GPU FFT single-pod or off-queue.

## DRA configuration and pool isolation

To enable Kueue, set `OPEN_RL_KUEUE_QUEUE` on the API server to your Kueue `LocalQueue` name and label Kueue-managed GPU nodes with `openrl.io/kueue=true` (in addition to `openrl.io/enabled=true`). Leaving both unset preserves today's non-Kueue behavior. For a Kueue-only cluster, label all GPU nodes `openrl.io/kueue=true`. For a mixed cluster that also runs time-sliced shared 1-GPU FFT, label the Kueue node pool `openrl.io/kueue=true` and leave the shared-FFT pool unlabeled.

Kueue ignores unlabeled nodes because you size `ClusterQueue` `nominalQuota` to only the GPUs on `openrl.io/kueue=true` nodes, match that label on the `ResourceFlavor`, and only queued pods carry a Kueue queue label. On the OpenRL side, `open-rl-scheduler` enforces the same boundary symmetrically via required pod `NodeAffinity`.

```yaml
apiVersion: kueue.x-k8s.io/v1beta1
kind: ResourceFlavor
metadata: { name: kueue-gpu-pool }
spec:
  nodeLabels: { openrl.io/kueue: "true" }
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata: { name: openrl-cq }
spec:
  namespaceSelector: {}
  resourceGroups:
    - coveredResources: ["nvidia.com/gpu"]
      flavors:
        - name: kueue-gpu-pool
          resources: [{ name: "nvidia.com/gpu", nominalQuota: "8" }]
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: LocalQueue
metadata: { name: gang-lq, namespace: open-rl }
spec: { clusterQueue: openrl-cq }
```

## Caveats

Kueue node-level TAS is intentionally omitted for now because Kueue v0.21 TAS reads `node.Status.Allocatable` instead of DRA `ResourceSlices`. TPU workloads use GKE's `google.com/tpu` extended resource directly (no DRA or `ResourceClaimTemplate`), so they avoid that conflict and only need the queue and `PodGroup` labels applied on the TPU pod path.
