# Admission with Kueue and GPU device plugins

Use this overlay when your cluster already manages whole GPUs through Kueue and
a Kubernetes device plugin (`nvidia.com/gpu`), without a dedicated DRA node
pool. OpenRL places workers through a single configured `LocalQueue`, either
in its own namespace borrowing idle GPUs from a shared Cohort or inside a
specific team's namespace using that team's fixed quota. OpenRL does not
authenticate team membership or accept a queue name from client metadata.

## Configure an installation

1. Enable [Kueue's plain Pod integration](https://kueue.sigs.k8s.io/docs/tasks/run/plain_pods/)
   for the target namespace. Scope queueing to pods labeled with
   `kueue.x-k8s.io/queue-name` (`manageJobsWithoutQueueName: false`) so Redis,
   the scheduler, the API server, and CPU dispatchers start without waiting on
   a queue.
2. Pre-create the target namespace, `open-rl-shared-pvc` (ReadWriteMany), and
   the `LocalQueue`. This overlay intentionally excludes the `Namespace` object
   so `kubectl delete -k` never deletes a shared or team namespace.
3. In [kustomization.yaml](kustomization.yaml), set `namespace` and
   `OPEN_RL_KUEUE_QUEUE` to the target namespace and `LocalQueue`. The API
   server stamps the queue on each Workload, and the scheduler rejects missing
   or mismatched queues. Keep the hashed ConfigMap reference on both
   deployments so config changes roll both pods.
4. Set `OPEN_RL_GPU_RESOURCE` to the extended resource advertised by the GPU
   device plugin and covered by the `ClusterQueue` (typically `nvidia.com/gpu`).
   Queued GPU pods need no `openrl.io/*` node labels.
5. Publish `OPEN_RL_GPU_MEMORY_LABEL` (default in this overlay is
   `nvidia.com/gpu.memory`) on **every GPU ResourceFlavor and its nodes**.
   Use the same integer MiB value for both, based on the smallest GPU on the
   node. The scheduler requires at least the estimated memory on each device.
   Kueue can ignore an affinity key missing from a flavor and reserve quota
   for a pool where Kubernetes cannot bind the pod. Order flavors from
   smallest to largest to prefer a tight fit when quota is available.
   Only clear this setting if every GPU can satisfy every supported request.
   Standard GKE device-plugin pools do not publish `nvidia.com/gpu.memory` by
   default (unlike clusters running NVIDIA GPU Feature Discovery), so add that
   label to both each `ResourceFlavor` and its nodes, or clear this setting on
   a homogeneous pool. Plugin mode intentionally skips reading live GPU nodes
   and static accelerator-name tables so queued jobs work with scale-from-zero.
   Outside this overlay, set the label explicitly to enable the check.
6. Render with `kubectl kustomize k8s/deploy/kueue` and deploy with
   `kubectl apply --server-side -k k8s/deploy/kueue`. The overlay includes
   shared OpenRL CRDs, a read-only node `ClusterRole`, and a per-namespace
   `ClusterRoleBinding`. Keep the shared CRDs and `ClusterRole` when removing
   one installation.

## Quota examples

A `LocalQueue` forwards jobs into a `ClusterQueue` backed by a `ResourceFlavor`
for your existing GPU node pool. Kueue rejects a pod with `NoMatchingFlavor` if
any requested resource is absent from `coveredResources` (unless excluded in
Kueue's config). OpenRL worker pods always request host `memory`, and a
`LimitRange` can add `cpu`, so include `cpu` and `memory` headroom alongside
`nvidia.com/gpu`.

### Shared Cohort borrowing (zero dedicated GPUs for OpenRL)

OpenRL runs in `openrl-system` with `nominalQuota: "0"` and borrows idle GPUs
from teams in the same `Cohort`. Configure reclamation and priority on the
lending queues if teams need to preempt borrowers. Borrowing limits apply per
flavor. Replace the example MiB values with the actual node label values.

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: {name: gpu-small}
spec:
  nodeLabels: {nvidia.com/gpu.memory: "24576"}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: {name: gpu-large}
spec:
  nodeLabels: {nvidia.com/gpu.memory: "81920"}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: Cohort
metadata: {name: gpu-cohort}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata: {name: openrl-cq}
spec:
  namespaceSelector:
    matchLabels: {kubernetes.io/metadata.name: openrl-system}
  cohortName: gpu-cohort
  preemption:
    reclaimWithinCohort: Never
  resourceGroups:
    - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
      flavors:
        - name: gpu-small
          resources:
            - name: "cpu"
              nominalQuota: "0"
            - name: "memory"
              nominalQuota: "0Gi"
            - name: "nvidia.com/gpu"
              nominalQuota: "0"
              borrowingLimit: "4"
        - name: gpu-large
          resources:
            - name: "cpu"
              nominalQuota: "0"
            - name: "memory"
              nominalQuota: "0Gi"
            - name: "nvidia.com/gpu"
              nominalQuota: "0"
              borrowingLimit: "4"
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata: {name: openrl-lq, namespace: openrl-system}
spec: {clusterQueue: openrl-cq}
```

### Fixed team quota

To deploy one OpenRL stack inside an existing team namespace (`team-a`), point
`namespace` and `OPEN_RL_KUEUE_QUEUE` in `kustomization.yaml` at that team's
existing `LocalQueue` (for example `training`), whose `ClusterQueue` enforces
the team's GPU budget.

### Mixed GPU and TPU installations

TPUs need live nodes with `openrl.io/enabled=true` and `openrl.io/kueue=true`.
Add `google.com/tpu` to a separate quota group. Before choosing a whole TPU
node, the scheduler counts host memory reserved by pods in every namespace.
For mixed installations only, grant the shared control-plane service account
cluster-wide pod listing. Substitute the installation namespace below.

```sh
kubectl create clusterrole openrl-tpu-pod-reader --resource=pods --verb=list
kubectl create clusterrolebinding openrl-tpu-pod-reader-openrl-system \
  --clusterrole=openrl-tpu-pod-reader --serviceaccount=openrl-system:open-rl-sa
```

## Check admission

For a dedicated RL job, set `openrl.recipe=rl`, `openrl.exclusive=true`, and
`openrl.sampler_replicas=2` in client metadata. With a one-GPU trainer this
creates a three-pod `PodGroup` requesting three GPUs together. On a four-GPU
quota without borrowing, the first group admits and a second identical group
waits with all three pods gated until quota frees.

```sh
kubectl -n openrl-system get workloads.openrl.io
kubectl -n openrl-system get workloads.kueue.x-k8s.io
kubectl -n openrl-system get pods -l kueue.x-k8s.io/queue-name=openrl-lq \
  -L kueue.x-k8s.io/pod-group-name,kueue.x-k8s.io/managed
kubectl -n openrl-system describe localqueue openrl-lq
```

If pods stay gated without a Kueue `Workload`, check the pod webhook, namespace
selector, and managed label. OpenRL creates queued plugin pods with the
`kueue.x-k8s.io/admission` gate even when the webhook skips them so jobs fail
closed rather than bypassing quota.

To check memory selection, use a test queue with idle quota on two GPU sizes.
The probe requests the smaller size and then one MiB more. It checks the
admitted node selector, holds a separate scheduling gate to prevent binding,
and deletes each test Workload. It briefly reserves queue quota.

```sh
KUEUE_MEMORY_TEST_QUEUE=openrl-lq KUEUE_NAMESPACE=openrl-system \
  uv --project examples run --extra test pytest -o addopts= -c pyproject.toml \
  tests/e2e/test_kueue.py::test_plugin_memory_admission
```

* Full fine-tuning defaults to dedicated GPUs in plugin mode. Explicit
  `openrl.exclusive=false` is rejected. GPU time slicing requires DRA.
* Shared LoRA runtimes use one quota request per worker pod and can serve many
  adapters. Use `openrl.exclusive=true` for gang admission on RL jobs.
* Device plugins expose counts only, so Workload status reports node, count,
  and requested memory per device. The dashboard counts placed GPUs even
  when it cannot attribute per-device DCGM metrics to a worker.
