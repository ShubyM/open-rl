# Team admission with Kueue and GPU device plugins

Use this overlay when a team already has a Kueue LocalQueue and a GPU
device plugin. The example runs one OpenRL stack in `team-a` and sends
workers to its `training` LocalQueue. Each team gets its own API endpoint,
Redis, worker namespace, shared volume and scheduler. Route clients to their
team's endpoint and restrict access to it. OpenRL does not authenticate team
membership or take a queue name from client metadata.

## Configure an installation

1. Enable [Kueue's plain Pod integration](https://kueue.sigs.k8s.io/docs/tasks/run/plain_pods/)
   for the worker namespace. Scope queueing to the labeled worker pods so
   Redis, the scheduler, the API server and CPU dispatchers can start.
2. In [kustomization.yaml](kustomization.yaml), set `namespace` and
   `OPEN_RL_KUEUE_QUEUE` to the team's existing namespace and LocalQueue.
   The API server stamps the queue on each Workload. The scheduler rejects
   missing or mismatched queues. Keep the hashed ConfigMap reference on
   both deployments so changing policy rolls both of them.
3. Set `OPEN_RL_GPU_RESOURCE` to the whole-GPU resource advertised by the
   plugin and covered by the ClusterQueue, typically `nvidia.com/gpu`.
   Each eligible node needs `openrl.io/enabled=true`, `openrl.io/kueue=true`
   and a numeric label giving the **minimum usable MiB per device**.
   The default key is `nvidia.com/gpu.memory`. If the cluster lacks that
   label, set `OPEN_RL_GPU_MEMORY_LABEL` to a key you maintain on the node
   pool, for example `openrl.io/gpu-memory-mib`. Missing or undersized
   labels prevent binding. Set these labels on autoscaled node templates
   too. Existing `openrl.io/trainer` and `openrl.io/sampler` rules apply.
4. Provision the team's `open-rl-shared-pvc` with ReadWriteMany access
   and a default storage class for Redis. Use images built from the same
   revision for the API server, scheduler and workers. Check the registry
   and tags in the overlay before deployment. Drain existing workers
   before changing a namespace's GPU backend or queue.
5. Render with `kubectl kustomize k8s/deploy/kueue`. A cluster administrator
   can deploy with `kubectl apply --server-side -k k8s/deploy/kueue`.
   The overlay includes shared OpenRL CRDs, a read-only node ClusterRole
   and a separate ClusterRoleBinding per namespace. Keep the shared objects
   when removing one team's installation.

## Quota example

A LocalQueue points to a ClusterQueue. For independent team budgets, use
separate ClusterQueues with namespace selectors. Two LocalQueues pointing
to the same ClusterQueue draw from the same quota. The overlay leaves
[cluster quota policy](https://kueue.sigs.k8s.io/docs/tasks/manage/administer_cluster_quotas/)
to the platform administrator. An example for a cluster serving v1beta2
follows. Reuse existing resources where available.

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: {name: openrl-gpu}
spec:
  nodeLabels: {openrl.io/kueue: "true", openrl.io/enabled: "true"}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata: {name: team-a-gpu}
spec:
  namespaceSelector:
    matchLabels: {kubernetes.io/metadata.name: team-a}
  resourceGroups:
    - coveredResources: ["nvidia.com/gpu"]
      flavors:
        - name: openrl-gpu
          resources:
            - {name: "nvidia.com/gpu", nominalQuota: "4"}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata: {name: training, namespace: team-a}
spec: {clusterQueue: team-a-gpu}
```

## Check admission

For a dedicated RL job, set `openrl.recipe=rl`, `openrl.exclusive=true`
and `openrl.sampler_replicas=2` in client metadata. With a one-GPU
trainer this creates a three-pod group requesting three GPUs. On an idle
four-GPU quota without borrowing or preemption, the first group fits. A
second identical group waits with all three pods gated until quota frees.
Admission reserves quota together. Kubernetes still has to place each
pod, including fitting all GPUs of a multi-device trainer on one node.

```sh
kubectl -n team-a get workloads.openrl.io
kubectl -n team-a get workloads.kueue.x-k8s.io
kubectl -n team-a get pods -l kueue.x-k8s.io/queue-name=training \
  -L kueue.x-k8s.io/pod-group-name,kueue.x-k8s.io/managed
kubectl -n team-a describe localqueue training
```

If pods stay gated without a Kueue Workload, check the pod webhook,
namespace selection and managed label. OpenRL creates queued plugin pods
with the admission gate even when the webhook skips them. Once admitted,
a pending pod's scheduling events show node-label, GPU and host capacity
constraints. GPU pods can enter the queue before any node exists.

* Full fine-tuning defaults to dedicated GPUs in plugin mode. Explicit
  `openrl.exclusive=false` is rejected. GPU time slicing requires a
  separate DRA installation.
* Shared LoRA runtimes use one quota request per worker and can serve many
  adapters. Use dedicated LoRA for group admission. SFT and standalone
  evaluation also use individual quota requests.
* TPU workers still select a whole eligible node. For mixed groups, include
  `google.com/tpu` and the TPU flavor in quota policy. A matching TPU node
  must exist for OpenRL to determine the chip count.
* Device plugins expose counts. The scheduler reports the node, count and
  memory requirement but has no DRA device UUIDs for per-GPU attribution.
