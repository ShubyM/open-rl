# Gang Scheduling with Kueue (Optional)

Kueue is optional. If you do not install Kueue, leave OPEN_RL_KUEUE_QUEUE unset and leave openrl.io/kueue=true off your nodes; OpenRL works out of the box with open-rl-scheduler alone.

Enable Kueue when you want cluster-level queueing, priority ordering, shared quotas across teams, or all-or-nothing gang admission for multi-pod GPU or TPU jobs (such as a dedicated RL trainer and its vLLM samplers). See [Design 019](../designs/019-kueue-gang-scheduling.md) for the full design.

## 1. Install Kueue

Follow the [Kueue installation guide](https://kueue.sigs.k8s.io/docs/installation/) (tested with Kueue v0.21+ on Kubernetes 1.34+ with GA DRA; GKE requires 1.35+ for DRA for GPUs).

Kueue v0.21+ already enables pod and batch/job under integrations.frameworks, turns on the KueueDRAIntegration feature gate, includes non-system namespaces in managedJobsNamespaceSelector, and leaves manageJobsWithoutQueueName set to false. On v0.21+ with GPU DRA clusters, the only required change to kueue-manager-config (controller_manager_config.yaml) is adding resources.deviceClassMappings so Kueue counts DRA gpu.nvidia.com devices as nvidia.com/gpu (TPU-only clusters do not need deviceClassMappings). On older releases (Kueue v0.18+, where the gate was named DynamicResourceAllocation), also confirm pod, batch/job, and that feature gate are enabled.

```bash
CFG="$(kubectl -n kueue-system get cm kueue-manager-config -o jsonpath='{.data.controller_manager_config\.yaml}')"
if grep -q '^resources:' <<< "$CFG"; then
  echo "Add deviceClassMappings under the existing resources block manually" >&2
else
  printf '%s\nresources:\n  deviceClassMappings:\n    - name: nvidia.com/gpu\n      deviceClassNames:\n        - gpu.nvidia.com\n' "$CFG" \
    | kubectl -n kueue-system create cm kueue-manager-config --from-file=controller_manager_config.yaml=/dev/stdin --dry-run=client -o json \
    | kubectl -n kueue-system patch cm kueue-manager-config --type=merge --patch-file=/dev/stdin
  kubectl -n kueue-system rollout restart deployment/kueue-controller-manager
fi
```

Keep manageJobsWithoutQueueName set to false so non-queued pods (including shared 1-GPU FFT, OpenRL control-plane pods, and CPU-only Tinker client jobs) bypass Kueue. Make sure managedJobsNamespaceSelector includes openrl-system and any team namespaces; if openrl-system is excluded, Kueue silently ignores OpenRL pods rather than gating them.

## 2. Label Kueue-Managed Nodes

The scheduler splits nodes strictly on openrl.io/kueue=true. Label your Kueue-managed GPU nodes with both openrl.io/enabled=true and openrl.io/kueue=true, and put those labels on the node pool template so newly scaled or replaced nodes inherit them.

For a Kueue-only cluster running only LoRA, also set OPEN_RL_ENABLE_FFT=false on the API server. For a mixed cluster that keeps shared 1-GPU FFT on separate nodes, leave openrl.io/kueue off the shared-FFT pool and keep only openrl.io/enabled=true there.

```bash
kubectl label node <kueue-gpu-node> openrl.io/enabled=true openrl.io/kueue=true
```

Queued pods require openrl.io/kueue=true and non-queued pods require openrl.io/kueue to be absent. Both stay Pending if no matching node exists.

## 3. Create Kueue Queues

To share one GPU pool across teams with fixed quotas, create one ResourceFlavor and Cohort per hardware type and place each team's ClusterQueue alongside openrl-cq. Below, team-a and team-b each own 2 GPUs on a 4-GPU pool with reclaimWithinCohort enabled, while openrl-cq starts at 0 nominal GPUs so it only borrows idle capacity. Include cpu and memory sized to your 2-GPU slices because OpenRL worker pods request all three (omitting either fails admission with NoMatchingFlavor). Kueue v0.21 removed v1beta1, so use kueue.x-k8s.io/v1beta2.

If you only want a single flat queue for OpenRL, drop the Cohort and team queues and set a nonzero nominalQuota on openrl-cq. To reserve GPUs or cap borrowing inside a Cohort, set nominalQuota or borrowingLimit on openrl-cq. To keep OpenRL strictly inside one team's budget, point a LocalQueue at that team's ClusterQueue (with borrowingLimit set to 0 or no cohortName).

```bash
kubectl apply -f - <<'EOF'
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: { name: kueue-gpu-pool }
spec:
  nodeLabels: { openrl.io/kueue: "true" }
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: Cohort
metadata: { name: shared-gpu-cohort }
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata: { name: openrl-cq }
spec:
  namespaceSelector: {}
  cohortName: shared-gpu-cohort
  preemption: { reclaimWithinCohort: Never, withinClusterQueue: LowerPriority }
  resourceGroups:
    - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
      flavors:
        - name: kueue-gpu-pool
          resources:
            - { name: "cpu", nominalQuota: "0" }
            - { name: "memory", nominalQuota: "0Gi" }
            - { name: "nvidia.com/gpu", nominalQuota: "0" }
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata: { name: openrl-lq, namespace: openrl-system }
spec: { clusterQueue: openrl-cq }
EOF

for team in team-a team-b; do
kubectl apply -f - <<EOF
apiVersion: v1
kind: Namespace
metadata: { name: ${team} }
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata: { name: ${team}-cq }
spec:
  namespaceSelector: {}
  cohortName: shared-gpu-cohort
  preemption: { reclaimWithinCohort: Any, withinClusterQueue: Never }
  resourceGroups:
    - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
      flavors:
        - name: kueue-gpu-pool
          resources:
            - { name: "cpu", nominalQuota: "23" }
            - { name: "memory", nominalQuota: "160Gi" }
            - { name: "nvidia.com/gpu", nominalQuota: "2" }
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata: { name: ${team}-lq, namespace: ${team} }
spec: { clusterQueue: ${team}-cq }
EOF
done
```

### TPU-Only Clusters

For a TPU-only cluster, put `cpu`, `memory`, and `google.com/tpu` in one `resourceGroups` entry under your TPU `ResourceFlavor` (see [Kueue ResourceFlavor concepts](https://kueue.sigs.k8s.io/docs/concepts/resource_flavor/)). If your cluster has only one TPU shape, `nodeLabels: { openrl.io/kueue: "true" }` alone is enough; when multiple TPU shapes share a `ClusterQueue`, add each shape's `gke-tpu-accelerator` and `gke-tpu-topology` labels:

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata:
  name: kueue-tpu-v6e-1
spec:
  nodeLabels:
    openrl.io/kueue: "true"
    cloud.google.com/gke-tpu-accelerator: tpu-v6e-slice
    cloud.google.com/gke-tpu-topology: 1x1
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: openrl-cq
spec:
  namespaceSelector: {}
  resourceGroups:
    - coveredResources: ["cpu", "memory", "google.com/tpu"]
      flavors:
        - name: kueue-tpu-v6e-1
          resources:
            - name: "cpu"
              nominalQuota: "64"
            - name: "memory"
              nominalQuota: "512Gi"
            - name: "google.com/tpu"
              nominalQuota: "4"
```

### Mixed GPU + TPU Clusters

To share one `LocalQueue` (`openrl-lq` -> `openrl-cq`) across GPU and TPU workloads (required for gang-scheduling hybrid GPU+TPU RL jobs):

1. Label both your Kueue GPU and TPU node pools with `openrl.io/enabled=true` and `openrl.io/kueue=true`.
2. Add a `ResourceFlavor` per TPU `(accelerator, topology)` shape and put `google.com/tpu` in a **separate `resourceGroups` entry** on `openrl-cq` (replacing the GPU-only `openrl-cq` above).
3. Size the first `resourceGroups` entry's `cpu` and `memory` quota to include **both** the GPU and TPU nodes, and keep `kueue-gpu-pool` free of GPU-only `nodeLabels` and `nodeTaints` (Kueue injects the assigned flavor's `nodeLabels` and `nodeTaints` onto TPU pods as well when they draw `cpu`/`memory` from it; if you add multiple GPU flavors later, move `["cpu", "memory"]` into its own neutral first `resourceGroups` entry so GPU flavor labels/taints cannot leak onto TPU pods).
4. Use `queueingStrategy: BestEffortFIFO` (the default) so a queued GPU job does not block TPU jobs behind it when TPU `google.com/tpu` quota and shared `cpu`/`memory` quota are free. The snippet below reuses the `kueue-gpu-pool` and `kueue-tpu-v6e-1` `ResourceFlavor`s defined above:

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: openrl-cq
spec:
  queueingStrategy: BestEffortFIFO
  namespaceSelector: {}
  resourceGroups:
    - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
      flavors:
        - name: kueue-gpu-pool
          resources:
            - name: "cpu"
              nominalQuota: "128"
            - name: "memory"
              nominalQuota: "1024Gi"
            - name: "nvidia.com/gpu"
              nominalQuota: "8"
    - coveredResources: ["google.com/tpu"]
      flavors:
        - name: kueue-tpu-v6e-1
          resources:
            - name: "google.com/tpu"
              nominalQuota: "4"
```

## 4. Point the API Server at the LocalQueue

OpenRL routes all queued workers for an installation through one configured queue (and optional OPEN_RL_PRIORITY_CLASS); clients cannot select a queue in request metadata.

```bash
kubectl -n openrl-system set env deploy/open-rl-api-server OPEN_RL_KUEUE_QUEUE=openrl-lq
```

With OPEN_RL_KUEUE_QUEUE set, all exclusive Workloads route through openrl-lq. For RL on Kueue, set openrl.exclusive=true and openrl.recipe=rl so the trainer and its vLLM samplers are admitted together as one PodGroup. Shared LoRA runtimes, SFT jobs, and post-training eval samplers are admitted one pod at a time; shared 1-GPU FFT stays off-queue on the unlabeled pool.

## 5. Preemption and Resume

If team-a holds 2 GPUs and team-b holds 1, a 2-GPU exclusive RL run stays Pending with reason SchedulingGated and 0 GPUs borrowed until both trainer and sampler fit. Once team-a frees its GPUs, OpenRL borrows 2. When team-a and team-b claim all 4 GPUs back, Kueue evicts OpenRL, the scheduler marks its Workloads Failed without respawning blank pods, and pending training or sampling calls raise RequestFailedError (creating a sampling client against a failed gang returns HTTP 410).

Any uncheckpointed step in flight when a worker is lost is discarded. Call save_state to persist weights and optimizer state, track your own step or dataset position in the client, and resume on a fresh PodGroup with create_training_client_from_state_with_optimizer (or create_training_client_from_state for weights only).

```python
meta = {"openrl.exclusive": True, "openrl.recipe": "rl"}
try:
  tc.forward_backward(batch, "cross_entropy").result()
  tc.optim_step(types.AdamParams(learning_rate=1e-4)).result()
  ckpt = tc.save_state(name=f"step-{step}").result().path
except tinker.RequestFailedError:
  tc = sc.create_training_client_from_state_with_optimizer(ckpt, user_metadata=meta).result()
```

## 6. GPU Attachment (DRA and Device Plugin)

The queues, gang admission, and preemption flow above stay the same across GPU allocators because Kueue tracks quota under nvidia.com/gpu. The default DRA deployment (`OPEN_RL_GPU_ALLOCATOR=dra`) uses ResourceClaimTemplate for gpu.nvidia.com, so team pods sharing the same pool need a matching ResourceClaimTemplate and an explicit nvidia.com/gpu NoSchedule toleration on GKE (OpenRL worker pods already include it).

For clusters using a Kubernetes GPU device plugin without DRA, deploy with `OPEN_RL_GPU_ALLOCATOR=device-plugin` (and optional `OPEN_RL_GPU_RESOURCE`, defaulting to `nvidia.com/gpu`) via [k8s/deploy/kueue/README.md](../../k8s/deploy/kueue/README.md). Drop `deviceClassMappings` from Step 1, skip `ResourceClaimTemplate`, and request `nvidia.com/gpu` directly in container resource limits. If the GPU pool carries a taint of its own, let the ResourceFlavor supply the toleration as shown in [Tainted GPU pools](../../k8s/deploy/kueue/README.md#tainted-gpu-pools).

## 7. Verify

```bash
kubectl -n openrl-system get workloads,pods,localqueues
kubectl -n openrl-system get workloads.openrl.io -o custom-columns=NAME:.metadata.name,PHASE:.status.phase,REASON:.status.reason
kubectl get clusterqueues
kubectl -n openrl-system get workloads.kueue.x-k8s.io
```

Queued pods waiting for quota show Pending with reason SchedulingGated until Kueue admits the full gang. To run the full team-a / team-b borrowing, reclaim, and optimizer-resume scenario against a 4-GPU cluster configured as above, run the opt-in E2E test:

```bash
./tests/e2e/run.sh test --namespace openrl-system -- tests/e2e/test_kueue.py -v
```

On a device-plugin cluster, set `OPEN_RL_GPU_ALLOCATOR=device-plugin` in front of that command. The runner then skips the `openrl.io/enabled` node check, and the test's team jobs request `nvidia.com/gpu`.
