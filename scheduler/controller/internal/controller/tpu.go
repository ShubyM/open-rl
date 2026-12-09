package controller

import (
	"context"
	"fmt"
	"maps"
	"math"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	ctrl "sigs.k8s.io/controller-runtime"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// TPU placement uses no DRA. GKE's TPU device plugin puts the chips on the
// node as an extended resource and admits a pod only if it selects the
// node's accelerator and topology labels and requests every chip. A TPU
// worker therefore gets a pod and no claim, holds a whole node, and waits in
// kube-scheduler's queue when no node of its shape is free.
const (
	TPUResource             corev1.ResourceName = "google.com/tpu"
	NodeLabelTPUAccelerator                     = "cloud.google.com/gke-tpu-accelerator"
	NodeLabelTPUTopology                        = "cloud.google.com/gke-tpu-topology"
)

// DefaultTPUMemory is HBM per chip, keyed on the value of the accelerator
// label. A TPU node reports its chips but not their memory.
var DefaultTPUMemory = map[string]int64{
	"tpu-v5-lite-device":   16 * placement.GiB,
	"tpu-v5-lite-podslice": 16 * placement.GiB,
	"tpu-v6e-slice":        32 * placement.GiB,
	"tpu-v5p-slice":        95 * placement.GiB,
	"tpu7x":                192 * placement.GiB,
}

// tpuPool describes a single-host TPU node, or nil for a node with no TPU
// chips or one belonging to a multi-host slice. The chip count is the node's
// allocatable TPU resource (physical chips, which matches logical devices 1:1
// on v5e/v6e; dual-core generations like v5p/tpu7x will need separate chip vs.
// device counts for multi-chip workloads) and the memory per chip is the
// table's entry for the accelerator label; an accelerator the table lacks
// still counts, but sizes nothing. The selector is what a pod must name to be
// admitted onto this node shape.
func tpuPool(node *corev1.Node, memory map[string]int64) *placement.Node {
	chips := node.Status.Allocatable[TPUResource]
	if chips.Sign() <= 0 {
		return nil
	}
	if sliceChips, ok := tpuTopologyChips(node.Labels[NodeLabelTPUTopology]); ok && int64(sliceChips) > chips.Value() {
		// Multi-host TPU slice (e.g. a 2x4 slice of 4-chip hosts): a single-pod
		// Workload cannot claim one host of a multi-host slice.
		return nil
	}
	accelerator := node.Labels[NodeLabelTPUAccelerator]
	selector := map[string]string{}
	for _, label := range []string{NodeLabelTPUAccelerator, NodeLabelTPUTopology} {
		if value, ok := node.Labels[label]; ok {
			selector[label] = value
		}
	}
	return &placement.Node{
		Name:              node.Name,
		Type:              string(openrlv1alpha1.AcceleratorTypeTPU),
		Product:           accelerator,
		DeviceCount:       int(chips.Value()),
		DeviceMemoryBytes: memory[accelerator],
		Selector:          selector,
		WholeNode:         true,
	}
}

// tpuTopologyChips parses a GKE TPU topology label (e.g. "2x2", "2x4",
// "2x2x1") into the total chip count of the slice.
func tpuTopologyChips(topology string) (int, bool) {
	parts := strings.Split(strings.ToLower(topology), "x")
	if len(parts) < 2 {
		return 0, false
	}
	total := 1
	for _, part := range parts {
		n, err := strconv.Atoi(part)
		if err != nil || n <= 0 || n > math.MaxInt/total {
			return 0, false
		}
		total *= n
	}
	return total, true
}

// placeTPU drives one TPU worker: no claim and no ledger seat, only its pod.
func (r *WorkloadReconciler) placeTPU(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (ctrl.Result, error) {
	scope := &placementScope{worker: worker, request: request, fleet: fleet, podName: workerPodName(worker)}
	for _, phase := range []placementPhase{
		r.validatePlacement,
		r.resolvePlacementPod,
		r.ensureTPUPod,
		r.reportPlacement,
	} {
		outcome, err := phase(ctx, scope)
		if err != nil || outcome.done {
			return outcome.result, err
		}
	}
	return ctrl.Result{}, nil
}

// ensureTPUPod creates the worker's pod on the smallest node shape that
// holds it. kube-scheduler finds a free node of that shape or leaves the pod
// pending.
func (r *WorkloadReconciler) ensureTPUPod(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	if scope.pod != nil {
		return placementPhaseResult{}, nil
	}
	shape := tpuShape(scope.request, scope.fleet)
	if shape == nil {
		detail := ""
		if scope.request.HostRequestBytes > 0 && tpuHasDeviceFit(scope.request, scope.fleet) {
			detail = fmt.Sprintf("needs %dGi host memory; no TPU node has enough available host memory",
				placement.CeilGiB(scope.request.HostRequestBytes))
		}
		reason := placement.Explain(scope.request, scope.fleet, detail)
		if r.expired(scope.worker) {
			return placementPhaseResult{done: true}, r.fail(ctx, scope.worker, "Unsatisfiable", reason)
		}
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.markPending(ctx, scope.worker, reason)
	}
	pod, err := r.basePod(scope.worker, scope.podName, nil)
	if err == nil {
		attachTPUChips(pod, scope.worker, shape)
	}
	if err := r.submitPod(ctx, scope.worker, scope.podName, pod, err); err != nil {
		return placementPhaseResult{}, err
	}
	return placementPhaseResult{done: true}, r.patchStatus(ctx, scope.worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePlacing
		status.PodName = scope.podName
		status.Reason = "PodCreated"
	})
}

// tpuShape is the smallest TPU node that holds the request's accelerator and
// host memory, standing for every node of its shape: least memory per chip,
// then fewest chips. Nil when no node holds it.
func tpuShape(request placement.Request, fleet *placement.Fleet) *placement.Node {
	var best *placement.Node
	for _, node := range fleet.Nodes {
		if !node.Serves(request) || request.DevicesOn(node) == 0 || !tpuHostFits(request, node) {
			continue
		}
		if best == nil || tpuShapeLess(node, best) {
			best = node
		}
	}
	return best
}

// tpuHostFits reports whether the node's available host memory (excluding
// foreign system pods) holds the worker's host-memory request. A node
// reporting no allocatable memory skips the check, matching GPU placement.
func tpuHostFits(request placement.Request, node *placement.Node) bool {
	return node.HostMemoryBytes <= 0 || node.HostReservedBytes+request.HostRequestBytes <= node.HostMemoryBytes
}

// tpuHasDeviceFit reports whether any TPU node satisfies the request's role,
// chip count, and accelerator memory, regardless of host memory.
func tpuHasDeviceFit(request placement.Request, fleet *placement.Fleet) bool {
	for _, node := range fleet.Nodes {
		if node.Serves(request) && request.DevicesOn(node) > 0 {
			return true
		}
	}
	return false
}

func tpuShapeLess(a, b *placement.Node) bool {
	if a.DeviceMemoryBytes != b.DeviceMemoryBytes {
		return a.DeviceMemoryBytes < b.DeviceMemoryBytes
	}
	if a.DeviceCount != b.DeviceCount {
		return a.DeviceCount < b.DeviceCount
	}
	return a.Name < b.Name
}

// attachTPUChips requests every chip of the node shape on the worker
// container and selects that shape's nodes.
func attachTPUChips(pod *corev1.Pod, worker *openrlv1alpha1.Workload, shape *placement.Node) {
	pod.Spec.NodeSelector = maps.Clone(shape.Selector)
	chips := *resource.NewQuantity(int64(shape.DeviceCount), resource.DecimalSI)
	name := workerContainerName(worker)
	for i := range pod.Spec.Containers {
		c := &pod.Spec.Containers[i]
		if c.Name != name {
			continue
		}
		if c.Resources.Requests == nil {
			c.Resources.Requests = corev1.ResourceList{}
		}
		if c.Resources.Limits == nil {
			c.Resources.Limits = corev1.ResourceList{}
		}
		c.Resources.Requests[TPUResource] = chips
		c.Resources.Limits[TPUResource] = chips
	}
}
