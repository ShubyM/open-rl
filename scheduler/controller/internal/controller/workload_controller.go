package controller

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// WorkloadReconciler places each worker on whole devices or a shared DRA
// claim. Only the latter needs CAS-arbitrated seats on a ClaimLedger.
type WorkloadReconciler struct {
	client.Client
	Recorder record.EventRecorder

	// Namespace is where workers, claims and pods live.
	Namespace string
	// DeviceClass is the DRA DeviceClass generated claims request.
	DeviceClass string
	// DeviceDriver is the driver publishing the ResourceSlices, and the CEL
	// domain its capacities live under. Distinct from DeviceClass in principle,
	// identical for NVIDIA's driver.
	DeviceDriver string
	// GPUResource switches dedicated GPUs from DRA to a device plugin.
	// GPUMemoryLabel optionally enforces each node's minimum memory per GPU in MiB.
	GPUResource    corev1.ResourceName
	GPUMemoryLabel string
	// RequiredQueue pins this namespace to a LocalQueue when configured.
	RequiredQueue string
	// TPUMemory is the memory per TPU chip by the node's accelerator label.
	// TPU workloads use no DRA: their pods request a node's chips from GKE's
	// TPU device plugin.
	TPUMemory map[string]int64
	// RetryInterval is how often a worker that could not be placed is retried.
	RetryInterval time.Duration
	// PlacementTimeout is how long a worker may go unplaced before the request
	// is declared unsatisfiable. Without it an impossible request waits
	// forever, indistinguishable from one that is merely queued.
	PlacementTimeout time.Duration
	// PlacementStrategy orders the two placement moves; the zero value reads
	// as binpack.
	PlacementStrategy placement.Strategy
	// MaxSeatsPerClaim caps how many workers share one claim; zero means no
	// limit, one is exclusive placement. A worker that finds every eligible
	// ledger at the limit cuts its own claim and, if no device is free, waits
	// on capacity like any other: Pending until one is added or a seat
	// frees, Failed if PlacementTimeout runs out first. It bounds a
	// time-sliced step at the limit times the single-worker time, and it
	// turns a full fleet into standing claims an autoscaler can see.
	MaxSeatsPerClaim int
	// MaxConcurrentReconciles is how many workers place at once.
	MaxConcurrentReconciles int

	// reader bypasses the informer cache for fleet claims/ledgers and
	// read-modify-write paths (seat CAS and claim adoption). Nil (in tests)
	// falls back to the regular client.
	reader client.Reader
}

// fleetReader is the consistent reader for fleet state.
func (r *WorkloadReconciler) fleetReader() client.Reader {
	if r.reader != nil {
		return r.reader
	}
	return r.Client
}

// +kubebuilder:rbac:groups=openrl.io,resources=workloads,verbs=get;list;watch;update;patch
// +kubebuilder:rbac:groups=openrl.io,resources=workloads/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=openrl.io,resources=claimledgers,verbs=get;list;watch;create;update;delete
// +kubebuilder:rbac:groups=resource.k8s.io,resources=resourceclaims,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups=resource.k8s.io,resources=resourceclaimtemplates,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups=resource.k8s.io,resources=resourceslices,verbs=get;list;watch
// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups=core,resources=nodes,verbs=get;list;watch
// +kubebuilder:rbac:groups=core,resources=events,verbs=create;patch
// +kubebuilder:rbac:groups=coordination.k8s.io,resources=leases,verbs=get;list;watch;create;update;patch;delete

// Reconcile places one worker, deciding against a fresh read of the fleet.
func (r *WorkloadReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	// The pod informer also sees pods in other namespaces in DRA mode.
	if req.Namespace != r.Namespace {
		return ctrl.Result{}, nil
	}
	// Read through the consistent reader: deciding against a stale copy of
	// your own status is how seats get handed out twice.
	var worker openrlv1alpha1.Workload
	if err := r.fleetReader().Get(ctx, req.NamespacedName, &worker); err != nil {
		if apierrors.IsNotFound(err) {
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}
	if !worker.DeletionTimestamp.IsZero() {
		return r.teardown(ctx, &worker)
	}
	// The finalizer is the seat guarantee: teardown releases the ledger seat
	// only after the pod is verifiably gone, so the CR must outlive its pod
	// or the seat frees while the process still holds the device.
	// Patch only metadata.finalizers (not a full Update): Go's resource.Quantity
	// canonicalizes values like "24576Mi" to "24Gi" on round-trip, which would
	// trip the CRD's CEL immutability rule on spec.accelerator.
	if before := worker.DeepCopy(); controllerutil.AddFinalizer(&worker, workerFinalizer) {
		if err := r.Patch(ctx, &worker, client.MergeFromWithOptions(before, client.MergeFromWithOptimisticLock{})); err != nil {
			return ctrl.Result{}, err
		}
	}

	// The placement spec is immutable, so invalid requests fail before any
	// pod or fleet reads.
	request := requestFrom(&worker)
	if err := r.validateWorkerSpec(&worker, request); err != nil {
		return ctrl.Result{}, r.fail(ctx, &worker, "InvalidSpec", err.Error())
	}
	if err := validateTemplate(&worker); err != nil {
		return ctrl.Result{}, r.fail(ctx, &worker, "InvalidTemplate", err.Error())
	}

	podName := workerPodName(&worker)
	pod, done, err := r.resolveWorkerPod(ctx, &worker, podName)
	if done || err != nil {
		return ctrl.Result{}, err
	}

	// Plugin GPUs need no inventory, even when the pool is scaled to zero.
	// In DRA mode, keep reading the fleet for existing pods (including TPU) so
	// reportPlacement retains NoCapacity / WaitingForCapacity diagnostics.
	// In plugin mode, TPU discovery runs in createExclusivePod after handleLostPod.
	tpu := acceleratorType(&worker) == openrlv1alpha1.AcceleratorTypeTPU
	request.MaxSeats = r.MaxSeatsPerClaim
	scope := &placementScope{worker: &worker, request: request, podName: podName, pod: pod}
	if r.GPUResource == "" {
		fleet, err := r.readFleet(ctx)
		if err != nil {
			return ctrl.Result{}, fmt.Errorf("cannot read the fleet: %w", err)
		}
		scope.fleet = fleetForWorkload(fleet, worker.Spec.QueueName != "", request.Type)
	}
	if tpu || !request.Shareable {
		return r.placeExclusive(ctx, scope)
	}
	if r.GPUResource != "" {
		if pod != nil {
			// Keep observing a shared pod started before switching to device-plugin mode.
			scope.claimName = pod.Labels[LabelClaim]
			return r.reportPlacement(ctx, scope)
		}
		return r.rejectNewWorker(ctx, scope, "GPU time slicing requires DRA. Set openrl.exclusive=true for device-plugin workers")
	}
	scope.claimName = worker.Status.ClaimName
	return r.placeShared(ctx, scope)
}

func (r *WorkloadReconciler) validateWorkerSpec(worker *openrlv1alpha1.Workload, request placement.Request) error {
	if request.Memory <= 0 {
		return fmt.Errorf("spec.accelerator.memory must be a positive quantity")
	}
	if !worker.Spec.Exclusive && (worker.Spec.QueueName != "" || worker.Spec.PodGroup != "") {
		return fmt.Errorf("queueName and podGroup require exclusive: true")
	}
	if worker.Spec.PodGroup != "" {
		if worker.Spec.QueueName == "" {
			return fmt.Errorf("spec.podGroup requires spec.queueName")
		}
		if worker.Spec.PodGroupSize < 2 {
			return fmt.Errorf("spec.podGroup requires spec.podGroupSize >= 2")
		}
	}
	return nil
}

func clearPlacement(status *openrlv1alpha1.WorkloadStatus) {
	status.ClaimName, status.NodeName, status.GPUUUIDs, status.DeviceCount, status.MemoryPerDevice = "", "", nil, 0, ""
}

func (r *WorkloadReconciler) failCleared(ctx context.Context, worker *openrlv1alpha1.Workload, reason, message string) error {
	if r.Recorder != nil {
		r.Recorder.Event(worker, corev1.EventTypeWarning, reason, message)
	}
	return r.patchStatus(ctx, worker, func(s *openrlv1alpha1.WorkloadStatus) {
		s.Phase, s.Reason = openrlv1alpha1.PhaseFailed, message
		clearPlacement(s)
		setCondition(s, metav1.ConditionFalse, reason, message)
	})
}

func isTerminalPod(pod *corev1.Pod) bool {
	return pod != nil && (pod.Status.Phase == corev1.PodFailed || pod.Status.Phase == corev1.PodSucceeded)
}

// deleteUnboundPod decides on the live pod. The resourceVersion precondition
// makes the delete lose to a concurrent bind.
func (r *WorkloadReconciler) deleteUnboundPod(ctx context.Context, worker *openrlv1alpha1.Workload, podName string) error {
	pod, err := r.readPod(ctx, r.fleetReader(), podName)
	if err != nil || pod == nil {
		return err
	}
	if !metav1.IsControlledBy(pod, worker) || pod.Spec.NodeName != "" || !pod.DeletionTimestamp.IsZero() || isTerminalPod(pod) {
		return nil
	}
	return r.deletePodVersion(ctx, pod)
}

func (r *WorkloadReconciler) deletePodVersion(ctx context.Context, pod *corev1.Pod) error {
	return client.IgnoreNotFound(r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID, ResourceVersion: &pod.ResourceVersion}))
}

// neverRespawns covers stateful trainers and non-retriable PodGroup members.
func neverRespawns(worker *openrlv1alpha1.Workload) bool {
	return worker.Spec.Role == openrlv1alpha1.RoleTrainer || worker.Spec.PodGroup != ""
}

// rejectNewWorker fails a worker this installation will not start. A pod the
// cache has not caught up with means the worker already started, so keep it.
func (r *WorkloadReconciler) rejectNewWorker(ctx context.Context, scope *placementScope, message string) (ctrl.Result, error) {
	live, err := r.readPod(ctx, r.fleetReader(), scope.podName)
	if err != nil {
		return ctrl.Result{}, err
	}
	if live != nil {
		return ctrl.Result{RequeueAfter: r.RetryInterval}, nil
	}
	return ctrl.Result{}, r.failCleared(ctx, scope.worker, "InvalidSpec", message)
}

// handleLostPod fails stateful trainers and non-retriable PodGroup members on
// preemption or pod deletion instead of respawning them.
func (r *WorkloadReconciler) handleLostPod(ctx context.Context, worker *openrlv1alpha1.Workload, pod *corev1.Pod, podName string) (bool, ctrl.Result, error) {
	if !neverRespawns(worker) {
		return false, ctrl.Result{}, nil
	}
	hasPlacement := worker.Status.NodeName != "" || worker.Status.ClaimName != "" ||
		worker.Status.DeviceCount != 0 || worker.Status.MemoryPerDevice != ""
	needsConfirm := pod == nil && ((worker.Status.Phase == openrlv1alpha1.PhaseFailed && hasPlacement) ||
		(worker.Status.Phase != openrlv1alpha1.PhaseFailed && lostPodReason(worker, nil) != ""))
	if needsConfirm {
		// findPod reads the cached informer; confirm NotFound against the API server before failing or clearing.
		if live, err := r.readPod(ctx, r.fleetReader(), podName); err != nil {
			return true, ctrl.Result{}, err
		} else if live != nil {
			return true, ctrl.Result{RequeueAfter: r.RetryInterval}, nil
		}
	}
	if worker.Status.Phase == openrlv1alpha1.PhaseFailed {
		if (pod == nil || (r.pluginGPU(worker) && isTerminalPod(pod))) && hasPlacement {
			return true, ctrl.Result{}, r.patchStatus(ctx, worker, clearPlacement)
		}
		// This worker never recovers, so its unbound pod must not bind later.
		if pod != nil && pod.Spec.NodeName == "" {
			return true, ctrl.Result{}, r.deleteUnboundPod(ctx, worker, podName)
		}
		return true, ctrl.Result{}, nil
	}
	reason := lostPodReason(worker, pod)
	if reason == "" && pod != nil && pod.Status.Phase != corev1.PodFailed && pod.Status.Phase != corev1.PodSucceeded && pod.Spec.NodeName != "" {
		var node corev1.Node
		err := r.Get(ctx, types.NamespacedName{Name: pod.Spec.NodeName}, &node)
		if err != nil && !apierrors.IsNotFound(err) {
			return true, ctrl.Result{}, fmt.Errorf("read node %s: %w", pod.Spec.NodeName, err)
		}
		if apierrors.IsNotFound(err) {
			if liveErr := r.fleetReader().Get(ctx, types.NamespacedName{Name: pod.Spec.NodeName}, &node); liveErr == nil {
				// DRA scopes the Node cache to openrl.io/enabled=true, so only a still-labeled node is cache lag.
				// Plugin mode caches all nodes, so any live node absent from cache is cache lag.
				if r.GPUResource != "" || node.Labels[NodeLabelEnabled] == "true" {
					return true, ctrl.Result{RequeueAfter: r.RetryInterval}, nil
				}
			} else if !apierrors.IsNotFound(liveErr) {
				return true, ctrl.Result{}, fmt.Errorf("read node %s: %w", pod.Spec.NodeName, liveErr)
			} else {
				reason = fmt.Sprintf("node %s no longer exists", pod.Spec.NodeName)
			}
		}
	}
	if reason != "" {
		if pod != nil {
			return true, ctrl.Result{}, r.fail(ctx, worker, "Preempted", reason)
		}
		return true, ctrl.Result{}, r.failCleared(ctx, worker, "Preempted", reason)
	}
	return false, ctrl.Result{}, nil
}

func (r *WorkloadReconciler) handleSchedulingGates(ctx context.Context, worker *openrlv1alpha1.Workload, pod *corev1.Pod, podName string) (bool, ctrl.Result, error) {
	if pod == nil || len(pod.Spec.SchedulingGates) == 0 {
		return false, ctrl.Result{}, nil
	}
	reason := "SchedulingGated: " + pod.Spec.SchedulingGates[0].Name
	if worker.Spec.QueueName != "" && slices.Contains(pod.Spec.SchedulingGates, corev1.PodSchedulingGate{Name: kueueAdmissionGate}) {
		reason = "SchedulingGated: waiting for admission on " + worker.Spec.QueueName
	}
	return true, ctrl.Result{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePending
		status.PodName = podName
		status.Reason = reason
		setCondition(status, metav1.ConditionFalse, "SchedulingGated", reason)
	})
}

// Exclusive GPU and TPU workers share one pod lifecycle. Only creation
// depends on how the cluster allocates the accelerator.
func (r *WorkloadReconciler) placeExclusive(ctx context.Context, scope *placementScope) (ctrl.Result, error) {
	worker, pod, podName := scope.worker, scope.pod, scope.podName
	if handled, res, err := r.handleLostPod(ctx, worker, pod, podName); handled {
		return res, err
	}
	if pod == nil {
		// The required queue can change across restarts, so only new pods are held to it.
		if r.RequiredQueue != "" && worker.Spec.QueueName != r.RequiredQueue {
			return r.rejectNewWorker(ctx, scope, fmt.Sprintf("spec.queueName must be %q for this namespace", r.RequiredQueue))
		}
		return r.createExclusivePod(ctx, scope)
	}
	if handled, res, err := r.handleSchedulingGates(ctx, worker, pod, podName); handled {
		return res, err
	}
	scope.claimName = generatedClaimName(pod)
	scope.deleteOnTimeout = neverRespawns(worker)
	return r.reportPlacement(ctx, scope)
}

func (r *WorkloadReconciler) createExclusivePod(ctx context.Context, scope *placementScope) (ctrl.Result, error) {
	worker, request := scope.worker, scope.request
	pod, err := r.basePod(worker, scope.podName)
	if err != nil {
		return ctrl.Result{}, r.fail(ctx, worker, "TemplateError", err.Error())
	}
	switch {
	case acceleratorType(worker) == openrlv1alpha1.AcceleratorTypeTPU:
		if scope.fleet == nil {
			fleet, err := r.readFleet(ctx)
			if err != nil {
				if r.GPUResource != "" && apierrors.IsForbidden(err) {
					return ctrl.Result{}, r.fail(ctx, worker, "Forbidden", "TPU placement requires permission to list pods across namespaces")
				}
				return ctrl.Result{}, fmt.Errorf("cannot read the fleet: %w", err)
			}
			scope.fleet = fleetForWorkload(fleet, worker.Spec.QueueName != "", request.Type)
		}
		shape := tpuShape(request, scope.fleet)
		if shape == nil {
			detail := ""
			if request.HostRequestBytes > 0 && tpuHasDeviceFit(request, scope.fleet) {
				detail = fmt.Sprintf("needs %dGi host memory; no TPU node has enough available host memory", placement.CeilGiB(request.HostRequestBytes))
			}
			return r.waitForCapacity(ctx, scope, detail)
		}
		attachTPUChips(pod, worker, shape)
	case r.GPUResource != "":
		requestDevices(workerContainer(pod, worker), r.GPUResource, max(1, request.Devices))
	default:
		if outcome, err := r.ensureClaimTemplate(ctx, scope); err != nil || outcome.done {
			return outcome.result, err
		}
		attachClaimTemplate(pod, worker, claimNameFor(worker))
		preferTightFit(pod, scope)
	}
	return r.submitPod(ctx, scope, pod)
}

func (r *WorkloadReconciler) ensureClaimTemplate(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	worker, request, fleet := scope.worker, scope.request, scope.fleet
	templateName := claimNameFor(worker)
	var existing resourcev1.ResourceClaimTemplate
	err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: templateName}, &existing)
	if err == nil {
		if existing.DeletionTimestamp == nil {
			return placementPhaseResult{}, nil
		}
		reason := fmt.Sprintf("WaitingForPredecessorClaim: claim template %s is still terminating", templateName)
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase, status.Reason = openrlv1alpha1.PhasePending, reason
			setCondition(status, metav1.ConditionFalse, "WaitingForPredecessorClaim", reason)
		})
	}
	if !apierrors.IsNotFound(err) {
		return placementPhaseResult{}, fmt.Errorf("read claim template %s: %w", templateName, err)
	}
	tiers := placement.Tiers(request, placement.Catalog(fleet, request))
	if len(tiers) == 0 {
		res, err := r.waitForCapacity(ctx, scope, "")
		return placementPhaseResult{done: true, result: res}, err
	}
	tmpl, err := r.buildClaimTemplate(worker, templateName, tiers)
	if err != nil {
		return placementPhaseResult{}, err
	}
	if err := r.Create(ctx, tmpl); err != nil && !apierrors.IsAlreadyExists(err) {
		return placementPhaseResult{}, fmt.Errorf("create claim template %s: %w", templateName, err)
	}
	return placementPhaseResult{}, nil
}

func (r *WorkloadReconciler) waitForCapacity(ctx context.Context, scope *placementScope, detail string) (ctrl.Result, error) {
	reason := placement.Explain(scope.request, scope.fleet, detail)
	if r.expired(scope.worker) {
		return ctrl.Result{}, r.fail(ctx, scope.worker, "Unsatisfiable", reason)
	}
	return ctrl.Result{RequeueAfter: r.RetryInterval}, r.markPending(ctx, scope.worker, reason)
}

func generatedClaimName(pod *corev1.Pod) string {
	for _, st := range pod.Status.ResourceClaimStatuses {
		if st.Name == podClaimName && st.ResourceClaimName != nil && *st.ResourceClaimName != "" {
			return *st.ResourceClaimName
		}
	}
	return ""
}

type placementScope struct {
	worker  *openrlv1alpha1.Workload
	request placement.Request
	fleet   *placement.Fleet

	pod       *corev1.Pod
	podName   string
	claimName string

	deleteOnTimeout bool
}

type placementPhaseResult struct {
	done   bool
	result ctrl.Result
}

type placementPhase func(context.Context, *placementScope) (placementPhaseResult, error)

// Only shared GPU workers repair, move and book ledger seats.
func (r *WorkloadReconciler) placeShared(ctx context.Context, scope *placementScope) (ctrl.Result, error) {
	for _, phase := range []placementPhase{
		r.repairPlacementAssignment,
		r.applyPlacementFallbacks,
		r.ensurePlacementClaim,
		r.reconcilePlacementPod,
	} {
		outcome, err := phase(ctx, scope)
		if err != nil || outcome.done {
			return outcome.result, err
		}
	}
	return r.reportPlacement(ctx, scope)
}

func (r *WorkloadReconciler) repairPlacementAssignment(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	worker := scope.worker
	logger := log.FromContext(ctx)

	if scope.pod != nil && scope.pod.Labels[LabelClaim] != "" && scope.pod.Labels[LabelClaim] != scope.claimName {
		// The running pod is the truth; adopting it recovers from a restart
		// that lost an unpatched status.
		scope.claimName = scope.pod.Labels[LabelClaim]
	}
	if scope.claimName != "" {
		if _, live := scope.fleet.Claims[scope.claimName]; !live {
			// The fleet is read from the cache and can lag a claim created
			// last pass. Confirm first, or a false "gone" deletes a live claim.
			if r.claimExists(ctx, scope.claimName) {
				return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, nil
			}
			// The ledger can outlive its claim, and a booking held there would
			// count against the node's host memory forever.
			logger.Info("assigned claim no longer exists; releasing the seat and re-placing", "claim", scope.claimName, "worker", worker.Name)
			if err := r.releaseSeatAndReclaim(ctx, scope.claimName, worker.Name); err != nil {
				return placementPhaseResult{}, err
			}
			scope.claimName = ""
			// Record the loss now. A re-cut reuses the claim's name, and the
			// later Pending or Failed patches touch neither claim nor node,
			// so this is the only transition that releases the placement.
			if err := r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
				status.Phase = openrlv1alpha1.PhasePending
				status.ClaimName, status.AssignmentID, status.NodeName = "", "", ""
				status.Reason = "ReplacingLostClaim: the assigned claim no longer exists"
			}); err != nil {
				return placementPhaseResult{}, err
			}
		}
	}
	// One seat per worker. Any other seat under this name is stale, left by
	// a lost status write after a move or by an earlier workload with the
	// same name.
	seated, err := r.seatedClaims(ctx, r.Client, worker.Name)
	if err != nil {
		return placementPhaseResult{}, err
	}
	for _, stray := range seated {
		if stray == scope.claimName {
			continue
		}
		// Unassigned but seated on our own claim means the status write
		// after the cut was lost. The re-cut below adopts it, so leave it.
		if scope.claimName == "" && stray == claimNameFor(worker) {
			continue
		}
		logger.Info("releasing a stray seat", "claim", stray, "worker", worker.Name)
		if err := r.releaseSeatAndReclaim(ctx, stray, worker.Name); err != nil {
			return placementPhaseResult{}, err
		}
	}
	return placementPhaseResult{}, nil
}

// claimExists reads one claim past the cache. Terminating counts as gone.
func (r *WorkloadReconciler) claimExists(ctx context.Context, claimName string) bool {
	var claim resourcev1.ResourceClaim
	err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: claimName}, &claim)
	return err == nil && claim.DeletionTimestamp == nil
}

func (r *WorkloadReconciler) applyPlacementFallbacks(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	abandoned, err := r.abandonWedgedClaim(ctx, scope.worker, scope.fleet, scope.claimName, scope.pod)
	if err != nil {
		return placementPhaseResult{}, err
	}
	if abandoned {
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, nil
	}

	scope.claimName, err = r.fallBackToSharing(ctx, scope.worker, scope.request, scope.fleet, scope.claimName, scope.pod)
	return placementPhaseResult{}, err
}

func (r *WorkloadReconciler) ensurePlacementClaim(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	worker := scope.worker
	if scope.claimName == "" {
		claim, seat, verb, err := r.assign(ctx, worker, scope.request, scope.fleet)
		if errors.Is(err, errClaimTerminating) {
			// This is a wait, not a capacity verdict, so the placement
			// timeout does not apply.
			reason := "WaitingForPredecessorClaim: " + err.Error()
			return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
				status.Phase, status.Reason = openrlv1alpha1.PhasePending, reason
				setCondition(status, metav1.ConditionFalse, "WaitingForPredecessorClaim", reason)
			})
		}
		if err != nil {
			return placementPhaseResult{}, err
		}
		if claim == nil {
			reason := placement.Explain(scope.request, scope.fleet, "")
			if r.expired(worker) {
				return placementPhaseResult{done: true}, r.fail(ctx, worker, "Unsatisfiable", reason)
			}
			return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.markPending(ctx, worker, reason)
		}
		scope.claimName = claim.Name

		return placementPhaseResult{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.ClaimName = scope.claimName
			status.AssignmentID = seat.AssignmentID
			status.Reason = verb
		})
	}
	// Adopt the recorded seat. This also heals a retained or pod-adopted claim.
	_, seat, err := r.ensureSeat(ctx, scope.claimName, newSeat(worker, scope.request), true)
	if err == errBookingContended {
		reason := "SeatLost: the ledger is contended; the booking will be retried"
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.markPending(ctx, worker, reason)
	}
	if err != nil {
		return placementPhaseResult{}, err
	}
	if worker.Status.AssignmentID == seat.AssignmentID && worker.Status.ClaimName == scope.claimName {
		return placementPhaseResult{}, nil
	}
	return placementPhaseResult{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.ClaimName = scope.claimName
		status.AssignmentID = seat.AssignmentID
	})
}

func (r *WorkloadReconciler) reconcilePlacementPod(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	worker := scope.worker
	if scope.pod != nil && scope.pod.Labels[LabelClaim] != "" && scope.pod.Labels[LabelClaim] != scope.claimName {
		// A pod's spec.resourceClaims is immutable, so a re-placed worker's
		// old pod can never reach the new claim: delete it and rebuild next pass.
		log.FromContext(ctx).Info("pod is bound to a stale claim; recreating it", "pod", scope.podName, "was", scope.pod.Labels[LabelClaim], "now", scope.claimName, "worker", worker.Name)
		if err := r.Delete(ctx, scope.pod); err != nil && !apierrors.IsNotFound(err) {
			return placementPhaseResult{}, err
		}
		return placementPhaseResult{done: true}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.ClaimName = scope.claimName
			status.Reason = "RecreatingPodOnNewClaim"
		})
	}

	if scope.pod != nil {
		return placementPhaseResult{}, nil
	}
	pod, err := r.basePod(worker, scope.podName)
	if err != nil {
		return placementPhaseResult{done: true}, r.fail(ctx, worker, "TemplateError", err.Error())
	}
	attachClaim(pod, worker, scope.claimName)
	attachTimeSliceGroup(pod, worker, scope.claimName)
	pod.Labels[LabelClaim] = scope.claimName
	preferTightFit(pod, scope)
	res, err := r.submitPod(ctx, scope, pod)
	return placementPhaseResult{done: true, result: res}, err
}

func (r *WorkloadReconciler) reportPlacement(ctx context.Context, scope *placementScope) (ctrl.Result, error) {
	if reason := unschedulableMessage(scope.pod); reason != "" {
		if scope.fleet != nil {
			reason = placement.Explain(scope.request, scope.fleet, reason)
		}
		if !isSchedulingGated(scope.worker) && r.expired(scope.worker) {
			// The cached pod can lag a bind, and a failed trainer does not recover.
			live, err := r.readPod(ctx, r.fleetReader(), scope.podName)
			if err != nil {
				return ctrl.Result{}, err
			}
			if live == nil || unschedulableMessage(live) == "" {
				return ctrl.Result{RequeueAfter: r.RetryInterval}, nil
			}
			// Delete first. A bind in between fails the delete, so the worker
			// keeps running instead of being marked Failed while it holds GPUs.
			if scope.deleteOnTimeout && metav1.IsControlledBy(live, scope.worker) {
				if err := r.deletePodVersion(ctx, live); apierrors.IsConflict(err) {
					return ctrl.Result{RequeueAfter: r.RetryInterval}, nil
				} else if err != nil {
					return ctrl.Result{}, err
				}
			}
			return ctrl.Result{}, r.fail(ctx, scope.worker, "Unschedulable", reason)
		}
		return ctrl.Result{RequeueAfter: r.RetryInterval}, r.patchStatus(ctx, scope.worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePending
			status.ClaimName, status.PodName, status.Reason = scope.claimName, scope.podName, reason
			setCondition(status, metav1.ConditionFalse, "Unschedulable", reason)
		})
	}
	return ctrl.Result{}, r.reportPod(ctx, scope)
}

// resolveWorkerPod fetches the worker's pod and checks it belongs to this
// worker. A pod with this name but another worker's label is a naming
// collision: the workload is marked Failed and the pod is left alone. A pod
// owned by an earlier incarnation of this worker is deleted, because its
// seat and assignment belonged to the old CR; the next pass creates a fresh
// one. The boolean reports whether this reconcile is complete.
func (r *WorkloadReconciler) resolveWorkerPod(ctx context.Context, worker *openrlv1alpha1.Workload, podName string) (*corev1.Pod, bool, error) {
	pod, err := r.findPod(ctx, podName)
	if err != nil || pod == nil {
		return nil, false, err
	}
	if pod.Labels[LabelWorker] != "" && pod.Labels[LabelWorker] != sanitizeLabel(worker.Name) {
		return nil, true, r.fail(ctx, worker, "PodConflict",
			fmt.Sprintf("pod %s belongs to worker %s", podName, pod.Labels[LabelWorker]))
	}
	if owner := metav1.GetControllerOf(pod); owner != nil && owner.UID != worker.UID {
		log.FromContext(ctx).Info("pod belongs to a previous incarnation; replacing it", "pod", podName, "worker", worker.Name)
		if err := r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID}); err != nil && !apierrors.IsNotFound(err) {
			return nil, true, err
		}
		// No requeue: the deletion event re-enqueues through Owns.
		return nil, true, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.Reason = "ReplacingPredecessorPod"
		})
	}
	return pod, false, nil
}

// wedgeGracePeriod is how long an *allocated* claim's pod may sit
// unschedulable before the claim is declared wedged and abandoned. Not an
// autoscaler wait: it only distinguishes a stuck pod from pod-turnover
// transients -- a terminating predecessor holds its memory request until it
// is gone, and abandoning an allocated claim over that would churn a GPU.
// The pending-claim fallback takes the same verdict with no debounce: a
// misread there costs a detour onto a shared seat, not a freed device.
const wedgeGracePeriod = 2 * time.Minute

// abandonWedgedClaim frees a worker whose *allocated* claim can no longer
// host its pod. The claim pins one node; if kube-scheduler has refused the
// pod there past the wedge grace (host memory taken between pod
// incarnations, the node gone -- Spot preemption), nothing else can unpin
// it. The pod never started, so no process holds the device: delete the pod
// and claim, free the seat, clear the assignment, and the next pass starts
// over with fresh tiers.
func (r *WorkloadReconciler) abandonWedgedClaim(ctx context.Context, worker *openrlv1alpha1.Workload, fleet *placement.Fleet, claimName string, pod *corev1.Pod) (bool, error) {
	if claimName == "" || pod == nil {
		return false, nil
	}
	if claim := fleet.Claims[claimName]; claim == nil || !claim.Allocated() {
		return false, nil // pending claims are fallBackToSharing's to handle
	}
	stuck := unschedulableSince(pod)
	if stuck.IsZero() || time.Since(stuck) < wedgeGracePeriod {
		return false, nil
	}

	log.FromContext(ctx).Info("abandoning a wedged allocated claim",
		"worker", worker.Name, "claim", claimName, "unschedulable", time.Since(stuck).Round(time.Second), "detail", unschedulableMessage(pod))
	if err := r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID}); err != nil && !apierrors.IsNotFound(err) {
		return false, err
	}
	// releaseSeatAndReclaim deletes the claim only when this was its last
	// seat: a shared claim still backs its co-tenants, who lose nothing but us.
	if err := r.releaseSeatAndReclaim(ctx, claimName, worker.Name); err != nil {
		return false, err
	}
	return true, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePending
		status.ClaimName, status.PodName, status.AssignmentID, status.NodeName = "", "", "", ""
		status.Reason = "ReplacingWedgedClaim: the allocated node refused the pod past the grace"
	})
}

// fallBackToSharing is the fall-back-to-sharing move, triggered by
// kube-scheduler's verdict and nothing else: a dedicated claim DRA has not
// satisfied, whose pod is marked unschedulable, moves its worker onto an
// allocated claim -- new seat booked first, then the old one released; the
// stale-pod branch swaps the pod. No timer: on a fixed fleet waiting is dead
// time, and the verdict is the event that says the cluster has no free
// device now. Returns the (possibly new) claim.
func (r *WorkloadReconciler) fallBackToSharing(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet, claimName string, pod *corev1.Pod) (string, error) {
	if claimName == "" {
		return claimName, nil
	}
	if fleet.Claims[claimName].Allocated() {
		return claimName, nil // a satisfied claim is home, not a fallback case
	}
	// Only an unschedulable pod falls back: a finished pod's deallocated
	// claim is terminal, not pending, and a pod without kube-scheduler's
	// verdict yet is not stuck.
	if pod == nil || unschedulableMessage(pod) == "" {
		return claimName, nil
	}
	target, seat, err := r.joinExistingClaim(ctx, worker, request, fleet, claimName)
	if err != nil {
		return "", err
	}
	if target == nil {
		return claimName, nil // no eligible ledger, or lost the booking race
	}
	// Recheck the dedicated claim past the cache: if it allocated while the
	// seat was booked, prefer it and give the speculative seat back.
	var fresh resourcev1.ResourceClaim
	if err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: claimName}, &fresh); err == nil && fresh.Status.Allocation != nil {
		if err := r.releaseSeatAndReclaim(ctx, target.Name, worker.Name); err != nil {
			return "", err
		}
		return claimName, nil
	}
	log.FromContext(ctx).Info("moving pending worker to a shared claim",
		"worker", worker.Name, "from", claimName, "to", target.Name)
	if err := r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePlacing
		status.ClaimName = target.Name
		status.AssignmentID = seat.AssignmentID
		status.Reason = "SharedOnUnschedulable"
	}); err != nil {
		return "", err
	}
	// Reclaiming the abandoned dedicated claim inline also retracts the
	// autoscale signal the moment we stop wanting the node.
	if err := r.releaseSeatAndReclaim(ctx, claimName, worker.Name); err != nil {
		return "", err
	}
	return target.Name, nil
}

// workerFinalizer is the deleted-worker seat guarantee: the CR -- and with
// it, the memory booking -- survives until its pod is verifiably gone.
const workerFinalizer = "openrl.io/placement"

// teardown drives a deleting worker: delete its pod, wait until it is gone,
// release its seats, then remove the finalizer.
func (r *WorkloadReconciler) teardown(ctx context.Context, worker *openrlv1alpha1.Workload) (ctrl.Result, error) {
	if !controllerutil.ContainsFinalizer(worker, workerFinalizer) {
		return ctrl.Result{}, nil
	}
	// A stale namespace cache after rollout must not free a live pod's seat.
	pod, err := r.readPod(ctx, r.fleetReader(), workerPodName(worker))
	if err != nil {
		return ctrl.Result{}, err
	}
	if pod != nil && pod.Labels[LabelWorker] == sanitizeLabel(worker.Name) {
		if pod.DeletionTimestamp.IsZero() {
			if err := r.Delete(ctx, pod); err != nil && !apierrors.IsNotFound(err) {
				return ctrl.Result{}, err
			}
		}
		// Still terminating: the seat stays booked until it is gone.
		return ctrl.Result{RequeueAfter: r.RetryInterval}, nil
	}
	// A shared worker can predate a switch to the device plugin. Its
	// immutable spec still identifies it as a ledger user after a restart.
	gpu := acceleratorType(worker) == openrlv1alpha1.AcceleratorTypeGPU
	if gpu && requestFrom(worker).Shareable {
		// Release every ClaimLedger seat under this worker name, not just
		// status.ClaimName: an earlier move may have left a seat behind.
		seated, err := r.seatedClaims(ctx, r.fleetReader(), worker.Name)
		if err != nil {
			return ctrl.Result{}, err
		}
		if worker.Status.ClaimName != "" && !slices.Contains(seated, worker.Status.ClaimName) {
			seated = append(seated, worker.Status.ClaimName)
		}
		for _, claimName := range seated {
			if err := r.releaseSeatAndReclaim(ctx, claimName, worker.Name); err != nil {
				return ctrl.Result{}, err
			}
		}
	} else if gpu && r.GPUResource == "" {
		tmpl := &resourcev1.ResourceClaimTemplate{
			ObjectMeta: metav1.ObjectMeta{Name: claimNameFor(worker), Namespace: r.Namespace},
		}
		if err := r.Delete(ctx, tmpl); err != nil && !apierrors.IsNotFound(err) {
			return ctrl.Result{}, err
		}
	}
	if err := r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		if status.PlacedAt != nil && status.ReleasedAt == nil {
			now := metav1.Now()
			status.ReleasedAt = &now
		}
	}); err != nil {
		return ctrl.Result{}, err
	}
	before := worker.DeepCopy()
	controllerutil.RemoveFinalizer(worker, workerFinalizer)
	return ctrl.Result{}, r.Patch(ctx, worker, client.MergeFromWithOptions(before, client.MergeFromWithOptimisticLock{}))
}

// joinExistingClaim books a seat on the claim SelectClaim proposes, re-reads
// the fleet to verify concurrent bookings did not overcommit the node, and
// keeps the caller's fleet snapshot current. A ledger that refuses the
// booking -- full, retiring, or holding an exclusive resident -- is dropped
// from the candidates and selection runs again, so losing one race does not
// cut a dedicated claim while another ledger has room.
//
// Because both racers write their seat before either re-reads, at least the
// second reader sees the union across all claims on the node and yields.
// Simultaneous racers may both observe the overcommit and both release their
// seats; that double yield is benign and intentional.
func (r *WorkloadReconciler) joinExistingClaim(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet, current string) (*placement.Claim, *openrlv1alpha1.Seat, error) {
	candidates := *fleet
	candidates.Claims = maps.Clone(fleet.Claims)
	var target *placement.Claim
	var seat *openrlv1alpha1.Seat
	for {
		target = placement.SelectClaim(request, &candidates)
		if target == nil || target.Name == current {
			return nil, nil, nil
		}
		var err error
		_, seat, err = r.ensureSeat(ctx, target.Name, newSeat(worker, request), false)
		if err == errBookingContended {
			delete(candidates.Claims, target.Name)
			continue
		}
		if err != nil {
			return nil, nil, err
		}
		break
	}
	fresh, err := r.readFleet(ctx)
	if err != nil {
		return nil, nil, errors.Join(err, r.releaseSeatAndReclaim(ctx, target.Name, worker.Name))
	}
	joined := fresh.Claims[target.Name]
	var node *placement.Node
	if joined != nil {
		node = fresh.Nodes[joined.Node]
	}
	if joined == nil || (node != nil && node.HostMemoryBytes > 0 && fresh.NodeHostBytes(node) > node.HostMemoryBytes) {
		if err := r.releaseSeatAndReclaim(ctx, target.Name, worker.Name); err != nil {
			return nil, nil, err
		}
		return nil, nil, nil
	}
	*fleet = *fresh
	return joined, seat, nil
}

// assign orders joining and claim creation according to the configured strategy.
func (r *WorkloadReconciler) assign(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (*placement.Claim, *openrlv1alpha1.Seat, string, error) {
	switch r.PlacementStrategy {
	case placement.StrategySpread:
		return r.cutDedicatedClaim(ctx, worker, request, fleet)
	case "", placement.StrategyBinPack:
		target, seat, err := r.joinExistingClaim(ctx, worker, request, fleet, "")
		if err != nil {
			return nil, nil, "", err
		}
		if target != nil {
			log.FromContext(ctx).Info("packing onto an existing claim", "claim", target.Name, "worker", worker.Name)
			return target, seat, "JoinedClaim: " + target.Name, nil
		}
		return r.cutDedicatedClaim(ctx, worker, request, fleet)
	default:
		return nil, nil, "", fmt.Errorf("unsupported placement strategy %q", r.PlacementStrategy)
	}
}

// errClaimTerminating means the worker's previous dedicated claim is still
// being deleted. It is a wait, not a capacity verdict.
var errClaimTerminating = errors.New("the worker's previous claim is still being deleted")

// cutDedicatedClaim books the first seat, then creates an ordered set of DRA alternatives.
func (r *WorkloadReconciler) cutDedicatedClaim(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (*placement.Claim, *openrlv1alpha1.Seat, string, error) {
	tiers := placement.Tiers(request, placement.Catalog(fleet, request))
	if len(tiers) == 0 {
		return nil, nil, "", nil
	}

	name := claimNameFor(worker)
	// The name is UID-derived, so an existing claim is this worker's own,
	// either created earlier or abandoned and still terminating. Check before
	// booking a seat, so a wait does not leave a ledger with no claim.
	var existing resourcev1.ResourceClaim
	err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: name}, &existing)
	switch {
	case err == nil && existing.DeletionTimestamp != nil:
		return nil, nil, "", errClaimTerminating
	case err != nil && !apierrors.IsNotFound(err):
		return nil, nil, "", fmt.Errorf("read claim %s: %w", name, err)
	}
	found := err == nil

	claim := &placement.Claim{Name: name}
	claim.Book(request.WorkerID, request.OwnerKey(), request.HostRequestBytes, request.Shareable)
	claimLedger, seat, err := r.ensureSeat(ctx, name, newSeat(worker, request), true)
	if err != nil {
		return nil, nil, "", err
	}

	summary := tierSummary(tiers)
	verb := "CreatedClaim: " + summary
	if found {
		// Adopt the cluster's copy -- it may already be allocated.
		adopted := claimFrom(&existing)
		adopted.Book(request.WorkerID, request.OwnerKey(), request.HostRequestBytes, request.Shareable)
		fleet.Claims[adopted.Name] = adopted
		return adopted, seat, verb, nil
	}
	log.FromContext(ctx).Info("cutting a claim", "claim", name, "worker", worker.Name, "tiers", summary)

	body := r.buildClaim(name, tiers)
	// The ledger owns the claim. Retirement still deletes the ledger first --
	// its absence stays the tombstone joiners honor -- and if the controller
	// crashes before the follow-up claim delete, garbage collection finishes
	// the job instead of leaving an allocated device orphaned.
	body.OwnerReferences = []metav1.OwnerReference{{
		APIVersion: openrlv1alpha1.GroupVersion.String(),
		Kind:       "ClaimLedger",
		Name:       claimLedger.Name,
		UID:        claimLedger.UID,
	}}
	// The consistent read above said absent and one worker never reconciles
	// concurrently, so AlreadyExists here is a real error.
	if err := r.Create(ctx, body); err != nil {
		return nil, nil, "", fmt.Errorf("create claim %s: %w", name, err)
	}
	fleet.Claims[name] = claim
	return claim, seat, verb, nil
}

// tierSummary renders the ordered alternatives for logs and status.
func tierSummary(tiers []placement.Tier) string {
	names := make([]string, len(tiers))
	for i, tier := range tiers {
		names[i] = tier.Name
	}
	return strings.Join(names, "|")
}

func (r *WorkloadReconciler) submitPod(ctx context.Context, scope *placementScope, pod *corev1.Pod) (ctrl.Result, error) {
	if err := r.Create(ctx, pod); err != nil {
		if apierrors.IsAlreadyExists(err) {
			return ctrl.Result{RequeueAfter: r.RetryInterval}, nil
		}
		return ctrl.Result{}, fmt.Errorf("create pod %s: %w", pod.Name, err)
	}
	return ctrl.Result{}, r.patchStatus(ctx, scope.worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePlacing
		status.ClaimName = scope.claimName
		// Replacing a pod on the same shared claim keeps its placement.
		if scope.claimName == "" {
			clearPlacement(status)
		}
		status.PodName, status.Reason = pod.Name, "PodCreated"
		if queue := scope.worker.Spec.QueueName; queue != "" {
			setCondition(status, metav1.ConditionFalse, "SchedulingGated", "SchedulingGated: waiting for admission on "+queue)
		}
	})
}

// findPod returns the worker's pod from the cached client, or nil if it has none.
func (r *WorkloadReconciler) findPod(ctx context.Context, podName string) (*corev1.Pod, error) {
	return r.readPod(ctx, r.Client, podName)
}

func (r *WorkloadReconciler) readPod(ctx context.Context, reader client.Reader, podName string) (*corev1.Pod, error) {
	var pod corev1.Pod
	err := reader.Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: podName}, &pod)
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read pod %s: %w", podName, err)
	}
	return &pod, nil
}

func (r *WorkloadReconciler) reportPod(ctx context.Context, scope *placementScope) error {
	worker, pod, claimName := scope.worker, scope.pod, scope.claimName
	phase := openrlv1alpha1.PhasePlacing
	reason := ""
	switch pod.Status.Phase {
	case corev1.PodRunning:
		phase = openrlv1alpha1.PhaseRunning
	case corev1.PodSucceeded:
		phase = openrlv1alpha1.PhaseSucceeded
	case corev1.PodFailed:
		phase, reason = openrlv1alpha1.PhaseFailed, "PodFailed"
	}

	var claim *placement.Claim
	if scope.fleet != nil {
		claim = scope.fleet.Claims[claimName]
	}
	node := pod.Spec.NodeName
	if node == "" && claim != nil {
		node = claim.Node
	}
	var uuids []string
	if scope.fleet != nil && node != "" && claimName != "" && len(worker.Status.GPUUUIDs) == 0 {
		var err error
		if uuids, err = r.gpuUUIDs(ctx, claimName); err != nil {
			return err
		}
	}

	releasedPlugin := (phase == openrlv1alpha1.PhaseFailed || phase == openrlv1alpha1.PhaseSucceeded) && r.pluginGPU(worker) && claimName == ""
	return r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase, status.ClaimName, status.PodName, status.NodeName, status.Reason = phase, claimName, pod.Name, node, reason
		if len(uuids) > 0 {
			status.GPUUUIDs = uuids
		}
		if releasedPlugin {
			clearPlacement(status)
		} else if node != "" && r.pluginGPU(worker) && claimName == "" {
			// Plugin requests have a fixed shape. DRA reports the allocated tier.
			status.DeviceCount = int32(max(1, scope.request.Devices))
			status.MemoryPerDevice = worker.Spec.Accelerator.Memory.String()
		} else if claim != nil && claim.DeviceCount > 0 {
			status.DeviceCount = int32(claim.DeviceCount)
			status.MemoryPerDevice = gibQuantity(scope.request.PerDeviceBytes(claim.DeviceCount))
		}
		if phase == openrlv1alpha1.PhaseRunning {
			on := claimName
			if on == "" {
				on = "node " + node
			}
			setCondition(status, metav1.ConditionTrue, "Placed", "worker is running on "+on)
		} else if releasedPlugin {
			condReason := reason
			if condReason == "" {
				condReason = "PodSucceeded"
			}
			setCondition(status, metav1.ConditionFalse, condReason, "worker pod is "+string(pod.Status.Phase))
		} else if phase == openrlv1alpha1.PhasePlacing && isSchedulingGated(worker) {
			setCondition(status, metav1.ConditionFalse, "Placing", "scheduling gates cleared")
		}
	})
}

// -- status -------------------------------------------------------------------

func (r *WorkloadReconciler) patchStatus(ctx context.Context, worker *openrlv1alpha1.Workload, mutate func(*openrlv1alpha1.WorkloadStatus)) error {
	before := worker.Status.DeepCopy()
	mutate(&worker.Status)
	trackPlacement(before, &worker.Status, metav1.Now())
	worker.Status.ObservedGeneration = worker.Generation
	// Skip no-op writes: they would re-trigger the watch forever.
	if apiequality.Semantic.DeepEqual(before, &worker.Status) {
		return nil
	}
	if err := r.Status().Update(ctx, worker); err != nil {
		if apierrors.IsConflict(err) {
			// Someone else wrote first; the next reconcile recomputes from scratch.
			return nil
		}
		return fmt.Errorf("patch status of %s: %w", worker.Name, err)
	}
	return nil
}

// trackPlacement stamps the placement interval on every status write. A worker
// is placed when NodeName is set and released when NodeName clears or its claim
// changes. Teardown releases it explicitly, since nothing else changes there.
func trackPlacement(before, after *openrlv1alpha1.WorkloadStatus, now metav1.Time) {
	held := before.NodeName != "" && before.PlacedAt != nil && before.ReleasedAt == nil
	if held && (after.NodeName == "" || (before.ClaimName != "" && after.ClaimName != before.ClaimName)) {
		after.NodeName, after.GPUUUIDs, after.ReleasedAt = "", nil, &now
		return
	}
	if after.NodeName != "" && (after.NodeName != before.NodeName || after.PlacedAt == nil) {
		after.PlacedAt, after.ReleasedAt = &now, nil
	}
}

func (r *WorkloadReconciler) markPending(ctx context.Context, worker *openrlv1alpha1.Workload, reason string) error {
	return r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase, status.Reason = openrlv1alpha1.PhasePending, reason
		setCondition(status, metav1.ConditionFalse, "WaitingForCapacity", reason)
	})
}

func (r *WorkloadReconciler) fail(ctx context.Context, worker *openrlv1alpha1.Workload, reason, message string) error {
	if r.Recorder != nil {
		r.Recorder.Event(worker, corev1.EventTypeWarning, reason, message)
	}
	return r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase, status.Reason = openrlv1alpha1.PhaseFailed, message
		setCondition(status, metav1.ConditionFalse, reason, message)
	})
}

func workerExitedCleanly(worker *openrlv1alpha1.Workload, pod *corev1.Pod) bool {
	if pod.Status.Phase == corev1.PodSucceeded {
		return true
	}
	if pod.Spec.RestartPolicy != corev1.RestartPolicyOnFailure && pod.Spec.RestartPolicy != corev1.RestartPolicyNever {
		return false
	}
	name := workerContainerName(worker)
	for _, cs := range pod.Status.ContainerStatuses {
		if cs.Name == name && cs.State.Terminated != nil && cs.State.Terminated.ExitCode == 0 {
			return true
		}
	}
	return false
}

func lostPodReason(worker *openrlv1alpha1.Workload, pod *corev1.Pod) string {
	if pod != nil {
		for _, c := range pod.Status.Conditions {
			if (c.Type == corev1.DisruptionTarget || c.Type == corev1.PodConditionType("TerminationTarget")) && c.Status == corev1.ConditionTrue {
				if c.Message != "" {
					return fmt.Sprintf("%s: %s", c.Reason, c.Message)
				}
				if c.Reason != "" {
					return c.Reason
				}
				return string(corev1.DisruptionTarget)
			}
		}
		if worker.Spec.PodGroup != "" && workerExitedCleanly(worker, pod) {
			return "gang member pod exited cleanly (exit code 0)"
		}
	}
	nonRetriable := worker.Status.PlacedAt != nil || (worker.Spec.PodGroup != "" && worker.Status.PodName != "")
	if nonRetriable && (pod == nil || !pod.DeletionTimestamp.IsZero()) {
		return "worker pod was preempted or deleted"
	}
	return ""
}

// expired reports whether this worker has been waiting past the point where
// "not yet" should be called "no". A placed worker never expires: a True
// condition's age is time spent running, not waiting, so the clock reads
// only time spent continuously unplaced.
func (r *WorkloadReconciler) expired(worker *openrlv1alpha1.Workload) bool {
	if r.PlacementTimeout <= 0 {
		return false
	}
	since := worker.CreationTimestamp.Time
	if condition := apimeta.FindStatusCondition(worker.Status.Conditions, openrlv1alpha1.ConditionPlaced); condition != nil {
		if condition.Status == metav1.ConditionTrue {
			return false
		}
		since = condition.LastTransitionTime.Time
	}
	return time.Since(since) > r.PlacementTimeout
}

func isSchedulingGated(worker *openrlv1alpha1.Workload) bool {
	c := apimeta.FindStatusCondition(worker.Status.Conditions, openrlv1alpha1.ConditionPlaced)
	return c != nil && c.Status == metav1.ConditionFalse && c.Reason == "SchedulingGated"
}

func setCondition(status *openrlv1alpha1.WorkloadStatus, state metav1.ConditionStatus, reason, message string) {
	// Kubernetes rejects condition messages over 32KiB; SetStatusCondition
	// does not truncate.
	if len(message) > 32768 {
		message = message[:32768]
	}
	// Reset LastTransitionTime when leaving SchedulingGated so time spent
	// queued in an external scheduler does not eat into PlacementTimeout.
	if existing := apimeta.FindStatusCondition(status.Conditions, openrlv1alpha1.ConditionPlaced); existing != nil && existing.Reason == "SchedulingGated" && reason != "SchedulingGated" {
		apimeta.RemoveStatusCondition(&status.Conditions, openrlv1alpha1.ConditionPlaced)
	}
	apimeta.SetStatusCondition(&status.Conditions, metav1.Condition{
		Type:    openrlv1alpha1.ConditionPlaced,
		Status:  state,
		Reason:  reason,
		Message: message,
	})
}

// -- wiring --------------------------------------------------------------------

// managedClaims restricts the ResourceClaim watch to the ones this controller
// created, so unrelated DRA traffic does not wake every worker.
func managedClaims() predicate.Predicate {
	return predicate.NewPredicateFuncs(func(obj client.Object) bool {
		return obj.GetLabels()[LabelManaged] == "true"
	})
}

// seatFreed passes ledger events that free a seat: a seat dropped from the
// list, or the ledger retired. A seat added never unblocks a waiting worker,
// so bookings and new ledgers do not wake the fleet.
func seatFreed() predicate.Predicate {
	return predicate.Funcs{
		CreateFunc: func(event.CreateEvent) bool { return false },
		UpdateFunc: func(e event.UpdateEvent) bool {
			before, okBefore := e.ObjectOld.(*openrlv1alpha1.ClaimLedger)
			after, okAfter := e.ObjectNew.(*openrlv1alpha1.ClaimLedger)
			return okBefore && okAfter && len(after.Spec.Seats) < len(before.Spec.Seats)
		},
	}
}

func isEnabledNode(obj client.Object) bool {
	return obj.GetLabels()[NodeLabelEnabled] == "true"
}

// nodeWatchPredicate drops kubelet heartbeats. In plugin mode, unlabeled Kueue
// nodes remain in the cache for local lookups and delete events while ignoring
// unrelated creates, updates, and generic events.
func nodeWatchPredicate(plugin bool) predicate.Predicate {
	// Kubelet heartbeats rewrite node status every few seconds; only label
	// and allocatable-memory changes are capacity events worth waking for.
	nodeCapacityChanged := predicate.Or(
		predicate.LabelChangedPredicate{},
		predicate.Funcs{
			UpdateFunc: func(e event.UpdateEvent) bool {
				before, okBefore := e.ObjectOld.(*corev1.Node)
				after, okAfter := e.ObjectNew.(*corev1.Node)
				return okBefore && okAfter && !before.Status.Allocatable.Memory().Equal(*after.Status.Allocatable.Memory())
			},
		},
	)
	if !plugin {
		return nodeCapacityChanged
	}
	return predicate.Funcs{
		CreateFunc: func(e event.CreateEvent) bool { return isEnabledNode(e.Object) },
		UpdateFunc: func(e event.UpdateEvent) bool {
			return (isEnabledNode(e.ObjectOld) || isEnabledNode(e.ObjectNew)) && nodeCapacityChanged.Update(e)
		},
		DeleteFunc:  func(event.DeleteEvent) bool { return true },
		GenericFunc: func(e event.GenericEvent) bool { return isEnabledNode(e.Object) },
	}
}

func (r *WorkloadReconciler) enqueueWorkloads(ctx context.Context, nodeName string) []reconcile.Request {
	var workers openrlv1alpha1.WorkloadList
	if err := r.List(ctx, &workers, client.InNamespace(r.Namespace)); err != nil {
		return nil
	}
	requests := make([]reconcile.Request, 0, len(workers.Items))
	for i := range workers.Items {
		if nodeName != "" && workers.Items[i].Status.NodeName != nodeName {
			continue
		}
		requests = append(requests, reconcile.Request{
			NamespacedName: types.NamespacedName{Namespace: workers.Items[i].Namespace, Name: workers.Items[i].Name},
		})
	}
	return requests
}

func (r *WorkloadReconciler) nodeWatchRequests(ctx context.Context, obj client.Object) []reconcile.Request {
	if r.GPUResource != "" && !isEnabledNode(obj) {
		return r.enqueueWorkloads(ctx, obj.GetName())
	}
	return r.enqueueWorkloads(ctx, "")
}

// SetupWithManager registers the reconciler.
func (r *WorkloadReconciler) SetupWithManager(mgr ctrl.Manager) error {
	r.reader = mgr.GetAPIReader()

	// Capacity changes are fleet-wide: a freed claim might unblock any
	// pending worker, so these events wake every worker rather than one.
	wakeAll := handler.EnqueueRequestsFromMapFunc(func(ctx context.Context, _ client.Object) []reconcile.Request {
		return r.enqueueWorkloads(ctx, "")
	})

	b := ctrl.NewControllerManagedBy(mgr).
		For(&openrlv1alpha1.Workload{}).
		Owns(&corev1.Pod{})
	if r.GPUResource == "" {
		b = b.Owns(&resourcev1.ResourceClaimTemplate{}).
			Watches(&resourcev1.ResourceClaim{}, wakeAll, builder.WithPredicates(managedClaims())).
			Watches(&openrlv1alpha1.ClaimLedger{}, wakeAll, builder.WithPredicates(managedClaims(), seatFreed()))
	}
	return b.Watches(&corev1.Node{}, handler.EnqueueRequestsFromMapFunc(r.nodeWatchRequests), builder.WithPredicates(nodeWatchPredicate(r.GPUResource != ""))).
		WithOptions(controller.Options{MaxConcurrentReconciles: max(1, r.MaxConcurrentReconciles)}).
		Complete(r)
}
