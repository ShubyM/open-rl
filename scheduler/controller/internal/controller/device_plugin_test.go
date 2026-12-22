package controller

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
)

type noWorkloadUpdateClient struct{ client.Client }

func (c noWorkloadUpdateClient) Update(ctx context.Context, obj client.Object, opts ...client.UpdateOption) error {
	if _, ok := obj.(*openrlv1alpha1.Workload); ok {
		return fmt.Errorf("unexpected full Workload Update (must Patch finalizers only)")
	}
	return c.Client.Update(ctx, obj, opts...)
}

func pluginReconciler(t *testing.T, objects ...client.Object) *WorkloadReconciler {
	t.Helper()
	r := newReconciler(t, objects...)
	r.Client = noWorkloadUpdateClient{r.Client}
	r.GPUResource = "nvidia.com/gpu"
	r.RequiredQueue = "openrl-lq"
	return r
}

func TestDevicePluginGangZeroExtraLabels(t *testing.T) {
	ctx := context.Background()
	trainer := hungryWorker("trainer", "job", "32Gi")
	trainer.Spec.Accelerator.Mode = openrlv1alpha1.AcceleratorModeMultiDevice
	trainer.Spec.Accelerator.Devices = 2
	trainer.Spec.WorkerContainerName = "train"
	trainer.Spec.Template.Spec.Containers[0].Name = "train"
	trainer.Spec.Template.Spec.Containers = append([]corev1.Container{{Name: "sidecar", Image: "logger"}}, trainer.Spec.Template.Spec.Containers...)
	sampler := worker("sampler", "job", openrlv1alpha1.RoleSampler, "8193Ki")
	for _, w := range []*openrlv1alpha1.Workload{trainer, sampler} {
		w.Spec.Exclusive = true
		w.Spec.QueueName = "openrl-lq"
		w.Spec.PodGroup = "gang-job"
		w.Spec.PodGroupSize = 2
		w.Spec.PriorityClassName = "interactive"
	}
	// Scale-to-zero: Kueue needs both requests before a node exists.
	r := pluginReconciler(t, trainer, sampler)
	settle(t, r, trainer.Name, sampler.Name)
	for _, tc := range []struct {
		name    string
		index   int
		devices int64
	}{{"trainer", 1, 2}, {"sampler", 0, 1}} {
		pod := getPod(t, r, "orw-"+tc.name)
		if pod == nil {
			t.Fatalf("missing %s pod", tc.name)
		}
		if pod.Labels[kueueQueueLabel] != "openrl-lq" || pod.Labels[kueuePodGroupLabel] != "gang-job" ||
			pod.Annotations[kueuePodGroupTotalCountAnno] != "2" || pod.Spec.PriorityClassName != "interactive" {
			t.Fatalf("wrong gang metadata: %+v", pod.ObjectMeta)
		}
		if !slices.Equal(pod.Spec.SchedulingGates, []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}) || !isSchedulingGated(getWorker(t, r, tc.name)) {
			t.Fatalf("%s did not wait for admission", tc.name)
		}
		c := pod.Spec.Containers[tc.index]
		req, lim := c.Resources.Requests[r.GPUResource], c.Resources.Limits[r.GPUResource]
		if req.Value() != tc.devices || !req.Equal(lim) || len(c.Resources.Claims) > 0 || len(pod.Spec.ResourceClaims) > 0 ||
			pod.Labels[LabelClaim] != "" || envOf(c, timeSliceGroupEnv) != "" {
			t.Fatalf("wrong device allocation for %s: %+v", tc.name, c.Resources)
		}
		if tc.index == 1 && (len(pod.Spec.Containers[0].Resources.Requests) > 0 || c.Resources.Requests.Memory().Cmp(resource.MustParse("32Gi")) != 0) {
			t.Fatal("worker memory or sidecar resources changed")
		}
		// Queued device-plugin pods leave node selection to Kueue's ResourceFlavor
		// when GPUMemoryLabel is unset.
		if pod.Spec.Affinity != nil {
			t.Fatalf("expected nil affinity for queued plugin pod without GPUMemoryLabel, got %+v", pod.Spec.Affinity)
		}
	}
	var claims resourcev1.ResourceClaimList
	var templates resourcev1.ResourceClaimTemplateList
	var ledgers openrlv1alpha1.ClaimLedgerList
	for _, list := range []client.ObjectList{&claims, &templates, &ledgers} {
		if err := r.List(ctx, list); err != nil {
			t.Fatal(err)
		}
	}
	if len(claims.Items)+len(templates.Items)+len(ledgers.Items) != 0 {
		t.Fatal("device plugin created DRA or ledger state")
	}

	// A long wait for quota must not consume the placement deadline.
	w := getWorker(t, r, trainer.Name)
	w.Status.Conditions[0].LastTransitionTime = metav1.NewTime(time.Now().Add(-2 * time.Hour))
	if err := r.Status().Update(ctx, w); err != nil {
		t.Fatal(err)
	}
	pod := getPod(t, r, "orw-trainer")
	pod.Spec.SchedulingGates = nil
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	markUnschedulable(t, r, trainer.Name, time.Now())
	settle(t, r, trainer.Name)
	if st := getWorker(t, r, trainer.Name).Status; st.Phase != openrlv1alpha1.PhasePending || st.Reason != "Unschedulable: 0 nodes fit" {
		t.Fatalf("post-admission status: %+v", st)
	}
	if err := r.Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "gpu-a"}}); err != nil {
		t.Fatal(err)
	}
	pod = getPod(t, r, "orw-trainer")
	pod.Spec.NodeName = "gpu-a"
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	pod.Status = corev1.PodStatus{Phase: corev1.PodRunning}
	if err := r.Status().Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, trainer.Name)
	w = getWorker(t, r, trainer.Name)
	if st := w.Status; st.Phase != openrlv1alpha1.PhaseRunning || st.NodeName != "gpu-a" || st.DeviceCount != 2 || st.MemoryPerDevice != "24Gi" || st.ClaimName != "" {
		t.Fatalf("running status: %+v", st)
	}
	if err := r.Delete(ctx, w); err != nil {
		t.Fatal(err)
	}
	settle(t, r, trainer.Name)
	if err := r.Get(ctx, client.ObjectKeyFromObject(w), w); !apierrors.IsNotFound(err) || getPod(t, r, "orw-trainer") != nil {
		t.Fatalf("teardown did not release worker: %v", err)
	}
}

func TestDevicePluginOptionalMemoryLabelAffinity(t *testing.T) {
	// Queued mode with GPUMemoryLabel set adds only the memory floor requirement.
	queued := hungryWorker("queued", "job", "32Gi")
	queued.Spec.Exclusive = true
	queued.Spec.QueueName = "openrl-lq"
	r := pluginReconciler(t, queued)
	r.GPUMemoryLabel = "nvidia.com/gpu.memory"
	settle(t, r, queued.Name)
	pod := getPod(t, r, "orw-queued")
	if pod == nil || pod.Spec.Affinity == nil || pod.Spec.Affinity.NodeAffinity == nil {
		t.Fatalf("expected memory affinity on queued pod when GPUMemoryLabel is set")
	}
	terms := pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms
	if len(terms) != 1 || len(terms[0].MatchExpressions) != 1 {
		t.Fatalf("expected single memory-only selector term, got %+v", terms)
	}
	expr := terms[0].MatchExpressions[0]
	if expr.Key != "nvidia.com/gpu.memory" || expr.Operator != corev1.NodeSelectorOpGt || !slices.Equal(expr.Values, []string{"24575"}) {
		t.Fatalf("wrong memory expression: %+v", expr)
	}

	// Non-queued mode keeps openrl.io role affinity and appends the memory floor to both terms.
	unqueued := worker("unqueued", "job", openrlv1alpha1.RoleSampler, "8193Ki")
	unqueued.Spec.Exclusive = true
	r2 := newReconciler(t, unqueued)
	r2.GPUResource = "nvidia.com/gpu"
	r2.GPUMemoryLabel = "nvidia.com/gpu.memory"
	settle(t, r2, unqueued.Name)
	pod2 := getPod(t, r2, "orw-unqueued")
	if pod2 == nil || pod2.Spec.Affinity == nil {
		t.Fatalf("expected role+memory affinity on non-queued plugin pod")
	}
	terms2 := pod2.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms
	if len(terms2) != 2 {
		t.Fatalf("expected 2 role terms, got %+v", terms2)
	}
	for _, term := range terms2 {
		var hasMem, hasEnabled bool
		for _, e := range term.MatchExpressions {
			if e.Key == "nvidia.com/gpu.memory" && e.Operator == corev1.NodeSelectorOpGt && slices.Equal(e.Values, []string{"8"}) {
				hasMem = true
			}
			if e.Key == NodeLabelEnabled && e.Operator == corev1.NodeSelectorOpIn && slices.Equal(e.Values, []string{"true"}) {
				hasEnabled = true
			}
		}
		if !hasMem || !hasEnabled {
			t.Fatalf("missing memory or openrl.io/enabled expression: %+v", term)
		}
	}
}

func TestPluginRejectsQueueBypassAndSharing(t *testing.T) {
	for _, tc := range []struct {
		queue     string
		exclusive bool
		reason    string
	}{
		{"", true, "queueName"}, {"team-b", true, "queueName"}, {"", false, "time slicing"},
	} {
		w := trainerWorker("trainer", "job")
		w.Spec.QueueName = tc.queue
		w.Spec.Exclusive = tc.exclusive
		r := pluginReconciler(t, w)
		runReconcile(t, r, w.Name)
		if st := getWorker(t, r, w.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, tc.reason) || getPod(t, r, "orw-trainer") != nil {
			t.Fatalf("case %+v status %+v", tc, st)
		}
	}
}

func TestQueuedTPUUsesPluginAdmission(t *testing.T) {
	w := tpuWorker("trainer", "job")
	w.Spec.Exclusive = true
	w.Spec.QueueName = "openrl-lq"
	w.Spec.PodGroup = "gang-job"
	w.Spec.PodGroupSize = 2
	nodes := tpuNode("tpu", "tpu-v6e-slice")
	nodes[0].(*corev1.Node).Labels[NodeLabelKueue] = "true"
	r := pluginReconciler(t, append(nodes, w)...)
	settle(t, r, w.Name)
	pod := getPod(t, r, "orw-trainer")
	if pod == nil || tpuChips(t, pod) != 4 || pod.Labels[kueueQueueLabel] != "openrl-lq" || pod.Labels[kueuePodGroupLabel] != "gang-job" || !isSchedulingGated(getWorker(t, r, w.Name)) {
		t.Fatal("TPU trainer did not join the queued group")
	}
}

func TestPluginSwitchReleasesSharedClaim(t *testing.T) {
	ctx := context.Background()
	w := trainerWorker("shared", "job")
	r := newReconciler(t, append(enabledNode(), w)...)
	settle(t, r, w.Name)
	claim := claimOf(t, r, w.Name)
	allocateClaim(t, r, claim)

	// A restarted controller may already have different queue and GPU settings.
	r.GPUResource = "nvidia.com/gpu"
	r.RequiredQueue = "openrl-lq"
	if err := r.Delete(ctx, getWorker(t, r, w.Name)); err != nil {
		t.Fatal(err)
	}
	settle(t, r, w.Name)
	for name, obj := range map[string]client.Object{
		claim:                &resourcev1.ResourceClaim{},
		ledgerNameFor(claim): &openrlv1alpha1.ClaimLedger{},
		w.Name:               &openrlv1alpha1.Workload{},
	} {
		if err := r.Get(ctx, client.ObjectKey{Namespace: testNamespace, Name: name}, obj); !apierrors.IsNotFound(err) {
			t.Fatalf("%T %s survived teardown: %v", obj, name, err)
		}
	}
}

func TestPluginTPUAccountsForSystemPods(t *testing.T) {
	small := tpuNode("small", "tpu-v5-lite-podslice")[0].(*corev1.Node)
	large := tpuNode("large", "tpu-v6e-slice")[0].(*corev1.Node)
	small.Status.Allocatable[corev1.ResourceMemory] = resource.MustParse("64Gi")
	w := hungryWorker("trainer", "job", "50Gi")
	w.Spec.Accelerator.Type = openrlv1alpha1.AcceleratorTypeTPU
	w.Spec.Accelerator.Memory = resource.MustParse("12Gi")
	r := newReconciler(t, small, large)
	r.GPUResource = "nvidia.com/gpu"
	// The namespaced informer sees the nodes but only the API reader sees
	// the 20Gi daemon on the otherwise preferable 64Gi host.
	daemon := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "agent", Namespace: "kube-system"},
		Spec:       hungryWorker("agent", "agent", "20Gi").Spec.Template.Spec,
	}
	daemon.Spec.NodeName = small.Name
	r.reader = newReconciler(t, w, daemon).Client
	fleet, err := r.readFleet(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if got := tpuShape(requestFrom(w), fleet); got == nil || got.Name != large.Name {
		t.Fatalf("expected the larger host, got %+v", got)
	}
}

func TestPluginStandaloneSampler(t *testing.T) {
	sampler := worker("eval", "job", openrlv1alpha1.RoleSampler, "10Gi")
	sampler.Spec.Exclusive = true
	sampler.Spec.QueueName = "openrl-lq"
	sampler.Spec.Template.Labels = map[string]string{
		kueueQueueLabel:                         "team-b",
		kueuePodGroupLabel:                      "old-group",
		"kueue.x-k8s.io/priority-class":         "high",
		"kueue.x-k8s.io/prebuilt-workload-name": "stolen",
		"kueue.x-k8s.io/managed":                "false",
		"team/owner":                            "ml",
	}
	sampler.Spec.Template.Annotations = map[string]string{
		kueuePodGroupLabel:                         "stale",
		kueuePodGroupTotalCountAnno:                "2",
		"kueue.x-k8s.io/pod-suspending-parent":     "job",
		"kueue.x-k8s.io/podset-preferred-topology": "rack",
		"example.com/note":                         "keep",
	}
	sampler.Spec.Template.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}
	r := pluginReconciler(t, sampler)
	r.GPUResource = "example.com/gpu"
	settle(t, r, sampler.Name)
	pod := getPod(t, r, "orw-eval")
	if pod == nil || pod.Labels[kueueQueueLabel] != "openrl-lq" || pod.Labels["team/owner"] != "ml" ||
		pod.Annotations["example.com/note"] != "keep" || len(pod.Spec.SchedulingGates) != 1 {
		t.Fatal("standalone sampler must use its own queue and a single admission gate")
	}
	for _, k := range []string{kueuePodGroupLabel, "kueue.x-k8s.io/priority-class", "kueue.x-k8s.io/prebuilt-workload-name", "kueue.x-k8s.io/managed"} {
		if _, ok := pod.Labels[k]; ok {
			t.Fatalf("template label %s was not stripped", k)
		}
	}
	for _, k := range []string{kueuePodGroupLabel, kueuePodGroupTotalCountAnno, "kueue.x-k8s.io/pod-suspending-parent", "kueue.x-k8s.io/podset-preferred-topology"} {
		if _, ok := pod.Annotations[k]; ok {
			t.Fatalf("template annotation %s was not stripped", k)
		}
	}
	req := pod.Spec.Containers[0].Resources.Requests[r.GPUResource]
	if req.Value() != 1 {
		t.Fatalf("custom plugin request = %s", req.String())
	}
}

func TestPluginRejectsTemplateDeviceRequests(t *testing.T) {
	trainer := trainerWorker("trainer", "job")
	trainer.Spec.Exclusive = true
	trainer.Spec.QueueName = "openrl-lq"
	trainer.Spec.Template.Spec.InitContainers = []corev1.Container{{
		Name: "setup", Image: "setup", Resources: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("2")},
		},
	}}
	r := pluginReconciler(t, trainer)
	runReconcile(t, r, trainer.Name)
	if st := getWorker(t, r, trainer.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "setup") {
		t.Fatalf("unexpected template validation result: %+v", st)
	}
}

func startPluginPod(t *testing.T, r *WorkloadReconciler, name, node string) *corev1.Pod {
	t.Helper()
	ctx := context.Background()
	settle(t, r, name)
	pod := getPod(t, r, "orw-"+name)
	if pod == nil {
		t.Fatalf("missing pod for %s", name)
	}
	if err := r.Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: node}}); err != nil && !apierrors.IsAlreadyExists(err) {
		t.Fatal(err)
	}
	pod.Spec.SchedulingGates = nil
	pod.Spec.NodeName = node
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	pod.Status = corev1.PodStatus{Phase: corev1.PodRunning}
	if err := r.Status().Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, name)
	return getPod(t, r, "orw-"+name)
}

func TestDevicePluginPreemptedTrainerFailsFastWithoutRespawn(t *testing.T) {
	ctx := context.Background()
	trainer := trainerWorker("trainer", "job")
	trainer.Spec.Exclusive = true
	trainer.Spec.QueueName = "openrl-lq"
	r := pluginReconciler(t, trainer)
	pod := startPluginPod(t, r, trainer.Name, "gpu-a")

	// Kueue v0.21 marks TerminationTarget (then deletes with a finalizer); fail immediately.
	pod.Finalizers = []string{"kueue.x-k8s.io/managed"}
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	pod.Status.Conditions = append(pod.Status.Conditions, corev1.PodCondition{
		Type:    corev1.PodConditionType("TerminationTarget"),
		Status:  corev1.ConditionTrue,
		Reason:  "WorkloadEvicted",
		Message: "Preempted to accommodate a higher priority Workload",
	})
	if err := r.Status().Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, trainer.Name)
	st := getWorker(t, r, trainer.Name).Status
	if st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "WorkloadEvicted") {
		t.Fatalf("expected Failed with WorkloadEvicted, got %+v", st)
	}

	// Once the pod is gone, clear placement and do not respawn a blank trainer pod.
	if err := r.Delete(ctx, pod); err != nil {
		t.Fatal(err)
	}
	pod = getPod(t, r, "orw-trainer")
	pod.Finalizers = nil
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, trainer.Name)
	if getPod(t, r, "orw-trainer") != nil {
		t.Fatal("preempted trainer pod was respawned")
	}
	if after := getWorker(t, r, trainer.Name).Status; after.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(after.Reason, "WorkloadEvicted") || after.NodeName != "" || after.DeviceCount != 0 || after.MemoryPerDevice != "" || after.ReleasedAt == nil {
		t.Fatalf("lost preemption failure status after pod deletion: %+v", after)
	}
}

func TestDevicePluginPreemptedGangSamplerDoesNotRespawn(t *testing.T) {
	ctx := context.Background()
	sampler := worker("sampler", "job", openrlv1alpha1.RoleSampler, "10Gi")
	sampler.Spec.Exclusive = true
	sampler.Spec.QueueName = "openrl-lq"
	sampler.Spec.PodGroup = "gang-job"
	sampler.Spec.PodGroupSize = 2
	r := pluginReconciler(t, sampler)
	pod := startPluginPod(t, r, sampler.Name, "gpu-a")

	if err := r.Delete(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, sampler.Name)
	if getPod(t, r, "orw-sampler") != nil {
		t.Fatal("preempted gang sampler pod was respawned into a dead PodGroup")
	}
	if st := getWorker(t, r, sampler.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "preempted") || st.NodeName != "" || st.DeviceCount != 0 || st.MemoryPerDevice != "" {
		t.Fatalf("expected gang sampler Failed with cleared placement after pod loss, got %+v", st)
	}
}

func TestDevicePluginPreemptedStandaloneSamplerRespawns(t *testing.T) {
	ctx := context.Background()
	sampler := worker("eval", "job", openrlv1alpha1.RoleSampler, "10Gi")
	sampler.Spec.Exclusive = true
	sampler.Spec.QueueName = "openrl-lq"
	r := pluginReconciler(t, sampler)
	pod := startPluginPod(t, r, sampler.Name, "gpu-a")

	if err := r.Delete(ctx, pod); err != nil {
		t.Fatal(err)
	}
	settle(t, r, sampler.Name)
	respawned := getPod(t, r, "orw-eval")
	if respawned == nil || !slices.Equal(respawned.Spec.SchedulingGates, []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}) {
		t.Fatalf("expected stateless standalone sampler to respawn gated in Kueue, got %+v", respawned)
	}
	if st := getWorker(t, r, sampler.Name).Status; st.NodeName != "" || st.DeviceCount != 0 || st.MemoryPerDevice != "" || st.ReleasedAt == nil {
		t.Fatalf("gated replacement still holds the previous GPU: %+v", st)
	}
}

type forbiddenPodListReader struct{ client.Reader }

func (f forbiddenPodListReader) List(ctx context.Context, list client.ObjectList, opts ...client.ListOption) error {
	if _, ok := list.(*corev1.PodList); ok {
		return apierrors.NewForbidden(schema.GroupResource{Resource: "pods"}, "", nil)
	}
	return f.Reader.List(ctx, list, opts...)
}

func TestPluginTPUForbidden(t *testing.T) {
	ctx := context.Background()
	nodes := tpuNode("tpu", "tpu-v6e-slice")
	nodes[0].(*corev1.Node).Labels[NodeLabelKueue] = "true"
	fresh, live := tpuWorker("fresh", "j1"), tpuWorker("live", "j2")
	for _, w := range []*openrlv1alpha1.Workload{fresh, live} {
		w.Spec.Exclusive, w.Spec.QueueName = true, "openrl-lq"
	}
	r := pluginReconciler(t, append(nodes, fresh, live)...)
	r.PlacementTimeout = 0
	pod := startPluginPod(t, r, live.Name, "tpu")
	_ = r.Delete(ctx, pod)
	r.reader = forbiddenPodListReader{r.Client}
	runReconcile(t, r, fresh.Name)
	runReconcile(t, r, live.Name)
	if st := getWorker(t, r, fresh.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "list pods across namespaces") {
		t.Fatalf("expected immediate Failed at timeout 0, got %+v", st)
	}
	if st := getWorker(t, r, live.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "preempted") || st.NodeName != "" || st.ReleasedAt == nil {
		t.Fatalf("lost TPU trainer masked by forbidden pod list: %+v", st)
	}
}

func TestPluginTimeoutDeletesUnplacedPod(t *testing.T) {
	ctx := context.Background()
	w := trainerWorker("trainer", "job")
	w.Spec.Exclusive, w.Spec.QueueName = true, "openrl-lq"
	r := pluginReconciler(t, w)
	settle(t, r, w.Name)
	pod := getPod(t, r, "orw-trainer")
	pod.Spec.SchedulingGates = nil
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	markUnschedulable(t, r, w.Name, time.Now())
	runReconcile(t, r, w.Name)
	r.PlacementTimeout = time.Nanosecond

	// The cache still shows an unschedulable pod that is already running.
	bound := getPod(t, r, "orw-trainer")
	bound.Spec.NodeName, bound.Status = "gpu-a", corev1.PodStatus{Phase: corev1.PodRunning}
	r.reader = newReconciler(t, getWorker(t, r, w.Name), bound).Client
	runReconcile(t, r, w.Name)
	if st := getWorker(t, r, w.Name).Status; st.Phase == openrlv1alpha1.PhaseFailed {
		t.Fatalf("stale cache timed out a running trainer: %+v", st)
	}
	// The bind lands between the live read and the delete.
	stale := getPod(t, r, "orw-trainer")
	pod = stale.DeepCopy()
	pod.Spec.NodeName = "gpu-a"
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	if err := r.deletePodVersion(ctx, stale); !apierrors.IsConflict(err) || getPod(t, r, "orw-trainer") == nil {
		t.Fatalf("deleted a pod that had just bound: %v", err)
	}
	pod.Spec.NodeName = ""
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	r.reader = nil

	// One reconcile does both, so the worker is never Failed with a live pod.
	runReconcile(t, r, w.Name)
	if st := getWorker(t, r, w.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || getPod(t, r, "orw-trainer") != nil {
		t.Fatalf("timed-out trainer left a pod that could still bind: %+v", st)
	}

	// Someone else's pod under the same name is left alone.
	if err := r.Create(ctx, &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "orw-trainer", Namespace: testNamespace}}); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, w.Name)
	if getPod(t, r, "orw-trainer") == nil {
		t.Fatal("deleted a pod the Workload does not own")
	}
}

func TestPluginNodeWatchAndLifecycle(t *testing.T) {
	ctx := context.Background()
	a, b := trainerWorker("a", "ja"), trainerWorker("b", "jb")
	a.Spec.Exclusive, a.Spec.QueueName, b.Spec.Exclusive, b.Spec.QueueName = true, "openrl-lq", true, "openrl-lq"
	r := pluginReconciler(t, a, b)
	startPluginPod(t, r, "a", "gpu-a")
	podB := startPluginPod(t, r, "b", "gpu-b")

	// Queue change keeps running trainer tracked; retained PodFailed clears placement.
	r.RequiredQueue = "new-lq"
	runReconcile(t, r, "a")
	if st := getWorker(t, r, "a").Status; st.Phase != openrlv1alpha1.PhaseRunning || st.NodeName != "gpu-a" {
		t.Fatalf("queue change failed live trainer: %+v", st)
	}
	podB.Status.Phase = corev1.PodFailed
	_ = r.Status().Update(ctx, podB)
	runReconcile(t, r, "b")
	if st := getWorker(t, r, "b").Status; st.Phase != openrlv1alpha1.PhaseFailed || st.NodeName != "" || st.DeviceCount != 0 || st.MemoryPerDevice != "" || st.ReleasedAt == nil {
		t.Fatalf("terminal plugin pod still holds placement: %+v", st)
	}

	// Unlabeled node predicate ignores non-delete updates and wakes only bound workloads.
	unlabeled := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "gpu-a"}}
	enabled := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "gpu-c", Labels: map[string]string{NodeLabelEnabled: "true"}}}
	pred := nodeWatchPredicate(true)
	if pred.Create(event.CreateEvent{Object: unlabeled}) || pred.Update(event.UpdateEvent{ObjectOld: unlabeled, ObjectNew: &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "gpu-a", Labels: map[string]string{"x": "1"}}}}) || !pred.Delete(event.DeleteEvent{Object: unlabeled}) || !pred.Create(event.CreateEvent{Object: enabled}) {
		t.Fatal("unexpected plugin node watch predicate behavior")
	}
	if reqs := r.nodeWatchRequests(ctx, unlabeled); len(reqs) != 1 || reqs[0].Name != "a" {
		t.Fatalf("expected only a woken for gpu-a, got %+v", reqs)
	}
	if len(r.nodeWatchRequests(ctx, enabled)) != 2 || len(r.nodeWatchRequests(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "other"}})) != 0 {
		t.Fatal("unexpected nodeWatchRequests fanout")
	}
	_ = r.Delete(ctx, unlabeled)
	runReconcile(t, r, "a")
	if st := getWorker(t, r, "a").Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "node gpu-a no longer exists") {
		t.Fatalf("expected Failed on deleted unlabeled node, got %+v", st)
	}

	// DRA keeps unqueued shared FFT under RequiredQueue and retains TPU WaitingForCapacity prefix.
	shared, tw := trainerWorker("shared", "js"), tpuWorker("tpu-tr", "jt")
	dra := newReconciler(t, append(append(enabledNode(), tpuNode("tpu", "tpu-v6e-slice")...), shared, tw)...)
	settle(t, dra, tw.Name)
	dra.RequiredQueue = "openrl-lq"
	settle(t, dra, shared.Name)
	markUnschedulable(t, dra, tw.Name, time.Now())
	runReconcile(t, dra, tw.Name)
	if getWorker(t, dra, shared.Name).Status.Phase == openrlv1alpha1.PhaseFailed || !strings.HasPrefix(getWorker(t, dra, tw.Name).Status.Reason, "WaitingForCapacity:") {
		t.Fatalf("DRA regression: shared=%+v tpu=%q", getWorker(t, dra, shared.Name).Status, getWorker(t, dra, tw.Name).Status.Reason)
	}
}
