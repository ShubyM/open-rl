package controller

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
)

func pluginReconciler(t *testing.T, objects ...client.Object) *WorkloadReconciler {
	t.Helper()
	r := newReconciler(t, objects...)
	r.GPUResource = "nvidia.com/gpu"
	r.GPUMemoryLabel = "nvidia.com/gpu.memory"
	r.RequiredQueue = "team-a"
	return r
}

func TestDevicePluginGang(t *testing.T) {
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
		w.Spec.QueueName = "team-a"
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
		floor   string
	}{{"trainer", 1, 2, "24575"}, {"sampler", 0, 1, "8"}} {
		pod := getPod(t, r, "orw-"+tc.name)
		if pod == nil {
			t.Fatalf("missing %s pod", tc.name)
		}
		if pod.Labels[kueueQueueLabel] != "team-a" || pod.Labels[kueuePodGroupLabel] != "gang-job" || pod.Annotations[kueuePodGroupTotalCountAnno] != "2" || pod.Spec.PriorityClassName != "interactive" {
			t.Fatalf("wrong gang metadata: %+v", pod.ObjectMeta)
		}
		if !slices.Equal(pod.Spec.SchedulingGates, []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}) || !isSchedulingGated(getWorker(t, r, tc.name)) {
			t.Fatalf("%s did not wait for admission", tc.name)
		}
		c := pod.Spec.Containers[tc.index]
		req, lim := c.Resources.Requests[r.GPUResource], c.Resources.Limits[r.GPUResource]
		if req.Value() != tc.devices || !req.Equal(lim) || len(c.Resources.Claims) > 0 || len(pod.Spec.ResourceClaims) > 0 || pod.Labels[LabelClaim] != "" || envOf(c, timeSliceGroupEnv) != "" {
			t.Fatalf("wrong device allocation for %s: %+v", tc.name, c.Resources)
		}
		if tc.index == 1 && (len(pod.Spec.Containers[0].Resources.Requests) > 0 || c.Resources.Requests.Memory().Cmp(resource.MustParse("32Gi")) != 0) {
			t.Fatal("worker memory or sidecar resources changed")
		}
		terms := pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms
		if len(terms) != 2 {
			t.Fatalf("lost role affinity: %+v", terms)
		}
		for _, term := range terms {
			var memory, queue bool
			for _, expr := range term.MatchExpressions {
				switch expr.Key {
				case r.GPUMemoryLabel:
					memory = expr.Operator == corev1.NodeSelectorOpGt && slices.Equal(expr.Values, []string{tc.floor})
				case NodeLabelKueue:
					queue = expr.Operator == corev1.NodeSelectorOpIn && slices.Equal(expr.Values, []string{"true"})
				}
			}
			if !memory || !queue {
				t.Fatalf("missing memory or queue constraint: %+v", term)
			}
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
		if !tc.exclusive {
			r.RequiredQueue = ""
		}
		runReconcile(t, r, w.Name)
		if st := getWorker(t, r, w.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, tc.reason) || getPod(t, r, "orw-trainer") != nil {
			t.Fatalf("case %+v status %+v", tc, st)
		}
	}
}

func TestQueuedTPUUsesPluginAdmission(t *testing.T) {
	w := tpuWorker("trainer", "job")
	w.Spec.Exclusive = true
	w.Spec.QueueName = "team-a"
	w.Spec.PodGroup = "gang-job"
	w.Spec.PodGroupSize = 2
	nodes := tpuNode("tpu", "tpu-v6e-slice")
	nodes[0].(*corev1.Node).Labels[NodeLabelKueue] = "true"
	r := pluginReconciler(t, append(nodes, w)...)
	settle(t, r, w.Name)
	pod := getPod(t, r, "orw-trainer")
	if pod == nil || tpuChips(t, pod) != 4 || pod.Labels[kueueQueueLabel] != "team-a" || pod.Labels[kueuePodGroupLabel] != "gang-job" || !isSchedulingGated(getWorker(t, r, w.Name)) {
		t.Fatal("TPU trainer did not join the queued group")
	}
}

func TestPluginStandaloneSampler(t *testing.T) {
	sampler := worker("eval", "job", openrlv1alpha1.RoleSampler, "10Gi")
	sampler.Spec.Exclusive = true
	sampler.Spec.QueueName = "team-a"
	sampler.Spec.Template.Labels = map[string]string{kueueQueueLabel: "team-b", kueuePodGroupLabel: "old-group"}
	sampler.Spec.Template.Annotations = map[string]string{kueuePodGroupTotalCountAnno: "2"}
	sampler.Spec.Template.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}
	r := pluginReconciler(t, sampler)
	r.GPUResource = "example.com/gpu"
	settle(t, r, sampler.Name)
	pod := getPod(t, r, "orw-eval")
	if pod == nil || pod.Labels[kueueQueueLabel] != "team-a" || pod.Labels[kueuePodGroupLabel] != "" ||
		pod.Annotations[kueuePodGroupTotalCountAnno] != "" || len(pod.Spec.SchedulingGates) != 1 {
		t.Fatal("standalone sampler must use its own queue and a single admission gate")
	}
	req := pod.Spec.Containers[0].Resources.Requests[r.GPUResource]
	if req.Value() != 1 {
		t.Fatalf("custom plugin request = %s", req.String())
	}
}

func TestPluginRejectsTemplateDeviceRequests(t *testing.T) {
	trainer := trainerWorker("trainer", "job")
	trainer.Spec.Exclusive = true
	trainer.Spec.QueueName = "team-a"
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
