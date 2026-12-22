package main

import "testing"

func TestParseGPUAllocator(t *testing.T) {
	for _, tc := range [][4]string{
		{"", "", "", ""},
		{"device-plugin", "", "", "nvidia.com/gpu"},
		{" DEVICE-PLUGIN ", " example.com/gpu ", " nvidia.com/gpu.memory ", "example.com/gpu"},
		{"device-plugin", "mykubernetes.io/gpu", "", "mykubernetes.io/gpu"},
	} {
		if _, res, _, err := parseGPUAllocator(tc[0], tc[1], tc[2]); err != nil || res != tc[3] {
			t.Errorf("parseGPUAllocator(%q,%q,%q) = (%q,%v), want %q", tc[0], tc[1], tc[2], res, err, tc[3])
		}
	}
	for _, tc := range [][3]string{
		{"", "nvidia.com/gpu", ""},
		{"dra", "nvidia.com/gpu", ""},
		{"dra", "", "nvidia.com/gpu.memory"},
		{"bogus", "", ""},
		{"device-plugin", "gpu", ""},
		{"device-plugin", "requests.nvidia.com/gpu", ""},
		{"device-plugin", "foo.kubernetes.io/gpu", ""},
		{"device-plugin", "foo.k8s.io/gpu", ""},
		{"device-plugin", "example.com/gpu", "bad label"},
	} {
		if _, _, _, err := parseGPUAllocator(tc[0], tc[1], tc[2]); err == nil {
			t.Errorf("parseGPUAllocator(%q,%q,%q) succeeded, want error", tc[0], tc[1], tc[2])
		}
	}
}
