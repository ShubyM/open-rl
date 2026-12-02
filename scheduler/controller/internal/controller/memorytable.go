package controller

import (
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// DefaultTPUMemory is HBM per chip, keyed on the value of GKE's TPU
// accelerator node label. A TPU node reports its chips but not their memory.
var DefaultTPUMemory = map[string]int64{
	"tpu-v5-lite-device":   16 * placement.GiB,
	"tpu-v5-lite-podslice": 16 * placement.GiB,
	"tpu-v6e-slice":        32 * placement.GiB,
	"tpu-v5p-slice":        95 * placement.GiB,
	"tpu7x":                192 * placement.GiB,
}
