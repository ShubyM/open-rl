# openrl.* settings

The settings are not listed here, on purpose. The server you are connected to
describes them in one place: the JSON Schema `components.schemas.OpenRLSettings`
in its OpenAPI document. `/docs` renders the same schema for a human, and
`get_server_capabilities` points at it as `openrl.settings_schema_url`. Read it
from the server, so the answer is for the deployment you are using and its release:

```bash
curl -s $OPENRL/openapi.json | jq '.components.schemas.OpenRLSettings.properties'
```

## Reading the schema

- `properties` are the settings, keyed by their wire name, `openrl.<name>`.
- `type` is `integer`, `boolean` or `string`; `minimum` and `maximum` bound an integer;
  `enum` lists the allowed strings.
- `anyOf: [X, {type: null}]` with `default: null` is a setting that is unset unless you pass it.
- `description` says what the setting does and which fine-tuning type it applies to.
- `additionalProperties: false`: an `openrl.` key that is not in `properties` is a 400.

## Passing settings

Settings travel in `user_metadata` or `TINKER_TAGS`. Highest precedence first:

1. Model `user_metadata` on `create_model` (overrides the session for that model).
2. Session `user_metadata` on `create_session` (applies to every model in the session).
3. Client environment `TINKER_TAGS=openrl.key=value,openrl.other=value` (for scripts that
   cannot pass `user_metadata`; the SDK splits `TINKER_TAGS` on commas, so values cannot
   contain commas).

Values are strings on the wire: `"true"`, `"8"`. A bad value or an unknown key is a 400
that names the setting and says what it should be.

`openrl.trainer_gpus` is a deprecated alias for `openrl.trainer_device_count`. Set only
one name: the server merges all metadata layers before checking the alias pair, so
providing both names with different values (even across `TINKER_TAGS`, session, and model
metadata) fails with HTTP 400 rather than using the higher-precedence layer.

```python
client = tinker.ServiceClient(base_url=..., user_metadata={"openrl.fine_tuning_type": "full"})
```

On servers using a GPU device plugin, full fine-tuning defaults to dedicated devices
when at least one role uses GPU. Leave `openrl.exclusive` and `openrl.fft_cpu_offload`
unset for those jobs; the server rejects `openrl.exclusive=false` and
`openrl.fft_cpu_offload=true`. Single-device TPU-only full fine-tuning still requires
explicit `openrl.exclusive=true`. LoRA jobs can still share a runtime. Evaluating a
saved FFT model uses the current server's allocation policy even if training used a
shared GPU.

Common areas in `OpenRLSettings` (check the live schema for exact names, bounds, and enums):
fine-tuning mode and FFT controls (`fine_tuning_type`, `weight_sync`, `fft_seed`, `fft_cpu_offload`),
precision (`sampler_dtype`, `master_dtype`), accelerator selection (`trainer_accel_prefs`,
`sampler_accel_prefs`), multi-device scaling (`exclusive`, `trainer_backend`,
`trainer_device_count`, `trainer_cp`, `sampler_device_count`, `sampler_replicas`),
launch overlap (`recipe`), and log correlation (`client_log_id`).

Which settings a server accepts depends on how it runs workers: several are refused
outside the Kubernetes deployment (`openrl.worker_launcher` in capabilities is not
`scheduler`), and the 400 says so. The decision guide for bigger models, which turns
on `openrl.exclusive`, `openrl.trainer_backend`, `openrl.trainer_device_count`, and
`openrl.sampler_device_count`, is in `lifecycle.md`.
