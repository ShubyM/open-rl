import asyncio
import os
import unittest
from collections import defaultdict
from unittest.mock import patch

from server import api_server
from server.model_metadata import get_model_metadata
from server.scheduler_worker_manager import describe_worker, kueue_spec
from server.session_registry import SessionRegistry
from server.store import InMemoryStateStore, InMemoryStore
from server.worker_manager import owner_id, owner_of, runtime_of
from tests.api_client import asgi_client, post_json


class InMemorySamplingStore:
  def __init__(self):
    self.pending: dict[str, set[str]] = defaultdict(set)
    self.failed: list[tuple[str, str, dict]] = []

  def add(self, pool: str, job: str) -> None:
    self.pending[pool].add(job)

  async def pending_jobs(self, pool: str) -> set[str]:
    return set(self.pending.get(pool, set()))

  async def fail_job(self, pool: str, job: str, result: dict) -> int:
    if job not in self.pending.get(pool, set()):
      return 0
    self.pending[pool].discard(job)
    self.failed.append((pool, job, result))
    return 1


class RuntimeManager:
  def __init__(self):
    self.ensured = []
    self.released = []
    self.released_models = []
    self.live_samplers: set[str] = set()

  def ensure(self, model_id, role, *, wait_failed=True):
    self.ensured.append((model_id, role))
    if role == "sampler":
      self.live_samplers.add(runtime_of(model_id)[1])

  def release(self, model_id):
    self.released_models.append(model_id)
    self.live_samplers.discard(runtime_of(model_id)[1])

  def release_owner(self, owner):
    self.released.append(owner)
    self.live_samplers = {r for r in self.live_samplers if owner_id(r) != owner}
    return {"test-base"} if owner == "test-base" else set()

  def sampler_exists(self, model_id):
    return runtime_of(model_id)[1] in self.live_samplers

  def inspect_owner(self, owner):
    # What the model view sees: one entry per (model, role) ensured so far,
    # under the owner and runtime id the real launchers would use.
    return [
      {
        "role": role,
        "model_id": runtime_of(model_id)[1],
        "state": "ready",
        "detail": f"fake-{model_id}-{role} on node-a",
        "workload": f"fake-{model_id}-{role}",
        "node": "node-a",
        "age_seconds": 5.0,
      }
      for model_id, role in self.ensured
      if owner_of(model_id) == owner
    ]


class SessionLifecycleTest(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.store = InMemoryStore()
    self.state = InMemoryStateStore()
    self.enterContext(patch.object(api_server, "state", self.state))
    self.manager = RuntimeManager()
    self.registry = SessionRegistry(self.state)
    self.enterContext(patch.object(api_server, "store", self.store))
    self.enterContext(patch.object(api_server, "get_store", return_value=self.store))
    self.enterContext(patch("server.worker_manager.get_state_store", return_value=self.state))
    self.enterContext(patch.object(api_server, "session_registry", self.registry))
    self.enterContext(patch.object(api_server, "worker_manager", self.manager))
    self.enterContext(patch.dict(os.environ, {"SAMPLING_BACKEND": "vllm", "OPEN_RL_ENABLE_FFT": "true"}))
    self.enterContext(patch.object(api_server, "owner_locks", defaultdict(asyncio.Lock)))

  async def asyncSetUp(self):
    self.client = await self.enterAsyncContext(asgi_client())

  async def post(self, path, body, **kwargs):
    return await post_json(self.client, path, body, **kwargs)

  async def expire(self, session_id):
    # What the store does on its own once the heartbeats stop.
    await self.state.delete_values(f"open_rl:session:{session_id}")

  async def reap(self):
    for owner in await self.registry.owners():
      await api_server.reap_owner(owner)

  async def test_shared_lora_owner_outlives_the_session_that_created_it(self):
    # Pools keep requests in Redis, which this test has none of, and reaping an owner deletes its pools' empty streams.
    self.enterContext(patch.dict(os.environ, {"SAMPLING_BACKEND": "torch"}))
    training = (await self.post("create_session", {}))["session_id"]
    adapter = (await self.post("create_model", {"base_model": "test-base", "session_id": training}))["request_id"]
    fft_body = {"base_model": "fft-base", "session_id": training, "user_metadata": {"openrl.fine_tuning_type": "full"}}
    fft_model = (await self.post("create_model", fft_body))["request_id"]
    await self.state.set_value("open_rl:trainer_ready:test-base", "1")
    sampling = (await self.post("create_session", {}))["session_id"]
    await self.post("create_sampling_session", {"model_path": f"tinker://{adapter}/sampler_weights/test", "session_id": sampling})
    self.assertEqual(self.manager.ensured, [(adapter, "trainer"), (fft_model, "trainer")])

    await self.expire(training)
    await self.reap()
    self.assertEqual(self.manager.released, [fft_model.lower()])

    await self.expire(sampling)
    await self.reap()
    self.assertEqual(self.manager.released, [fft_model.lower(), "test-base"])
    self.assertIsNone(await self.state.get_value("open_rl:trainer_ready:test-base"))
    self.assertEqual(await self.registry.owners(), [])

  async def test_an_exclusive_lora_model_has_its_own_runtime(self):
    # Pools keep requests in Redis, which this test has none of, and deleting a job fails its pool requests.
    self.enterContext(patch.dict(os.environ, {"SAMPLING_BACKEND": "torch"}))
    session = (await self.post("create_session", {}))["session_id"]
    shared = (await self.post("create_model", {"base_model": "test-base", "session_id": session}))["request_id"]
    exclusive_metadata = {"openrl.exclusive": "true"}
    body = {"base_model": "test-base", "session_id": session, "user_metadata": exclusive_metadata}
    exclusive = (await self.post("create_model", body))["request_id"]

    self.assertEqual(await self.registry.owners(), sorted(["test-base", exclusive.lower()]))
    self.assertEqual([r["model_id"] for r in await self.store.get_requests(active_set_id="test-base-1")], [shared])
    self.assertEqual([r["model_id"] for r in await self.store.get_requests(active_set_id=f"{exclusive}-1")], [exclusive])

    await self.post("delete_model", {"model_id": shared})
    self.assertEqual(self.manager.released_models, [])
    await self.post("delete_model", {"model_id": exclusive})
    self.assertEqual(self.manager.released_models, [exclusive])

  async def test_deleting_a_job_frees_its_adapter_or_its_workers(self):
    # Pools keep requests in Redis, which this test has none of, and deleting a job fails its pool requests.
    self.enterContext(patch.dict(os.environ, {"SAMPLING_BACKEND": "torch"}))
    session = (await self.post("create_session", {}))["session_id"]
    shared = (await self.post("create_model", {"base_model": "test-base", "session_id": session}))["request_id"]
    body = {"base_model": "test-base", "session_id": session, "user_metadata": {"openrl.exclusive": "true"}}
    exclusive = (await self.post("create_model", body))["request_id"]
    await self.store.get_requests(active_set_id="test-base-1")
    await self.store.get_requests(active_set_id=f"{exclusive}-1")

    await self.post("delete_model", {"model_id": shared})
    await self.post("delete_model", {"model_id": exclusive})

    # The shared trainer drops one adapter; the exclusive job's workers shut down.
    self.assertEqual([(r["op"], r["model_id"]) for r in await self.store.get_requests(active_set_id="test-base-1")], [("delete_model", shared)])
    self.assertEqual([r["op"] for r in await self.store.get_requests(active_set_id=f"{exclusive}-1")], ["shutdown_workers"])
    self.assertEqual(self.manager.released_models, [exclusive])

  async def test_an_owner_stays_listed_until_forgotten(self):
    await self.registry.attach("a", "base")
    self.assertTrue(await self.registry.in_use("base"))
    await self.expire("a")
    self.assertFalse(await self.registry.in_use("base"))
    self.assertEqual(await self.registry.owners(), ["base"])
    await self.registry.forget("base")
    self.assertEqual(await self.registry.owners(), [])

  async def test_a_session_attaching_during_teardown_waits_for_it(self):
    # Without FFT, a session on the bare base model shares the base model's LoRA owner. Pools keep requests in Redis,
    # which this test has none of, and reaping an owner deletes its pools' empty streams.
    self.enterContext(patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "false", "SAMPLING_BACKEND": "torch"}))
    await self.registry.attach("a", "test-base")
    await self.expire("a")
    loop = asyncio.get_running_loop()
    slow = asyncio.Event()

    def release_owner(owner):
      self.manager.released.append(owner)
      loop.call_soon_threadsafe(slow.set)
      return {"test-base"}

    self.manager.release_owner = release_owner
    reap = asyncio.create_task(api_server.reap_owner("test-base"))
    await slow.wait()  # the reaper has decided and is mid-delete
    await api_server.bind_session("b", "test-base")
    await reap
    self.assertEqual(self.manager.released, ["test-base"])
    self.assertTrue(await self.registry.in_use("test-base"))
    self.assertEqual(await self.registry.owners(), ["test-base"])

  async def test_a_heartbeat_for_an_unknown_session_opens_it(self):
    await self.registry.heartbeat("after-a-wiped-store")
    self.assertTrue(await self.registry.live("after-a-wiped-store"))

  async def test_finishing_a_session_releases_its_workers(self):
    self.enterContext(patch.dict(os.environ, {"SAMPLING_BACKEND": "torch"}))
    session = (await self.post("create_session", {}))["session_id"]
    body = {"base_model": "test-base", "session_id": session, "user_metadata": {"openrl.exclusive": "true"}}
    model_id = (await self.post("create_model", body))["request_id"]
    self.assertTrue(await self.registry.live(session))

    response = await self.post(f"sessions/{session}/finish", {"reason": {"type": "success"}, "detail": None})
    self.assertEqual(response, {"status": "ok"})
    self.assertFalse(await self.registry.live(session))

    await self.reap()
    self.assertEqual(self.manager.released, [model_id.lower()])

    # Finishing an already-finished or unknown session is idempotent.
    again = await self.post(f"sessions/{session}/finish", {})
    self.assertEqual(again, {"status": "ok"})

  def _set_env(self, **values: str) -> None:
    previous = {k: os.environ.get(k) for k in values}
    os.environ.update(values)

    def restore() -> None:
      for k, old in previous.items():
        if old is None:
          os.environ.pop(k, None)
        else:
          os.environ[k] = old

    self.addCleanup(restore)

  async def test_reaping_exclusive_rl_model_completes_it_for_post_session_eval(self):
    self._set_env(SAMPLING_BACKEND="torch", OPEN_RL_KUEUE_QUEUE="gpu-queue")
    training = (await self.post("create_session", {}))["session_id"]
    body = {"base_model": "test-base", "session_id": training, "user_metadata": {"openrl.exclusive": "true", "openrl.recipe": "rl"}}
    model_id = (await self.post("create_model", body))["request_id"]

    # While active, an exclusive RL sampler joins the trainer+sampler gang.
    os.environ["SAMPLING_BACKEND"] = "vllm"
    active_spec = kueue_spec(describe_worker(model_id, "sampler"))
    self.assertEqual(active_spec["podGroupSize"], 2)
    self.assertIn("podGroup", active_spec)

    # Finishing and reaping marks the exclusive model completed so a later eval sampler is single-pod.
    os.environ["SAMPLING_BACKEND"] = "torch"
    await self.post(f"sessions/{training}/finish", {"reason": {"type": "success"}, "detail": None})
    await self.reap()

    meta = await get_model_metadata(self.state, model_id)
    self.assertIsNotNone(meta)
    self.assertEqual(meta.status, "completed")
    self.assertIsNotNone(meta.completed_at)
    first_completed_at = meta.completed_at

    eval_session = (await self.post("create_session", {}))["session_id"]
    os.environ["SAMPLING_BACKEND"] = "vllm"
    await self.post("create_sampling_session", {"model_path": f"tinker://{model_id}/sampler_weights/final", "session_id": eval_session})
    eval_spec = kueue_spec(describe_worker(model_id, "sampler"))
    self.assertEqual(eval_spec.get("queueName"), "gpu-queue")
    self.assertNotIn("podGroup", eval_spec)
    self.assertNotIn("podGroupSize", eval_spec)

    # Reaping the eval session preserves the original completion timestamp.
    os.environ["SAMPLING_BACKEND"] = "torch"
    await self.post(f"sessions/{eval_session}/finish", {"reason": {"type": "success"}, "detail": None})
    await self.reap()
    after = await get_model_metadata(self.state, model_id)
    self.assertEqual(after.completed_at, first_completed_at)

  async def test_reconcile_allows_post_session_eval_of_deleted_exclusive_and_shared_models(self):
    self._set_env(SAMPLING_BACKEND="torch")
    training = (await self.post("create_session", {}))["session_id"]
    excl_body = {"base_model": "test-base", "session_id": training, "user_metadata": {"openrl.exclusive": "true", "openrl.recipe": "rl"}}
    excl = (await self.post("create_model", excl_body))["request_id"]
    shared = (await self.post("create_model", {"base_model": "test-base", "session_id": training}))["request_id"]

    await self.post("delete_model", {"model_id": excl})
    await self.post("delete_model", {"model_id": shared})

    # Deleting an exclusive model forgets its owner even while the old training session is still live.
    self.assertFalse(await self.registry.in_use(owner_of(excl)))

    # A racing pending request for the deleted exclusive model is failed without recreating its sampler.
    sampling = InMemorySamplingStore()
    excl_pool = (await get_model_metadata(self.state, excl)).pool(excl)
    shared_pool = (await get_model_metadata(self.state, shared)).pool(shared)
    ensured_before = len(self.manager.ensured)
    sampling.add(excl_pool, excl)
    await api_server.reconcile_job(sampling, excl_pool, excl)
    self.assertEqual(len(sampling.failed), 1)
    self.assertEqual(len(self.manager.ensured), ensured_before)

    # A fresh eval session sampling either deleted model's checkpoints is served and never killed by reconcile.
    eval_session = (await self.post("create_session", {}))["session_id"]
    os.environ["SAMPLING_BACKEND"] = "vllm"
    await self.post("create_sampling_session", {"model_path": f"tinker://{excl}/sampler_weights/final", "session_id": eval_session})
    await self.post("create_sampling_session", {"model_path": f"tinker://{shared}/sampler_weights/final", "session_id": eval_session})

    sampling.failed.clear()
    sampling.add(excl_pool, excl)
    sampling.add(shared_pool, shared)
    await api_server.reconcile_job(sampling, excl_pool, excl)
    await api_server.reconcile_job(sampling, shared_pool, shared)
    self.assertEqual(sampling.failed, [])

    # If the eval sampler transiently disappears while the eval session is live, reconcile restores it instead of failing.
    self.manager.live_samplers.clear()
    ensured_before = len(self.manager.ensured)
    await api_server.reconcile_job(sampling, excl_pool, excl)
    self.assertEqual(sampling.failed, [])
    self.assertEqual(self.manager.ensured[ensured_before:], [(excl, "sampler")])
