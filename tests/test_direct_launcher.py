from __future__ import annotations

import unittest
import shlex
import tempfile
from pathlib import Path
from unittest.mock import patch

from engine.q38_gb10.profiles import load_profile
from engine.q38_gb10.errors import EngineError
from runtime.direct_launcher import (
    DirectLaunchOptions,
    _assert_no_legacy_collision,
    _assert_launch_targets_stopped,
    _wait_for_ready,
    build_direct_plan,
    _remove_stale,
    status_direct,
)
from runtime.launcher import build_launch_plan, reference_environment


class DirectLauncherTests(unittest.TestCase):
    def test_a0_command_is_eager_without_spec_or_radix(self):
        plan = build_direct_plan(
            load_profile("a0-oracle"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        head = list(plan.head_command)
        self.assertIn("--disable-radix-cache", head)
        self.assertNotIn("--speculative-algorithm", head)
        self.assertIn("--cuda-graph-backend-decode=disabled", head)
        self.assertIn("/models/qwen:/model:ro", head)
        self.assertTrue(any(value.startswith("/") and value.endswith(":/root/.triton") for value in head))
        self.assertTrue(any("/flashinfer:/root/.cache/flashinfer" in value for value in head))
        self.assertTrue(any("/flashinfer:/root/.cache/sglang/flashinfer" in value for value in head))
        self.assertTrue(any("/tilelang:/root/.cache/tilelang" in value for value in head))
        self.assertTrue(any("/tilelang:/root/.cache/sglang/tilelang" in value for value in head))
        self.assertTrue(any("/cutlass:/root/.cache/cutlass" in value for value in head))
        self.assertTrue(any("/cutlass:/root/.cache/sglang/cutlass" in value for value in head))
        self.assertTrue(any("/inductor:/root/.cache/sglang/inductor" in value for value in head))
        self.assertTrue(any("/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2:ro" in value for value in head))
        self.assertIn("TORCH_FR_BUFFER_SIZE=2000", head)
        self.assertIn("TORCH_NCCL_DUMP_ON_TIMEOUT=1", head)
        self.assertIn("Q38_API_KEY", head)
        self.assertIn("/opt/q38-engine/runtime/container-entrypoint.sh", head)
        self.assertIn("--node-rank", head)

    def test_a3_command_has_graph_and_nextn(self):
        plan = build_direct_plan(load_profile("a3-nextn-graph"), DirectLaunchOptions(model_path="/models/qwen"))
        head = list(plan.head_command)
        self.assertIn("--speculative-algorithm", head)
        self.assertIn("NEXTN", head)
        self.assertIn("--cuda-graph-bs-decode", head)
        self.assertIn("--node-rank", list(plan.worker_command))
        self.assertEqual(plan.worker_ssh_command[0], "ssh")

    def test_a8_command_disables_only_draft_decode_graph(self):
        plan = build_direct_plan(
            load_profile("a8-nextn-draft-eager"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        self.assertEqual(plan.common_environment["Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH"], "0")
        head = list(plan.head_command)
        worker = list(plan.worker_command)
        self.assertIn("Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH=1", head)
        self.assertIn("Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH=0", head)
        self.assertIn("Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH=1", worker)
        self.assertIn("Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH=0", worker)

    def test_a7_command_keeps_target_graph_but_forces_draft_eager(self):
        plan = build_direct_plan(
            load_profile("a7-production-graph-safe"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        head = list(plan.head_command)
        self.assertIn("Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH=1", head)
        self.assertIn("Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH=0", head)
        self.assertIn("--prefill-max-requests", head)

    def test_profile_policy_cannot_be_reenabled_by_shell(self):
        with patch.dict("os.environ", {"Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH": "0"}, clear=False):
            plan = build_direct_plan(
                load_profile("a8-nextn-draft-eager"),
                DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
            )
        self.assertIn("Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH=1", list(plan.head_command))

    def test_reference_mapping_preserves_model_and_graph_buckets(self):
        profile = load_profile("a5-production-fp8")
        environment = reference_environment(profile, host="0.0.0.0", port=8888, dist_port=26400)
        self.assertEqual(environment["SERVED_MODEL_NAME"], profile.served_model_name)
        self.assertEqual(environment["CUDA_GRAPH_BS"], "1 2 3 4 5 6 7 8 10 12 14 16 20 24 28")
        self.assertEqual(environment["KV_CACHE_DTYPE"], "fp8_e4m3")

    def test_reference_environment_exports_graph_policy(self):
        environment = reference_environment(
            load_profile("a8-nextn-draft-eager"), host="0.0.0.0", port=8888, dist_port=26400
        )
        self.assertEqual(environment["Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH"], "1")
        self.assertEqual(environment["Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH"], "0")

    def test_reference_environment_exports_prefill_admission_bound(self):
        environment = reference_environment(
            load_profile("a5-production-fp8"), host="0.0.0.0", port=8888, dist_port=26400
        )
        self.assertEqual(environment["PREFILL_MAX_REQUESTS"], "1")

    def test_reference_environment_exports_lazy_radix_strategy(self):
        environment = reference_environment(
            load_profile("a5-production-fp8"), host="0.0.0.0", port=8888, dist_port=26400
        )
        self.assertEqual(environment["MAMBA_RADIX_CACHE_STRATEGY"], "extra_buffer_lazy")

    def test_reference_recipe_rejects_unexpressible_prefill_guard(self):
        plan = build_launch_plan(load_profile("a5-production-fp8"))
        self.assertFalse(plan.reference_compatible)
        self.assertIn("prefill-max-requests", plan.compatibility_note)

    def test_production_command_serializes_long_prefill_admission(self):
        plan = build_direct_plan(
            load_profile("a5-production-fp8"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        self.assertIn("--prefill-max-requests", list(plan.head_command))
        self.assertIn("prefill_max_requests", plan.profile)

    def test_direct_status_is_not_owned_without_state(self):
        # A live operator launch legitimately creates the repository state
        # file.  Isolate this negative-path unit test from that external
        # ownership record instead of deleting a real runtime file.
        with tempfile.TemporaryDirectory() as directory:
            with patch("runtime.direct_launcher.DIRECT_STATE_FILE", Path(directory) / "direct.json"):
                self.assertEqual(status_direct()["status"], "not-owned")

    def test_direct_plan_carries_mtu_preflight_option(self):
        plan = build_direct_plan(
            load_profile("a0-oracle"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen", skip_mtu_preflight=True),
        )
        self.assertTrue(plan.options["skip_mtu_preflight"])

    def test_image_id_mismatch_is_opt_in_diagnostic(self):
        strict = build_direct_plan(
            load_profile("a7-production-graph-safe"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        self.assertFalse(strict.options["allow_image_id_mismatch"])
        with patch.dict("os.environ", {"Q38_ALLOW_IMAGE_ID_MISMATCH": "1"}, clear=False):
            diagnostic = build_direct_plan(
                load_profile("a7-production-graph-safe"),
                DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
            )
        self.assertTrue(diagnostic.options["allow_image_id_mismatch"])

    def test_worker_command_quotes_the_complete_remote_shell_script(self):
        plan = build_direct_plan(
            load_profile("a0-oracle"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        rendered = shlex.join(plan.worker_ssh_command)
        self.assertIn(" sh -lc ", rendered)
        # The final SSH argument must itself be quoted for the remote shell;
        # otherwise ``sh -lc`` executes only ``docker`` and treats ``run`` as
        # its $0 argument.
        self.assertTrue(plan.worker_ssh_command[-1].startswith("'docker run"))

    def test_huggingface_snapshot_mounts_sibling_blobs(self):
        # Snapshot files are relative symlinks to ``../../blobs``.  The direct
        # launcher keeps /model stable but must expose the blob target too.
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "models--qwen"
            snapshot = repo / "snapshots" / "abc"
            blobs = repo / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            plan = build_direct_plan(
                load_profile("a0-oracle"),
                DirectLaunchOptions(model_path=str(snapshot), worker_model_path="/worker/models/qwen"),
            )
            head = list(plan.head_command)
            self.assertIn(f"{blobs}:/blobs:ro", head)

    def test_remote_snapshot_blob_mount_is_rendered_without_local_worker_path(self):
        remote_snapshot = "/home/gx10-02/.cache/huggingface/hub/models--qwen/snapshots/abc"
        plan = build_direct_plan(
            load_profile("a0-oracle"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path=remote_snapshot),
        )
        self.assertIn("/home/gx10-02/.cache/huggingface/hub/models--qwen/blobs:/blobs:ro", list(plan.worker_command))

    def test_api_key_is_not_embedded_in_generated_argv(self):
        with patch.dict("os.environ", {"Q38_API_KEY": "do-not-leak"}, clear=False):
            plan = build_direct_plan(
                load_profile("a0-oracle"),
                DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
            )
        self.assertNotIn("do-not-leak", " ".join(plan.head_command))
        self.assertIn("Q38_API_KEY", plan.head_command)

    def test_raw_canary_controls_are_explicit_and_default_safe(self):
        plan = build_direct_plan(
            load_profile("a0-oracle"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        head = list(plan.head_command)
        self.assertIn("Q38_RAW_TOKEN_CANARY=1", head)
        self.assertIn("Q38_ZERO_TOKEN_ID=0", head)
        self.assertIn("Q38_ZERO_RUN_THRESHOLD=3", head)
        self.assertIn("Q38_FORCE_RADIX_MISS_ON_CANARY=1", head)
        self.assertIn("Q38_ALLOW_CONTINUE_EMPTY_CACHE=0", head)
        self.assertIn("SGLANG_SANITIZE_NAN_LOGITS=1", head)
        self.assertIn("SGLANG_ENABLE_ASYNC_ASSERT=0", head)
        self.assertIn("SGLANG_LOG_DECODE_GRAPH_KEY=0", head)
        self.assertIn("Q38_DISABLE_KDA_QSA=0", head)

    def test_graph_replay_logging_is_explicitly_propagated(self):
        with patch.dict("os.environ", {"SGLANG_LOG_DECODE_GRAPH_KEY": "1"}, clear=False):
            plan = build_direct_plan(
                load_profile("a2-target-graph"),
                DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
            )
        self.assertIn("SGLANG_LOG_DECODE_GRAPH_KEY=1", list(plan.head_command))
        self.assertIn("SGLANG_LOG_DECODE_GRAPH_KEY=1", list(plan.worker_command))

    def test_kda_qsa_disable_switch_is_propagated_to_both_ranks(self):
        with patch.dict("os.environ", {"Q38_DISABLE_KDA_QSA": "1"}, clear=False):
            plan = build_direct_plan(
                load_profile("a1-nextn-eager"),
                DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
            )
        self.assertEqual(plan.common_environment["Q38_DISABLE_KDA_QSA"], "1")
        self.assertIn("Q38_DISABLE_KDA_QSA=1", list(plan.head_command))
        self.assertIn("Q38_DISABLE_KDA_QSA=1", list(plan.worker_command))

    def test_raw_canary_can_be_disabled_only_by_explicit_environment(self):
        with patch.dict(
            "os.environ",
            {
                "Q38_RAW_TOKEN_CANARY": "0",
                "Q38_ZERO_RUN_THRESHOLD": "4",
                "Q38_FORCE_RADIX_MISS_ON_CANARY": "0",
                "Q38_ALLOW_CONTINUE_EMPTY_CACHE": "1",
            },
            clear=False,
        ):
            plan = build_direct_plan(
                load_profile("a0-oracle"),
                DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
            )
        head = list(plan.head_command)
        self.assertIn("Q38_RAW_TOKEN_CANARY=0", head)
        self.assertIn("Q38_ZERO_RUN_THRESHOLD=4", head)
        self.assertIn("Q38_FORCE_RADIX_MISS_ON_CANARY=0", head)
        self.assertIn("Q38_ALLOW_CONTINUE_EMPTY_CACHE=1", head)

    def test_malformed_deployment_port_fails_as_engine_error(self):
        with patch.dict("os.environ", {"PORT": "not-an-int"}, clear=False):
            with self.assertRaises(EngineError):
                DirectLaunchOptions().resolved()

    def test_legacy_container_collision_fails_closed(self):
        options = DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen").resolved()
        with patch(
            "runtime.direct_launcher._running_container_names",
            return_value=(
                {"qwen38-flash-next-head"},
                {"qwen38-flash-next-worker"},
            ),
        ):
            with self.assertRaises(EngineError):
                _assert_no_legacy_collision(options)

    def test_ready_timeout_must_be_positive(self):
        options = DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen").resolved()
        with self.assertRaises(EngineError):
            _wait_for_ready(options, timeout_s=0)
        with self.assertRaises(EngineError):
            _wait_for_ready(options, timeout_s=float("inf"))

    def test_running_target_container_fails_closed(self):
        options = DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen").resolved()
        with patch("runtime.direct_launcher._container_running", side_effect=[True, False]):
            with self.assertRaises(EngineError):
                _assert_launch_targets_stopped(options)

    def test_remote_remove_quotes_complete_shell_script(self):
        with patch("runtime.direct_launcher._run") as run:
            _remove_stale("q38-engine-worker", remote="gx10-02@192.168.100.11")
        command = run.call_args.args[0]
        self.assertEqual(command[:7], ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "gx10-02@192.168.100.11", "sh"))
        self.assertEqual(command[7], "-lc")
        self.assertTrue(command[8].startswith("'docker rm -f"))


if __name__ == "__main__":
    unittest.main()
