import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    AdaptiveStepSlot,
    resolve_candidate_steps_from_config,
)
from sglang.srt.speculative.spec_decoding_metrics import populate_spec_info
from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


class TestAdaptiveStepSlot(CustomTestCase):
    def _make_params_from_config(self, initial_steps: int, config: dict):
        return AdaptiveStepSlot(initial_steps=initial_steps, cfg=config)

    def test_initial_steps_snaps_to_middle_when_missing(self):
        params = self._make_params_from_config(2, {"candidate_steps": [1, 3, 7]})

        self.assertEqual(params.candidate_steps, [1, 3, 7])
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

    def test_update_respects_warmup_and_interval(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 2,
            },
        )

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_empty_batches_do_not_consume_warmup_or_shift_steps(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 1,
            },
        )

        self.assertFalse(params.update([]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_update_scales_up_across_candidates(self):
        params = self._make_params_from_config(
            1,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_update_can_scale_down_across_candidates_in_one_recompute(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
            },
        )

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_exact_rise_threshold_does_not_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertFalse(params.update([2, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.5)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_exact_drop_threshold_does_downshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
                "up_hysteresis": 0.5,
            },
        )

        self.assertTrue(params.update([0, 1]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.5)

    def test_hysteresis_can_prevent_premature_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.75,
            },
        )

        self.assertFalse(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([4, 4]))
        self.assertEqual(params.current_steps, 7)

    def test_downshift_needs_consecutive_checks_and_resets_after_change(self):
        slot = AdaptiveStepSlot(
            3,
            {
                "candidate_steps": [1, 2, 3, 4],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 4,
                "downshift_confirmations": 3,
            },
        )

        def check(accepted):
            for _ in range(4):
                slot.update([accepted])
            return slot.current_steps

        self.assertEqual(check(3), 4)
        self.assertEqual([check(n) for n in (2, 2, 3, 2, 2)], [4] * 5)
        self.assertEqual(check(2), 3)
        self.assertEqual([check(1) for _ in range(3)], [3, 3, 2])
        self.assertEqual(check(2), 3)

    def test_downshift_confirmations_require_positive_integer(self):
        for invalid in (0, -1, False, 1.5, "2"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "downshift_confirmations"):
                    AdaptiveStepSlot(
                        2,
                        {"candidate_steps": [1, 2], "downshift_confirmations": invalid},
                    )

    def test_down_hysteresis_can_prevent_premature_downshift(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": -0.75,
            },
        )

        self.assertFalse(params.update([2, 2]))
        self.assertEqual(params.current_steps, 7)

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

    def test_multi_batch_sequence_can_ramp_up_then_back_down(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 0.5,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
                "down_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([4, 4]))
        self.assertEqual(params.current_steps, 7)
        self.assertEqual(params.ema_accept_len, 3.0)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 1.5)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.75)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.375)

    def test_zero_step_mixed_slot_drops_probes_and_rechecks(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [0, 3],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.0)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)

    def test_ceiling_coeff_caps_steps(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "ceiling_coeff": 1.0,
            },
        )
        # Force low ema to trigger ceiling
        params.ema_accept_len = 1.0
        self.assertTrue(params.update([1, 1]))
        # ceiling = ceil(1.0 * 1.0) = 1, target capped to 1
        self.assertEqual(params.current_steps, 1)


class TestAdaptiveSpeculativeParams(CustomTestCase):
    def test_windowed_policy_uses_same_depth_and_counts_every_result(self):
        path = (
            Path(__file__).resolve().parents[4]
            / "examples/runtime/engine/adaptive_request_local.json"
        )
        policy = AdaptiveSpeculativeParams(initial_steps=2, cfg_path=str(path))
        policy.set_cuda_graph_bs([1, 2, 4, 8])
        choose = policy.get_steps_for_requests
        a, b = (SimpleNamespace(adaptive_spec_slot=None) for _ in range(2))
        self.assertEqual(choose([a]), 4)
        slot = a.adaptive_spec_slot
        # The initial probe averages one accepted draft, so choose two.
        for _ in range(23):
            slot.record(1, 5)
        self.assertEqual(choose([a, b]), 2)
        for _ in range(32):
            slot.record(0, 3)
        self.assertEqual(choose([a]), 4)
        slot.record(1, 5)
        self.assertEqual(choose([a]), 2)
        slot.record(4, 5)  # A late result from the previous depth.
        for _ in range(127):
            slot.record(2, 3)
        self.assertEqual(choose([a]), 2)
        slot.record(2, 3)
        self.assertEqual(choose([a]), 3)
        self.assertEqual(slot.depth_histogram, [0, 0, 160, 0, 25])
        self.assertEqual(choose([b]), 4)

    def test_window_mean_ignores_order_and_short_dips(self):
        cfg = {
            "request_local": True,
            "initial_probe_rounds": 8,
            "acceptance_window": 64,
            "1": {"candidate_steps": [1, 2, 3, 4]},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(cfg, f)
            f.flush()
            policy = AdaptiveSpeculativeParams(initial_steps=2, cfg_path=f.name)
        for probe in ([4] * 6 + [0] * 2, [0] * 2 + [4] * 6):
            req = SimpleNamespace(adaptive_spec_slot=None)
            self.assertEqual(policy.get_steps_for_requests([req]), 4)
            slot = req.adaptive_spec_slot
            for n in probe + [0] * 63:
                slot.record(n, 5)
                self.assertEqual(slot.current_steps, 4)
            slot.record(0, 5)
            self.assertEqual(slot.current_steps, 1)

    def test_invalid_acceptance_windows(self):
        for extra in (
            {"acceptance_window": 0},
            {"acceptance_window": True},
            {"initial_probe_rounds": 4},
            {"initial_probe_rounds": 5, "acceptance_window": 4},
            {"request_local": False, "acceptance_window": 16},
        ):
            with self.subTest(extra=extra), tempfile.NamedTemporaryFile("w") as f:
                json.dump(
                    {"request_local": True, "1": {"candidate_steps": [1, 2]}, **extra},
                    f,
                )
                f.flush()
                with self.assertRaises(ValueError):
                    resolve_candidate_steps_from_config(f.name)

    def test_pending_downshifts_are_request_local(self):
        cfg = {
            "request_local": True,
            "ema_alpha": 1,
            "update_interval": 1,
            "warmup_batches": 0,
            "1": {"candidate_steps": [1, 2, 3, 4], "downshift_confirmations": 3},
            "2": {"candidate_steps": [2]},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(cfg, f)
            f.flush()
            policy = AdaptiveSpeculativeParams(initial_steps=2, cfg_path=f.name)
        a, b = (SimpleNamespace(adaptive_spec_slot=None) for _ in range(2))
        choose = policy.get_steps_for_requests
        for req in (a, b):
            self.assertEqual(choose([req]), 2)
            req.adaptive_spec_slot.record(2, 3)
            self.assertEqual(choose([req]), 3)
        for _ in range(2):
            a.adaptive_spec_slot.record(1, 4)
        b.adaptive_spec_slot.record(1, 4)
        self.assertEqual(choose([a, b]), 2)
        self.assertEqual(choose([a]), 3)
        a.adaptive_spec_slot.record(1, 4)
        self.assertEqual(choose([a]), 2)
        self.assertEqual(choose([b]), 3)

    def test_request_histories_survive_batch_changes(self):
        cfg = {
            "request_local": True,
            "ema_alpha": 1,
            "update_interval": 1,
            "warmup_batches": 0,
            "1": {"candidate_steps": [1, 2, 3, 4]},
            "4": {"candidate_steps": [2]},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(cfg, f)
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=2, cfg_path=f.name)
        params.set_cuda_graph_bs([1, 2, 4])
        a, b, c = (SimpleNamespace(adaptive_spec_slot=None) for _ in range(3))
        choose = params.get_steps_for_requests
        self.assertEqual(choose([a]), 2)
        a.adaptive_spec_slot.record(2, 3)
        self.assertEqual(choose([a]), 3)
        a.adaptive_spec_slot.record(3, 4)
        self.assertEqual(choose([a]), 4)
        # The scheduler's batch feedback must never train the next request.
        self.assertIsNone(params.on_verify_complete([4], 1))
        self.assertEqual(choose([b]), 2)
        b.adaptive_spec_slot.record(0, 3)
        self.assertEqual(choose([b]), 1)
        self.assertEqual(choose([b, a]), 1)
        self.assertEqual(choose([a, b]), 1)
        self.assertEqual(choose([a, b, c]), 2)
        self.assertEqual(choose([a]), 4)
        self.assertEqual(choose([b]), 1)
        self.assertEqual(choose([c]), 2)
        a.adaptive_spec_slot.record(0, 5)
        self.assertEqual(choose([a]), 1)

        # The launch width and current width both differ from prior widths.
        info = {}
        populate_spec_info(
            info,
            num_draft_tokens=3,
            completion_tokens=8,
            verify_ct=3,
            num_correct_drafts=5,
            num_cap_tokens=None,
            num_block_accept_tokens=None,
            correct_drafts_histogram=None,
            cap_lens_histogram=None,
            depth_histogram=a.adaptive_spec_slot.depth_histogram,
        )
        self.assertEqual(info["spec_num_proposed_drafts"], 9)
        self.assertEqual(info["spec_accept_rate"], 5 / 9)

    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5], "up_hysteresis": 0.3},
                    "32": {"candidate_steps": [1, 2]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=5, cfg_path=f.name)
        self.assertEqual(params._bs_list, [1, 32])
        # Slots are built straight from the config; the launch flag never pollutes
        # them. initial_steps just selects the smallest slot's starting step.
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[1].up_hysteresis, 0.3)
        self.assertEqual(params._slots[32].candidate_steps, [1, 2])

    def test_launch_flag_not_injected_into_slots(self):
        # initial_steps lives only in a larger slot. It must NOT be merged into
        # any other slot's candidates: slots come straight from the config.
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [1, 3, 7]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=7, cfg_path=f.name)
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[8].candidate_steps, [1, 3, 7])
        # The slot that does not own initial_steps starts at its own median.
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[8].current_steps, 7)

    def test_invalid_config_raises(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"not_a_bs": "bad"}, f)
            f.flush()
            with self.assertRaises(ValueError):
                AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)

    def test_entry_hysteresis_overrides_global(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "up_hysteresis": 0.5,
                    "1": {"candidate_steps": [1, 3], "up_hysteresis": 0.1},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)
        self.assertEqual(params._slots[1].up_hysteresis, 0.1)


class TestBatchSizeRouting(CustomTestCase):
    """BS-aware routing: batch size selects the slot, CUDA-graph BS pads first."""

    def _params(self):
        # Slots: bs=1 -> [1,3,5,7], bs=8 -> [0,1,3], bs=32 -> [0,1].
        return AdaptiveSpeculativeParams(initial_steps=3)

    def test_routes_to_floor_slot_without_cuda_graph(self):
        params = self._params()
        # A batch maps to the largest slot BS <= batch (floor), capped at the top slot.
        self.assertEqual(params._route(1).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(7).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(8).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(31).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(32).candidate_steps, [0, 1])
        self.assertEqual(params._route(1000).candidate_steps, [0])

    def test_cuda_graph_bs_pads_batch_up_before_routing(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # bs=5 pads up to the captured graph BS 8 -> slot bs=8.
        self.assertEqual(params._route(5).candidate_steps, [0, 1, 3])
        # bs=17 pads up to 32 -> slot bs=32.
        self.assertEqual(params._route(17).candidate_steps, [0, 1])
        # A batch larger than every captured BS keeps its own value -> top slot.
        self.assertEqual(params._route(100).candidate_steps, [0])

    def test_cuda_graph_bs_for_step_prunes_unreachable_graphs(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # step=1 is reachable from every slot.
        self.assertEqual(params.cuda_graph_bs_for_step(1), [4, 8, 16, 32])
        # step=3 lives in the bs=1 and bs=8 slots: graphs 4,8,16 floor into them.
        self.assertEqual(params.cuda_graph_bs_for_step(3), [4, 8, 16])
        # step=5 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(5), [4])
        # step=7 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(7), [4])

    def test_cuda_graph_bs_for_step_returns_none_when_disabled(self):
        params = self._params()
        self.assertIsNone(params.cuda_graph_bs_for_step(7))
        params.set_cuda_graph_bs(None)
        self.assertIsNone(params.cuda_graph_bs_for_step(7))

    def test_observe_verify_feeds_the_routed_slot(self):
        params = self._params()
        # Drive the bs=1 slot up with perfect acceptance; the bs=32 slot is
        # untouched and stays at its single candidate step.
        for _ in range(40):
            params.on_verify_complete([7, 7, 7], batch_size=1)
        self.assertGreater(params.get_steps_for_batch(1), 1)
        self.assertEqual(params.get_steps_for_batch(32), 1)


class TestResolveCandidateSteps(CustomTestCase):
    def test_default_config(self):
        steps = resolve_candidate_steps_from_config()
        self.assertEqual(steps, [0, 1, 3, 5, 7])

    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [2, 4]}}, f)
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [2, 4])

    def test_unions_and_dedups_across_slots(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [3, 5, 7]},
                },
                f,
            )
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [1, 3, 5, 7])


if __name__ == "__main__":
    unittest.main()
