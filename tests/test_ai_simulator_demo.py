import gc
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "07_ai_simulator_demo.py"
)
SPEC = importlib.util.spec_from_file_location("ai_simulator_demo", SCRIPT_PATH)
DEMO = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(DEMO)


class TestAiSimulatorDemo(unittest.TestCase):
    def test_spoofing_fallback_uses_last_trusted_position(self):
        measured = np.array([50.0, 50.0, 50.0])
        trusted = np.array([1.0, 2.0, 3.0])

        selected, source = DEMO.choose_control_position(
            measured,
            spoofed=True,
            blackout=False,
            last_trusted_position=trusted,
            blackout_estimate=None,
        )

        np.testing.assert_array_equal(selected, trusted)
        self.assertEqual(source, "last_trusted_fallback")

    def test_blackout_prediction_takes_priority_over_stale_position(self):
        measured = np.array([50.0, 50.0, 50.0])
        trusted = np.array([1.0, 2.0, 3.0])
        estimate = np.array([4.0, 5.0, 6.0])

        selected, source = DEMO.choose_control_position(
            measured,
            spoofed=False,
            blackout=True,
            last_trusted_position=trusted,
            blackout_estimate=estimate,
        )

        np.testing.assert_array_equal(selected, estimate)
        self.assertEqual(source, "blackout_estimate")

    def test_class_report_counts_false_negative_and_empty_class_safely(self):
        report = DEMO.class_report([0, 1, 1], [0, 0, 1], [0, 1])

        self.assertEqual(
            report["confusion_matrix"],
            {
                "0": {"0": 1, "1": 0},
                "1": {"0": 1, "1": 1},
            },
        )
        self.assertEqual(report["per_class"]["1"]["recall"], 0.5)
        self.assertEqual(report["per_class"]["0"]["precision"], 0.5)

    def test_latency_summary_uses_strict_sub_50_ms_limit(self):
        report = DEMO.latency_summary([10.0, 50.0, 20.0])

        self.assertEqual(report["max_ms"], 50.0)
        self.assertEqual(report["over_50ms"], 1)
        self.assertFalse(report["under_50ms"])

    def test_gc_is_restored_after_frame_iteration(self):
        was_enabled = gc.isenabled()
        try:
            self.assertEqual(list(DEMO.without_gc([1, 2, 3])), [1, 2, 3])
            self.assertEqual(gc.isenabled(), was_enabled)

            iterator = DEMO.without_gc([1, 2, 3])
            self.assertEqual(next(iterator), 1)
            iterator.close()
            self.assertEqual(gc.isenabled(), was_enabled)
        finally:
            if was_enabled:
                gc.enable()
            else:
                gc.disable()

    def test_vectorized_features_match_the_trained_agent_feature_extractor(self):
        agent1_module, _, _ = DEMO.load_project_scripts()
        frame = pd.DataFrame(
            {
                "frame_id": [4, 4, 4, 4],
                "drone_id": [1, 2, 3, 4],
                "tx": [-1.0, 1.5, 9.0, 30.0],
                "ty": [0.0, 0.5, 2.0, 30.0],
                "tz": [10.0, 10.0, 10.0, 12.0],
                "vx": [2.0, -1.0, 0.5, 0.0],
                "vy": [0.0, 0.1, 0.0, 0.0],
                "vz": [0.0, 0.0, 0.0, 0.0],
            }
        )

        expected = agent1_module.extract_prioritization_features(frame)
        actual = DEMO.extract_prioritization_features_vectorized(frame, agent1_module)

        for column in DEMO.AGENT1_FEATURES:
            np.testing.assert_allclose(actual[column], expected[column], atol=1e-10)
        np.testing.assert_array_equal(actual["urgency_level"], expected["urgency_level"])
