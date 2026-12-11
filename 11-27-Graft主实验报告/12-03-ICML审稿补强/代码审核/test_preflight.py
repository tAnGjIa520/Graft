import hashlib
from collections import Counter
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_panel as panel
from gpu_holders import Holder, Lease, SCRIPT, NODE, cards


class DataTest(unittest.TestCase):
    def test_nfkc_and_archived_eval_are_excluded(self):
        original = [{"id": "train", "question": "Ａ question"}, {"id": "eval", "question": "Held out"}]
        blocked, keys = panel.excluded({"included_ids": ["train"], "eval_ids": ["eval"]}, original)
        rows = [
            {"id": "x", "question": "a  QUESTION", "source": "omni", "domain": "math", "answer": "1"},
            {"id": "eval", "question": "Another wording", "source": "omni", "domain": "math", "answer": "2"},
            {"id": "a", "question": "Clean", "source": "omni", "domain": "math", "answer": "3"},
            {"id": "b", "question": "Ｃｌｅａｎ", "source": "omni", "domain": "math", "answer": "3"},
        ]
        clean, counts = panel.inventory(rows, blocked, keys)
        self.assertEqual([r["id"] for r in clean["math"]], ["a"])
        self.assertEqual(counts["omni"]["archived_normalized_text"], 1)
        self.assertEqual(counts["omni"]["archived_id"], 1)

    def test_missing_archived_source_fails_closed(self):
        with self.assertRaises(ValueError):
            panel.excluded({"included_ids": ["lost"], "eval_ids": []}, [])

    def test_probe_is_balanced_and_deterministic(self):
        def items(domain):
            return [{"id": f"{domain}-{i}", "domain": domain,
                     "question_sha256": hashlib.sha256(f"{domain}-{i}".encode()).hexdigest()}
                    for i in range(12)]
        clean = {domain: items(domain) for domain in panel.DOMAINS}
        a = panel.reserve_probe(clean)
        b = panel.reserve_probe({key: list(reversed(vals)) for key, vals in clean.items()})
        self.assertEqual(a, b)
        self.assertEqual(len(a), 30)


class HolderTest(unittest.TestCase):
    def test_scope_and_exception_restore(self):
        status = {i: (f"gpu{i}", 130000, 99) for i in range(4)}
        holder = Holder(99, ("python", SCRIPT, "1"), Path("/tmp"), "/usr/bin/python", {})
        with tempfile.TemporaryDirectory() as directory, (
            patch("gpu_holders.cards", return_value=status)
        ), patch("gpu_holders.compute_processes", return_value={f"gpu{i}": 1 for i in range(4)}), (
            patch("gpu_holders.holders", return_value={1: holder})
        ), patch("gpu_holders.stop") as stop, patch("gpu_holders.wait_until"), (
            patch.object(Lease, "restore")
        ) as restore:
            with self.assertRaisesRegex(ValueError, "probe failure"):
                with Lease([1], Path(directory), "test") as devices:
                    self.assertEqual(devices, ["gpu0", "gpu1", "gpu2", "gpu3"])
                    raise ValueError("probe failure")
            stop.assert_called_once_with(holder)
            restore.assert_called_once()

    def test_no_release_if_foreign_process_present(self):
        status = {i: (f"gpu{i}", 130000, 99) for i in range(4)}
        holder = Holder(99, ("python", SCRIPT, "1"), Path("/tmp"), "/usr/bin/python", {})
        with patch("gpu_holders.cards", return_value=status), (
            patch("gpu_holders.compute_processes", return_value={"gpu1": 2})
        ), patch("gpu_holders.holders", return_value={1: holder}), patch("gpu_holders.stop") as stop:
            with self.assertRaises(RuntimeError):
                with Lease([1], Path("/tmp"), "test"):
                    self.fail("Unverified device was released")
            stop.assert_not_called()

    def test_host_mismatch_blocks_nvidia_calls(self):
        with patch("gpu_holders.socket.gethostname", return_value=NODE + "-other"), patch("gpu_holders.query") as query:
            with self.assertRaises(RuntimeError):
                cards()
            query.assert_not_called()

    def test_four_mib_residual_is_allowed_only_when_no_compute_process_exists(self):
        state = {0: ("gpu0", 4, 0), 1: ("gpu1", 130059, 99)}
        lease = Lease([0], Path("/tmp"), "test")
        lease.released[0] = object()
        with patch("gpu_holders.cards", return_value=state), (
            patch("gpu_holders.compute_processes", side_effect=[Counter(), Counter({"gpu0": 1})])
        ):
            self.assertTrue(lease.clear())
            self.assertFalse(lease.clear())


if __name__ == "__main__":
    unittest.main()
