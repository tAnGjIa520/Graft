from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
import time
import unittest
from unittest.mock import Mock, patch

import httpx

import deepseek_flash_probe as probe


def fake_target(index=0, domain="dapo"):
    task = {"id": f"fixture-{index}", "domain": domain, "answer": 5}
    payload = probe.request_payload(domain, [{"role": "user", "content": "What is 2 + 3?"}])
    return probe.Target(task, 0, payload, f"{index:064x}", {}, {})


def completion(*, content="<answer>5</answer>", reasoning="one line", finish="stop", usage=None):
    return httpx.Response(200, json={"model": "deepseek-v4.1-flash", "choices": [
        {"finish_reason": finish, "message": {"content": content, "reasoning_content": reasoning}}],
        "usage": {"completion_tokens": 19} if usage is None else usage})


class OfflineInputTests(unittest.TestCase):
    def test_real_training_selection_opens_only_signed_train_inputs_and_80_train_plans(self):
        source = Path(os.environ["DS_PROBE_TEST_SOURCE"])
        formal = Path(os.environ["DS_PROBE_TEST_FORMAL"])
        expected = {source / "graft_train.json", formal / "preflight/split-audit.json",
                    formal / "preflight/graft_train.jsonl"}
        read_files = []
        actual_read = Path.read_bytes

        def guarded(path):
            self.assertTrue(path in expected or path.parent == formal / "plans/graft_train", str(path))
            read_files.append(path)
            return actual_read(path)

        with patch.object(Path, "read_bytes", guarded):
            rows = probe.read_train_targets(source, formal, probe.API_BASE_SHA)
        self.assertEqual(len(rows), 80)
        self.assertEqual(len({t.task["id"] for t in rows}), 80)
        self.assertEqual(len({t.key for t in rows}), 80)
        self.assertEqual(Counter(t.task["domain"] for t in rows), dict.fromkeys(probe.DOMAINS, 20))
        self.assertEqual(set(read_files) & expected, expected)
        self.assertEqual(len(read_files), 83)
        again = probe.read_train_targets(source, formal, probe.API_BASE_SHA)
        self.assertEqual([t.key for t in rows], [t.key for t in again])
        self.assertTrue(all(row.payload["messages"][0]["content"] == probe.SYSTEM[row.task["domain"]] for row in rows))

    def test_five_field_payload_and_reusable_hash(self):
        messages = [{"role": "user", "content": "fixture"}]
        for domain in probe.DOMAINS:
            payload = probe.request_payload(domain, messages)
            self.assertEqual(set(payload), {"model", "messages", "temperature", "max_tokens", "reasoning_effort"})
            self.assertEqual(payload["model"], "deepinfer/deepseek-flash")
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertEqual(payload["temperature"], .2)
            self.assertEqual(payload["max_tokens"], 6144 if domain == "taco" else 4096)
            key = probe.cache_key({"id": "one", "answer": 1}, 2, payload, "gateway")
            self.assertEqual(key, probe.cache_key({"answer": 1, "id": "one"}, 2, payload, "gateway"))
            self.assertNotEqual(key, probe.cache_key({"id": "one", "answer": 2}, 2, payload, "gateway"))
            self.assertNotEqual(key, probe.cache_key({"id": "one", "answer": 1}, 2, payload, "other"))

    def test_signed_input_tampering_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graft_train.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                probe.checked_bytes(path, probe.TRAIN_SHA)

    def test_audit_mode_never_reads_credential_file_or_opens_http_client(self):
        args = ["deepseek_flash_probe.py", "--source", os.environ["DS_PROBE_TEST_SOURCE"],
                "--formal", os.environ["DS_PROBE_TEST_FORMAL"], "--score", os.environ["DS_PROBE_TEST_SCORE"],
                "--gateway", os.environ["DS_PROBE_TEST_GATEWAY"], "--audit-only"]
        with patch("sys.argv", args), patch.object(Path, "read_text", side_effect=AssertionError("key read")), \
                patch.object(probe.httpx, "Client", side_effect=AssertionError("HTTP client opened")), \
                patch("builtins.print") as log:
            self.assertEqual(probe.main(), 0)
            self.assertIn('"graft_train"', log.call_args.args[0])


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / probe.DB_NAME
        self.targets = [fake_target(i) for i in range(80)]
        self.keys = [target.key for target in self.targets]
        self.cache = probe.ProbeCache(self.path, self.keys)

    def runner(self, send, *, grader=None, wait=None, decoder=None):
        return probe.Probe(self.cache, send, grader or Mock(return_value=1),
                           decoder or probe.ReplyDecoder("fixture-secret"), wait=wait)

    def test_retry_delays_count_and_reopening_reuses_success(self):
        send = Mock(side_effect=[*(httpx.Response(s) for s in (429, 502, 503, 504)), completion()])
        wait = Mock(return_value=False)
        target = self.targets[0]
        reply, hit, issue = self.runner(send, wait=wait).run(target)
        self.assertEqual((reply["correct"], hit, issue), (1, False, None))
        self.assertEqual([call.args[0] for call in wait.call_args_list], [5, 15, 30, 60])
        self.assertEqual(self.cache.audit()["retry_by_previous_http_status"], {"429": 1, "502": 1, "503": 1, "504": 1})
        self.assertEqual(self.cache.audit([target.key])["http_attempts"], 5)
        self.cache = probe.ProbeCache(self.path, self.keys)
        no_send = Mock(side_effect=AssertionError("unexpected repeat generation"))
        self.assertEqual(self.runner(no_send).run(target), (reply, True, None))
        no_send.assert_not_called()

    def test_concurrent_exhaustion_accepts_only_96_attempts_for_80_tasks(self):
        send = Mock(return_value=httpx.Response(429))
        runner = self.runner(send, wait=lambda _: False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(runner.run, self.targets))
        self.assertEqual(send.call_count, 96)
        self.assertEqual(self.cache.audit()["http_attempts"], 96)
        self.assertTrue(runner.halt.is_set())
        self.cache = probe.ProbeCache(self.path, self.keys)
        with self.assertRaises(probe.BudgetStop):
            self.cache.reserve(self.keys[-1])
        with self.assertRaises(ValueError):
            probe.ProbeCache(self.path, self.keys + [fake_target(81).key])

    def test_rejects_request_outside_approved_panel(self):
        with self.assertRaisesRegex(probe.BudgetStop, "80-task budget"):
            self.cache.reserve(fake_target(81).key)
        with self.assertRaisesRegex(ValueError, "different frozen panel"):
            probe.ProbeCache(self.path, list(reversed(self.keys)))
        self.assertEqual(self.cache.audit()["http_attempts"], 0)

    def test_effective_concurrency_is_four_even_with_larger_threadpool(self):
        lock, rendezvous = Lock(), Barrier(4)
        current = peak = 0

        def send(_):
            nonlocal current, peak
            with lock:
                current += 1
                peak = max(peak, current)
            rendezvous.wait(timeout=5)
            time.sleep(.005)
            with lock:
                current -= 1
            return completion()

        runner = self.runner(send)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(runner.run, self.targets[:8]))
        self.assertEqual(peak, 4)
        self.assertTrue(all(row[0]["correct"] == 1 for row in results))

    def test_content_filter_is_terminal_cached_zero_and_error_body_is_discarded(self):
        credential = "sk-SecretFixture012345"
        response = httpx.Response(400, json={"error": {"code": "1301", "message": "Bearer " + credential}})
        send, grader = Mock(return_value=response), Mock()
        runner = self.runner(send, grader=grader, decoder=probe.ReplyDecoder(credential))
        reply, hit, issue = runner.run(self.targets[0])
        self.assertEqual((reply["correct"], reply["http_status"], reply["error_code"]), (0, 400, "1301"))
        self.assertEqual((hit, issue), (False, None))
        self.assertEqual(runner.run(self.targets[0]), (reply, True, None))
        self.assertEqual(send.call_count, 1)
        grader.assert_not_called()
        for file in Path(self.directory.name).iterdir():
            self.assertNotIn(credential.encode(), file.read_bytes())

    def test_incompatible_400_halts_the_run_without_retry(self):
        send = Mock(return_value=httpx.Response(400, json={"error": {"code": "invalid_request_error",
                                                                    "message": "invalid reasoning_effort"}}))
        runner = self.runner(send)
        self.assertIsNone(runner.run(self.targets[0])[0])
        self.assertTrue(runner.halt.is_set())
        self.assertIsNone(runner.run(self.targets[1])[0])
        self.assertEqual(send.call_count, 1)
        self.assertEqual(self.cache.audit()["error_codes"], {"invalid_request_error": 1})

    def test_reasoning_only_is_recorded_and_is_not_used_as_a_final_answer(self):
        credential = "fixture-secret-abc012345"
        send = Mock(return_value=completion(content=None, reasoning="worked " + credential, finish="length",
                                             usage={"completion_tokens": 4096, "Authorization": credential}))
        grader = Mock()
        reply, _, _ = self.runner(send, grader=grader, decoder=probe.ReplyDecoder(credential)).run(self.targets[0])
        self.assertEqual((reply["correct"], reply["reasoning_only"], reply["finish_reason"]), (0, True, "length"))
        self.assertEqual(reply["reasoning_content"], "worked [redacted]")
        self.assertEqual(reply["usage"], {"completion_tokens": 4096})
        grader.assert_not_called()
        for file in Path(self.directory.name).iterdir():
            self.assertNotIn(credential.encode(), file.read_bytes())

    def test_unknown_attempt_is_not_repeated_and_exception_does_not_leak(self):
        key = self.targets[0].key
        self.cache.reserve(key)
        self.cache = probe.ProbeCache(self.path, self.keys)
        send = Mock(side_effect=httpx.ReadTimeout("Authorization: Bearer fixture-secret"))
        runner = self.runner(send)
        self.assertIsNone(runner.run(self.targets[0])[0])
        send.assert_not_called()
        self.assertIsNone(runner.run(self.targets[1])[0])
        self.assertEqual(self.cache.audit()["attempt_states"], {"reserved": 1, "transport_error": 1})
        for file in Path(self.directory.name).iterdir():
            self.assertNotIn(b"fixture-secret", file.read_bytes())

    def test_grader_failure_keeps_billable_response_for_regrading(self):
        target = self.targets[0]
        send = Mock(return_value=completion())
        broken = Mock(side_effect=RuntimeError("simulated grade failure"))
        self.assertEqual(self.runner(send, grader=broken).run(target), (None, False, "grade_error"))
        self.assertIsNone(self.cache.get(target.key)["correct"])
        self.assertEqual(self.runner(send).run(target)[0]["correct"], 1)
        self.assertEqual(send.call_count, 1)

    def test_existing_output_symlinks_are_rejected(self):
        out = Path(self.directory.name) / "out"
        out.mkdir()
        (out / probe.DB_NAME).symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, "private regular file"):
            probe.safe_destination(out, ())


class SummaryTests(unittest.TestCase):
    def test_paired_only_denominator_and_complementarity(self):
        def record(correct):
            return {"correct": correct, "completion_tokens": 10, "usage": {"completion_tokens": 10},
                    "finish_reason": "stop", "http_status": 200, "elapsed_s": 2, "error_code": None}

        data = [
            {"domain": "dapo", "base": record(0), "glm": record(1), "deepseek": record(0)},
            {"domain": "dapo", "base": record(1), "glm": record(0), "deepseek": record(1)},
            {"domain": "taco", "base": record(1), "glm": record(1), "deepseek": None},
        ]
        overall = probe.summaries(data)["overall"]
        self.assertEqual((overall["intended_n"], overall["paired_n"]), (3, 2))
        self.assertEqual((overall["glm_deepseek_union"], overall["glm_only"], overall["deepseek_only"]), (2, 1, 1))
        self.assertEqual((overall["arms"]["glm"]["rescues"], overall["arms"]["glm"]["harms"]), (1, 1))
        self.assertEqual(overall["arms"]["deepseek"]["completion_tokens"], {"mean": 10., "observed_n": 2})


if __name__ == "__main__":
    unittest.main()
