"""CPU-only tests with real PyTorch; synthetic fixtures are not GPU evidence."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tilelynx.analysis import load_provider
from tilelynx.numerics import check_output, tensor_data


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.provider = self.root / "reference.py"

    def test_helper_continues_only_numeric_mismatch(self):
        with patch.dict(os.environ, {"TLDBG_OUTPUT": str(self.root)}):
            self.assertFalse(check_output(torch.zeros(1), torch.ones(1), atol=0, rtol=0)["passed"])
            self.assertFalse(json.loads((self.root / "reference.json").read_text())["passed"])
            with self.assertRaises(ValueError):
                check_output(torch.zeros(1), torch.ones(2), atol=0, rtol=0)
        with patch.dict(os.environ):
            os.environ.pop("TLDBG_OUTPUT", None)
            with self.assertRaises(AssertionError):
                check_output(torch.zeros(1), torch.ones(1), atol=0, rtol=0)

    def test_multiple_output_checks_preserve_each_result(self):
        for failures in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
            (False, True, False),
        ):
            with (
                self.subTest(failures=failures),
                tempfile.TemporaryDirectory() as folder,
                patch.dict(os.environ, {"TLDBG_OUTPUT": folder}),
            ):
                path = Path(folder) / "reference.json"
                results = []
                for i, fail in enumerate(failures):
                    actual = torch.zeros(i + 1, dtype=torch.int64 if i == 1 else torch.float32)
                    result = check_output(actual, actual + int(fail), atol=0, rtol=0)
                    self.assertEqual(result["passed"], not fail)
                    results.append(result)
                    if i == 0:
                        self.assertEqual(json.loads(path.read_text()), result)
                saved = json.loads(path.read_text())
                self.assertEqual(saved["checks"], results)
                self.assertEqual(saved["passed"], not any(failures))
                self.assertEqual(saved["check_count"], len(results))
                self.assertEqual(saved["failed_checks"], sum(failures))
                self.assertEqual(saved["elements"], sum(r["elements"] for r in results))
                self.assertEqual(saved["mismatches"], sum(r["mismatches"] for r in results))

    def test_concurrent_output_checks_do_not_lose_results(self):
        def check(i):
            return check_output(torch.tensor([i]), torch.tensor([0]), atol=0, rtol=0)

        with (
            patch.dict(os.environ, {"TLDBG_OUTPUT": str(self.root)}),
            ThreadPoolExecutor(4) as pool,
        ):
            results = list(pool.map(check, range(8)))
        saved = json.loads((self.root / "reference.json").read_text())
        self.assertCountEqual(saved["checks"], results)
        self.assertEqual(saved["failed_checks"], 7)
        self.assertFalse(saved["passed"])

    def test_invalid_reference_is_not_silently_overwritten(self):
        path = self.root / "reference.json"
        x = torch.zeros(1)
        with patch.dict(os.environ, {"TLDBG_OUTPUT": str(self.root)}):
            for invalid in ("{", "[]", '{"passed": false}', '{"checks": []}'):
                with self.subTest(invalid=invalid):
                    path.write_text(invalid)
                    with self.assertRaises(ValueError):
                        check_output(x, x, atol=0, rtol=0)
                    self.assertEqual(path.read_text(), invalid)

    def test_raw_signed_zero_nan_payload_and_scalar(self):
        data = tensor_data(
            torch.tensor([0, -2147483648, 2143289345], dtype=torch.int32).view(torch.float32)
        )
        self.assertEqual(data["bits"], [0, 2147483648, 2143289345])
        self.assertEqual(tensor_data(torch.tensor(3.0))["shape"], [])

    def test_dataclass_annotations_module_registration_and_cleanup(self):
        import sys

        before = {name for name in sys.modules if name.startswith("_tldbg_user_reference_")}
        prefix = "from __future__ import annotations\nfrom dataclasses import dataclass\n@dataclass\nclass Config:\n    atol: float = 0.0\n"
        source = prefix + "def reference(inputs, points): return Config().atol"
        with load_provider(source, self.provider) as provider:
            self.assertEqual(provider((), []), 0)
        self.assertEqual(
            before, {name for name in sys.modules if name.startswith("_tldbg_user_reference_")}
        )
        with self.assertRaisesRegex(RuntimeError, "failed import"):
            with load_provider(prefix + 'raise RuntimeError("failed import")', self.provider):
                self.fail("invalid provider executed")
        self.assertEqual(
            before, {name for name in sys.modules if name.startswith("_tldbg_user_reference_")}
        )


if __name__ == "__main__":
    unittest.main()
