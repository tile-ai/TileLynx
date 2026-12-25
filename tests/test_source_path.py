import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tilelynx import cli
from tilelynx.runtime import unified_capture as capture
from tilelynx.source import load
from tilelynx.instrument import Unsupported


class SourcePathTests(unittest.TestCase):
    def test_config_relative_to_its_directory_and_cli_relative_to_cwd(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_dir = root / "configs"
            config_dir.mkdir()
            kernel = root / "chosen source.py"
            kernel.write_text("chosen")
            (config_dir / "kernel.py").write_text("wrong")
            config = config_dir / "monitor.json"
            config.write_text(json.dumps(dict(source="../chosen source.py", points=[])))
            text, effective, metadata = load(config)
            self.assertEqual(text, "chosen")
            self.assertEqual(effective["source"], str(kernel.resolve()))
            self.assertEqual(metadata["original_config"]["source"], "../chosen source.py")
            self.assertEqual(metadata["worker_snapshot"], "source/original.py")
            config.write_text(json.dumps(dict(source="missing.py", points=[])))
            with patch("tilelynx.source.Path.cwd", return_value=root):
                text, _, metadata = load(config, "chosen source.py")
            self.assertEqual(text, "chosen")
            self.assertEqual(metadata["selected_by"], "cli")
            self.assertEqual(load(config, str(kernel))[0], "chosen")
            with self.assertRaises(FileNotFoundError):
                load(config)
            with self.assertRaises(FileNotFoundError):
                load(config, str(root / "missing.py"))

    def test_empty_path_and_config_shape_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            for data in ([], {}, {"source": ""}, {"source": " "}, {"source": 42}):
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    load(path)

    def test_cli_forwards_source(self):
        args = [
            "tilelynx",
            "run",
            "driver.py",
            "--monitor",
            "cfg.json",
            "--output",
            "out",
            "--source",
            "other name.py",
        ]
        with (
            patch("sys.argv", args),
            patch.object(capture, "run", return_value={"numerical_status": "passed"}) as run,
        ):
            cli.main()
        self.assertEqual(run.call_args.kwargs["source_path"], "other name.py")

    def test_runs_read_selected_content_without_driver_sibling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "driver").mkdir()
            driver = root / "driver/run.py"
            driver.write_text("driver")
            source = root / "chosen.py"
            source.write_text("exact selected content")
            config = root / "points.json"
            config.write_text(json.dumps(dict(source="chosen.py", points=[])))
            with (
                patch.object(capture.sys, "platform", "linux"),
                patch.object(
                    capture, "prepare", side_effect=Unsupported("stop at contract")
                ) as prepare_mock,
            ):
                with self.assertRaisesRegex(Unsupported, "stop at contract"):
                    capture.run(driver, config, root / "unused")
            self.assertEqual(prepare_mock.call_args.args[0], "exact selected content")


if __name__ == "__main__":
    unittest.main()
