"""Check how torch_hailo hides Hailo SDK output and files."""

from __future__ import annotations

import contextlib
import io
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from torch_hailo import HailoCompilerError, _logs
from torch_hailo._logs import check_verbosity, hints_for_compiler_failure, progress, sdk_session


class _FakeSdkLogger(logging.Logger):
    """Stand-in for a DFC logger: one console handler, one file handler."""

    def __init__(self, directory: str) -> None:
        super().__init__("fake_sdk")
        self.stream = io.StringIO()
        self.console = logging.StreamHandler(self.stream)
        self.file_handler = logging.FileHandler(os.path.join(directory, "fake.log"))
        self.addHandler(self.console)
        self.addHandler(self.file_handler)


class VerbosityTest(unittest.TestCase):
    def test_check_verbosity_accepts_known_levels(self) -> None:
        for level in (0, 1, 2):
            self.assertEqual(check_verbosity(level), level)

    def test_check_verbosity_rejects_other_values(self) -> None:
        for value in ("loud", "normal", 3, -1, 1.0, True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_verbosity(value)


class SdkSessionTest(unittest.TestCase):
    def test_native_output_is_hidden_and_restored(self) -> None:
        code = (
            "import os, sys\n"
            "from torch_hailo._logs import sdk_session\n"
            "with sdk_session(1):\n"
            "    os.write(1, b'native-out\\n'); os.write(2, b'native-err\\n'); print('python-out')\n"
            "print('after')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=self._env()
        )
        self.assertEqual(result.stdout.strip(), "after")
        self.assertNotIn("native-err", result.stderr)

    def test_verbose_shows_sdk_output(self) -> None:
        code = (
            "import os\n"
            "from torch_hailo._logs import sdk_session\n"
            "with sdk_session(2):\n"
            "    os.write(1, b'native-out\\n')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=self._env()
        )
        self.assertIn("native-out", result.stdout)

    def test_progress_line_is_shown_while_sdk_output_is_hidden(self) -> None:
        code = (
            "import os\n"
            "from torch_hailo._logs import sdk_session, progress\n"
            "with sdk_session(1):\n"
            "    os.write(2, b'hidden\\n'); progress(1, 'step %d', 1); os.write(2, b'hidden-too\\n')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=self._env()
        )
        self.assertIn("[torch_hailo] step 1", result.stderr)
        self.assertNotIn("hidden", result.stderr)

    def test_quiet_prints_no_progress(self) -> None:
        code = (
            "from torch_hailo._logs import progress\n"
            "progress(0, 'step')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=self._env()
        )
        self.assertNotIn("[torch_hailo]", result.stderr)

    def test_working_directory_is_restored_and_scratch_removed(self) -> None:
        before = os.getcwd()
        seen: list[str] = []
        with sdk_session(1):
            seen.append(os.getcwd())
            with open("native.log", "w") as handle:
                handle.write("x")
        self.assertEqual(os.getcwd(), before)
        self.assertNotEqual(seen[0], before)
        self.assertFalse(os.path.exists(seen[0]))
        self.assertFalse(os.path.exists(os.path.join(before, "native.log")))

    def test_log_dir_keeps_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log_dir = os.path.join(directory, "logs")
            with sdk_session(1, log_dir):
                with open("allocator.log", "w") as handle:
                    handle.write("x")
            self.assertTrue(os.path.exists(os.path.join(log_dir, "allocator.log")))

    def test_failure_carries_the_hidden_output(self) -> None:
        with self.assertRaises(HailoCompilerError) as caught:
            with sdk_session(1):
                os.write(2, b"allocator exploded\n")
                raise ValueError("bad graph")
        message = str(caught.exception)
        self.assertIn("ValueError: bad graph", message)
        self.assertIn("allocator exploded", message)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_failure_mentions_log_dir(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(HailoCompilerError) as caught:
                with sdk_session(1, directory):
                    raise ValueError("x")
            self.assertIn(directory, str(caught.exception))

    def test_level_zero_still_hides_sdk_output_and_keeps_it_for_errors(self) -> None:
        with self.assertRaises(HailoCompilerError) as caught:
            with sdk_session(0):
                os.write(2, b"allocator exploded\n")
                raise ValueError("bad graph")
        self.assertIn("allocator exploded", str(caught.exception))

    def test_compile_rejects_a_bad_verbose_value(self) -> None:
        import torch
        from torch import nn

        from torch_hailo import compile

        with self.assertRaises(ValueError):
            compile(nn.ReLU(), (torch.randn(1, 3),), [torch.randn(1, 3)], verbose="verbose")

    def test_verbose_failure_is_not_wrapped(self) -> None:
        with self.assertRaises(ValueError):
            with sdk_session(2):
                raise ValueError("x")

    def test_sdk_handlers_are_stripped_muted_and_restored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = _FakeSdkLogger(directory)
            with mock.patch.object(_logs, "_sdk_logger_objects", return_value=[fake]):
                with sdk_session(1):
                    self.assertNotIn(fake.file_handler, fake.handlers)
                    fake.error("quiet please")
                self.assertEqual(fake.stream.getvalue(), "")
                self.assertIn(fake.file_handler, fake.handlers)
                self.assertEqual(fake.console.level, logging.NOTSET)
                fake.error("visible again")
                self.assertIn("visible again", fake.stream.getvalue())
            fake.file_handler.close()

    def test_muted_records_reach_the_error_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = _FakeSdkLogger(directory)
            with mock.patch.object(_logs, "_sdk_logger_objects", return_value=[fake]):
                with self.assertRaises(HailoCompilerError) as caught:
                    with sdk_session(1):
                        fake.error("no valid mapping")
                        raise RuntimeError("failed")
            fake.file_handler.close()
            self.assertIn("no valid mapping", str(caught.exception))

    def test_verbose_leaves_console_handler_alone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = _FakeSdkLogger(directory)
            with mock.patch.object(_logs, "_sdk_logger_objects", return_value=[fake]):
                with sdk_session(2):
                    fake.error("shown")
            fake.file_handler.close()
            self.assertIn("shown", fake.stream.getvalue())

    def test_log_dir_gets_a_file_handler_for_each_sdk_logger(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = _FakeSdkLogger(directory)
            log_dir = os.path.join(directory, "kept")
            with mock.patch.object(_logs, "_sdk_logger_objects", return_value=[fake]):
                with sdk_session(1, log_dir):
                    fake.error("kept line")
            fake.file_handler.close()
            with open(os.path.join(log_dir, "fake_sdk.log")) as handle:
                self.assertIn("kept line", handle.read())

    def test_console_handler_is_added_once(self) -> None:
        logger = logging.getLogger("torch_hailo")
        with contextlib.ExitStack() as stack:
            stack.callback(setattr, logger, "propagate", logger.propagate)
            stack.callback(setattr, logger, "level", logger.level)
            stack.callback(setattr, logger, "handlers", list(logger.handlers))
            logger.handlers = []
            with mock.patch.object(logging.getLogger(), "handlers", []):
                progress(1, "one")
                progress(1, "two")
            self.assertEqual(len(logger.handlers), 1)

    def test_flatten_parse_failure_gets_submodule_hint(self) -> None:
        text = (
            "ParsingWithRecommendationException: Parsing failed.\n"
            "UnsupportedShuffleLayerError in op /inner/Flatten: "
            "Failed to determine type of layer to create in node /inner/Flatten\n"
            "Please try to parse the model again, using these end node names: "
            "/inner/GlobalAveragePool\n"
        )
        hints = hints_for_compiler_failure(text)
        assert hints is not None
        self.assertIn("end_node_names", hints)
        self.assertIn("/inner/GlobalAveragePool", hints)
        self.assertIn("partial-model", hints)

    def test_detection_shuffle_hint_points_at_onnx_tutorial(self) -> None:
        hints = hints_for_compiler_failure(
            "UnsupportedShuffleLayerError in op /model.22/dfl/Reshape"
        )
        assert hints is not None
        self.assertIn("compile_onnx", hints)
        self.assertIn("ONNX detection", hints)

    def test_unknown_failure_has_no_hints(self) -> None:
        self.assertIsNone(hints_for_compiler_failure("RuntimeError: allocator OOM"))

    def test_wrapped_failure_includes_suggested_next_steps(self) -> None:
        with self.assertRaises(HailoCompilerError) as caught:
            with sdk_session(1):
                os.write(2, b"UnsupportedShuffleLayerError in op /inner/Flatten\n")
                raise RuntimeError(
                    "Parsing failed. Please try to parse the model again, "
                    "using these end node names: /inner/GlobalAveragePool"
                )
        message = str(caught.exception)
        self.assertIn("Suggested next steps:", message)
        self.assertIn("/inner/GlobalAveragePool", message)

    @staticmethod
    def _env() -> dict[str, str]:
        env = dict(os.environ)
        source = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
        return env


if __name__ == "__main__":
    unittest.main()
