"""Control what the Hailo SDK prints and which files it writes while compiling.

The Dataflow Compiler prints hundreds of lines per compile (its own ``[info]``
messages, progress bars, allocator tables, TensorFlow warnings) and writes
``hailo_sdk.client.log``, ``hailo_sdk.core.log``, and ``allocator.log`` into
the working directory. This module hides that by default:

* ``verbose=2``  shows everything the SDK prints, plus the progress lines.
* ``verbose=1``  (default) hides SDK output and shows one ``torch_hailo`` line per step.
* ``verbose=0``  hides SDK output and the progress lines; only warnings and errors remain.

When a compile fails, the tail of the hidden SDK output is attached to the
exception so the cause is not lost. No log files are kept unless ``log_dir`` is
given.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import tempfile
from collections.abc import Iterator

VERBOSITY_LEVELS = (0, 1, 2)
DEFAULT_VERBOSITY = 1

# Lines of hidden SDK output attached to an error message.
_ERROR_TAIL_LINES = 40

logger = logging.getLogger("torch_hailo")

# The capture that is currently hiding SDK output, so progress lines can step out of it.
_active_capture: _CapturedOutput | None = None

# DFC often suggests end nodes in parse failures; keep a short, copyable list.
_END_NODE_RE = re.compile(
    r"using these end node names:\s*(.+?)(?:\n|$)",
    re.IGNORECASE,
)


class HailoCompilerError(RuntimeError):
    """A Hailo SDK call failed.

    The message includes the original exception, optional next-step hints for
    common parse/compile failures, and the tail of any hidden SDK output.
    """


def check_verbosity(verbose: int) -> int:
    # bool is an int subclass; True/False are almost certainly a mistake here.
    if isinstance(verbose, bool) or not isinstance(verbose, int) or verbose not in VERBOSITY_LEVELS:
        raise ValueError(f"verbose must be 0, 1 or 2, got {verbose!r}.")
    return verbose


def progress(verbose: int, message: str, *args: object) -> None:
    """Log a progress line unless ``verbose`` is 0."""

    if verbose == 0:
        return
    ensure_console_handler()
    capture = _active_capture
    with capture.suspended() if capture is not None else contextlib.nullcontext():
        logger.info(message, *args)


def ensure_console_handler() -> None:
    """Show ``torch_hailo`` messages on stderr when the application set up no logging."""

    if logger.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[torch_hailo] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


@contextlib.contextmanager
def sdk_session(verbose: int, log_dir: str | os.PathLike | None = None) -> Iterator[None]:
    """Run SDK code with its output and files handled according to ``verbose``.

    Inside the block the working directory is a scratch folder (or ``log_dir``),
    so files written by the native allocator land there instead of the caller's
    directory. Hidden output is attached to any exception as ``HailoCompilerError``.
    """

    check_verbosity(verbose)
    keep = os.fspath(log_dir) if log_dir is not None else None
    if keep is not None:
        os.makedirs(keep, exist_ok=True)

    with contextlib.ExitStack() as stack:
        scratch = keep or stack.enter_context(tempfile.TemporaryDirectory(prefix="torch_hailo_sdk_"))
        stack.enter_context(_working_directory(scratch))
        collected = _CollectedRecords()
        stack.enter_context(_sdk_loggers(hide_console=verbose < 2, log_dir=keep, collected=collected))
        capture = None
        if verbose < 2:
            capture = stack.enter_context(_CapturedOutput())
        try:
            yield
        except (HailoCompilerError, ImportError):
            raise
        except Exception as exc:
            if capture is None:
                raise
            captured = capture.text()
            tail = _tail(captured, collected.lines)
            blob = "\n".join([f"{type(exc).__name__}: {exc}", captured, *collected.lines])
            message = f"{type(exc).__name__}: {exc}"
            hints = hints_for_compiler_failure(blob)
            if hints:
                message += f"\n\nSuggested next steps:\n{hints}"
            if tail:
                message += f"\n\nLast SDK output:\n{tail}"
            if keep is not None:
                message += f"\n\nSDK log files are in {keep}"
            raise HailoCompilerError(message) from exc
        finally:
            if capture is not None:
                capture.flush()
                text = "\n".join([capture.text(), *collected.lines]).strip()
                if text:
                    logger.debug("Hailo SDK output:\n%s", text)


def hints_for_compiler_failure(text: str) -> str | None:
    """Return bullet hints for common DFC parse/compile failures, or ``None``.

    Matching is based on exception text and captured SDK output. Hints point at
    public torch-hailo paths (submodule ``compile``, ``end_node_names``,
    ``compile_onnx``, ``optimization_level``) rather than inventing new APIs.
    """

    if not text:
        return None
    lower = text.lower()
    steps: list[str] = []

    end_nodes = _extract_end_node_names(text)
    if end_nodes:
        quoted = ", ".join(repr(name) for name in end_nodes)
        steps.append(
            f"The DFC suggested cutting the graph at: {quoted}. "
            "Pass those names as end_node_names= to compile() / compile_onnx(), "
            "or compile a PyTorch submodule that already ends there "
            "(see the partial-model tutorial)."
        )
    elif "flatten" in lower and (
        "unsupportedshuffle" in lower.replace("_", "")
        or "unsupportedshufflelayererror" in lower.replace(" ", "")
        or "failed to determine type of layer" in lower
    ):
        steps.append(
            "Flatten after pooling often fails DFC parse (for example SqueezeNet). "
            "Compile only the feature trunk as a submodule and keep the classifier "
            "on the host, or cut with end_node_names at GlobalAveragePool "
            "(see the partial-model tutorial)."
        )
    elif "unsupportedshufflelayererror" in lower.replace(" ", "").replace("_", "") or (
        "unsupportedshuffle" in lower.replace("_", "")
    ):
        steps.append(
            "Unsupported shuffle / reshape patterns usually mean a decode or "
            "postprocess tail. Cut with end_node_names before that tail, or use "
            "compile_onnx() plus model_script_builder for HailoRT NMS "
            "(see the ONNX detection tutorial)."
        )

    if "parsingwithrecommendationexception" in lower.replace(" ", "").replace("_", ""):
        if not end_nodes:
            steps.append(
                "DFC parse failed with a recommendation exception. Inspect the "
                "SDK output for suggested end node names, then retry with "
                "end_node_names= or a smaller PyTorch submodule."
            )

    if any(token in lower for token in ("layer_norm", "group_norm", "embedding", "scaled_dot_product")):
        steps.append(
            "Ops such as layer_norm / embedding are outside the supported single-HEF "
            "scope. Split them off the submodule you compile, or replace them before export."
        )

    if "quantizelinear" in lower or "dequantizelinear" in lower:
        steps.append(
            "The DFC does not import external Q/DQ. Export an FP32 graph; torch-hailo "
            "already lowers the folded float model for you on the compile() path."
        )

    if not steps:
        return None
    # Preserve order, drop duplicates if several rules fired with the same text.
    unique: list[str] = []
    for step in steps:
        if step not in unique:
            unique.append(step)
    return "\n".join(f"- {step}" for step in unique)


def _extract_end_node_names(text: str) -> list[str]:
    match = _END_NODE_RE.search(text)
    if match is None:
        return []
    raw = match.group(1).strip().strip("'\"")
    if not raw:
        return []
    parts = re.split(r"\s*,\s*", raw)
    return [part.strip().strip("'\"") for part in parts if part.strip()]


@contextlib.contextmanager
def _working_directory(path: str) -> Iterator[None]:
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class _CapturedOutput:
    """Redirect file descriptors 1 and 2 to a temporary file.

    This also catches output from native code, which Python-level redirection
    misses. Output of other threads during the block is captured as well.
    """

    def __enter__(self) -> _CapturedOutput:
        global _active_capture
        self._file = tempfile.TemporaryFile(mode="w+b")
        self._saved: dict[int, int] = {}
        self.flush()
        for fd in (1, 2):
            self._saved[fd] = os.dup(fd)
        self._redirect()
        _active_capture = self
        return self

    def __exit__(self, *exc_info: object) -> None:
        global _active_capture
        _active_capture = None
        self.flush()
        self._restore()
        for saved in self._saved.values():
            os.close(saved)
        self._file.close()

    def _redirect(self) -> None:
        for fd in self._saved:
            os.dup2(self._file.fileno(), fd)

    def _restore(self) -> None:
        for fd, saved in self._saved.items():
            os.dup2(saved, fd)

    @contextlib.contextmanager
    def suspended(self) -> Iterator[None]:
        """Show output normally for a moment, for example one progress line."""

        self.flush()
        self._restore()
        try:
            yield
        finally:
            self.flush()
            self._redirect()

    def flush(self) -> None:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        # Native libraries that use C stdio keep their own buffer.
        with contextlib.suppress(Exception):
            import ctypes

            ctypes.CDLL(None).fflush(None)

    def text(self) -> str:
        self._file.flush()
        self._file.seek(0)
        return self._file.read().decode("utf-8", errors="replace")


class _CollectedRecords(logging.Handler):
    """Keep the SDK's log records, which are muted on the console, for error messages."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []
        self.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self.lines.append(self.format(record))


def _tail(captured_text: str, records: list[str], lines: int = _ERROR_TAIL_LINES) -> str:
    # Progress bars redraw with carriage returns; keep the last drawing of each.
    cleaned = [line.rsplit("\r", 1)[-1] for line in captured_text.splitlines()]
    cleaned.extend(line for record in records for line in record.splitlines())
    return "\n".join(line for line in cleaned[-lines:] if line.strip())


def _sdk_logger_objects() -> list[logging.Logger]:
    """Return the DFC's own loggers, whichever of them exist in this install."""

    found: list[logging.Logger] = []
    for module, name in (
        ("hailo_sdk_common.logger.logger", "default_logger"),
        ("hailo_model_optimization.acceleras.utils.logger", "default_logger"),
    ):
        with contextlib.suppress(Exception):
            imported = __import__(module, fromlist=[name])
            found.append(getattr(imported, name)())
    return found


@contextlib.contextmanager
def _sdk_loggers(*, hide_console: bool, log_dir: str | None, collected: logging.Handler) -> Iterator[None]:
    """Adjust the DFC's Python loggers for the duration of the block.

    Without ``log_dir`` their file handlers are removed so nothing is written.
    With ``log_dir`` their files are written there. Console handlers are
    silenced when ``hide_console`` is true, which also works where file
    descriptor capture does not (for example in a notebook).
    """

    # Create the loggers inside the block with file logging off, so a first-time
    # import does not create files in the caller's directory.
    previous_env = os.environ.get("HAILO_CLIENT_LOGS_ENABLED")
    if log_dir is None:
        os.environ["HAILO_CLIENT_LOGS_ENABLED"] = "false"
    try:
        loggers = _sdk_logger_objects()
    finally:
        _restore_env("HAILO_CLIENT_LOGS_ENABLED", previous_env)

    saved: list[tuple[logging.Logger, logging.Handler]] = []
    added: list[tuple[logging.Logger, logging.Handler]] = []
    muted: list[tuple[logging.Handler, int]] = []
    try:
        for sdk_logger in loggers:
            if hide_console:
                sdk_logger.addHandler(collected)
                added.append((sdk_logger, collected))
            for handler in list(sdk_logger.handlers):
                if isinstance(handler, logging.FileHandler):
                    sdk_logger.removeHandler(handler)
                    saved.append((sdk_logger, handler))
                elif hide_console and isinstance(handler, logging.StreamHandler):
                    muted.append((handler, handler.level))
                    handler.setLevel(logging.CRITICAL + 1)
            if log_dir is not None:
                path = os.path.join(log_dir, f"{sdk_logger.name}.log")
                file_handler = logging.FileHandler(path)
                file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
                sdk_logger.addHandler(file_handler)
                added.append((sdk_logger, file_handler))
        yield
    finally:
        for sdk_logger, handler in added:
            sdk_logger.removeHandler(handler)
            if handler is not collected:
                handler.close()
        for sdk_logger, handler in saved:
            sdk_logger.addHandler(handler)
        for handler, level in muted:
            handler.setLevel(level)


def _restore_env(name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
