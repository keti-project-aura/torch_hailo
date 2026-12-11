"""Warn when the installed Hailo stack does not match a tested combination."""

from __future__ import annotations

import warnings

# Tested (major, minor) versions per package. A package may list several
# versions because Hailo-8 and Hailo-10H use different toolchains:
#
# * Hailo-8:   DFC 3.34 compiles HEFs, HailoRT 4.24 runs them.
# * Hailo-10H: DFC 5.5 compiles HEFs, HailoRT 5.5 runs them.
#
# DFC 5.5 cannot allocate a hailo8 HEF, so it is tested for hailo10h only.
_EXPECTED: dict[str, tuple[tuple[int, int], ...]] = {
    "hailo_sdk_client": ((3, 34), (5, 5)),
    "hailo_platform": ((4, 24), (5, 5)),
    "torch": ((2, 9),),
    "torchao": ((0, 17),),
}


def _major_minor(version: str) -> tuple[int, int] | None:
    parts = str(version).split("+", 1)[0].split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def warn_if_untested_versions() -> list[str]:
    """Return and emit warnings for packages outside the tested major.minor set."""

    messages: list[str] = []
    for name, expected in _EXPECTED.items():
        try:
            module = __import__(name)
        except ImportError:
            continue
        raw = getattr(module, "__version__", None)
        if raw is None:
            continue
        actual = _major_minor(str(raw))
        if actual is None or actual not in expected:
            tested = ", ".join(f"{major}.{minor}.x" for major, minor in expected)
            message = f"{name} {raw} is installed; torch-hailo was tested with {name} {tested}."
            messages.append(message)
            warnings.warn(message, UserWarning, stacklevel=2)
    return messages
