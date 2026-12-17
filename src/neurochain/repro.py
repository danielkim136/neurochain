"""Check a clean-clone test run: only the skips that are expected may happen.

``make reproduce-offline`` runs every test that needs no downloaded dataset,
with pytest's skip report (``-rs``) on, and hands the log to
:func:`unexpected_skips`. A test that skips because ngspice, Verilator, Yosys
or nextpnr is missing then fails the run instead of passing quietly. The one
allowed skip is SAIF toggle counting, which needs Verilator 5.036 or newer
while Ubuntu 24.04 ships 5.020.
"""

from __future__ import annotations

import re

ALLOWED_SKIP_REASONS = ("--trace-saif",)
"""Substrings that mark an expected skip reason."""

_SKIP_LINE = re.compile(r"^SKIPPED \[\d+\] (?P<where>\S+?): (?P<reason>.*)$")


def skip_reasons(log: str) -> list[tuple[str, str]]:
    """Return ``(location, reason)`` for every skip line in a ``pytest -rs`` log."""
    found = []
    for line in log.splitlines():
        match = _SKIP_LINE.match(line.strip())
        if match:
            found.append((match.group("where"), match.group("reason")))
    return found


def unexpected_skips(log: str) -> list[str]:
    """Return the skip lines whose reason is not in :data:`ALLOWED_SKIP_REASONS`."""
    return [
        f"{where}: {reason}"
        for where, reason in skip_reasons(log)
        if not any(allowed in reason for allowed in ALLOWED_SKIP_REASONS)
    ]
