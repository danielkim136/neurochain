"""Fail if a ``pytest -rs`` log shows a skip other than the SAIF one.

Usage: ``python scripts/check_skips.py build/reproduce-offline.log``
"""

import sys
from pathlib import Path

from neurochain.repro import skip_reasons, unexpected_skips


def main() -> None:
    """Print the skips and exit 1 if any is unexpected."""
    log = Path(sys.argv[1]).read_text()
    skips = skip_reasons(log)
    bad = unexpected_skips(log)
    print(f"{len(skips)} skip line(s), {len(bad)} unexpected")
    for line in bad:
        print("  unexpected:", line)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
