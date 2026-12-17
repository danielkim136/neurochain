from neurochain.repro import skip_reasons, unexpected_skips

LOG = """
tests/test_rtl.py ........s
=========================== short test summary info ============================
SKIPPED [1] tests/test_rtl.py:334: counting toggles needs Verilator 5.036 (--trace-saif)
SKIPPED [2] tests/test_frontend.py:20: ngspice not installed
1 passed, 3 skipped in 1.00s
"""


def test_only_the_saif_skip_is_allowed() -> None:
    assert [where for where, _ in skip_reasons(LOG)] == [
        "tests/test_rtl.py:334",
        "tests/test_frontend.py:20",
    ]
    assert unexpected_skips(LOG) == ["tests/test_frontend.py:20: ngspice not installed"]
    assert unexpected_skips("12 passed in 3.0s") == []
