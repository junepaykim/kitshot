"""Kernel compatibility uses the architectures reported by the installed build."""

import pytest

from kitshot.setup.hardware import (
    SMALL_CARD,
    UNSUPPORTED_CARD,
    Hardware,
    arch_supported,
    card_problem,
)

CU132 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]


@pytest.mark.parametrize(
    ("capability", "arches", "supported"),
    [
        ((6, 1), CU132, False),
        ((7, 0), CU132, False),
        ((7, 5), CU132, True),
        ((8, 9), CU132, True),
        ((12, 0), ["sm_75", "compute_90"], True),
        ((8, 9), ["sm_75", "compute_90"], False),
        ((12, 0), ["sm_8", "sm_90a", "compute_", "other_75"], False),
        ((12, 0), ["sm_90a", "sm_120"], True),
    ],
)
def test_arch_supported(capability, arches, supported):
    assert arch_supported(capability, arches) is supported


@pytest.mark.parametrize(
    ("capability", "gib", "expected"),
    [
        ((6, 1), 4, UNSUPPORTED_CARD),
        ((7, 5), 5.49, SMALL_CARD),
        ((7, 5), 5.5, None),
        ((8, 9), 16, None),
    ],
)
def test_card_problem(capability, gib, expected):
    problem, reason = card_problem("Test card", capability, CU132, gib)
    assert problem == expected
    if expected is None:
        assert reason is None
    else:
        assert "Test card" in reason
        assert ("sm_61" if expected == UNSUPPORTED_CARD else "5 GB") in reason


def test_from_json_preserves_the_probe_result():
    card = Hardware.from_json({"name": "Test card", "total_bytes": 4 * 2**30})
    assert card.reason is None and card.problem is None and not card.blocked
