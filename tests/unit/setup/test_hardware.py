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


@pytest.mark.parametrize(
    "devices,installed,kernel_error,index,problem,reason",
    [
        ([("gfx1201", 16)], {"gfx1201"}, None, 0, None, ""),
        ([("gfx1036", 32), ("gfx1102", 8), ("gfx1100", 24)], set(), None, 2, None, ""),
        ([], set(), None, None, "amd_runtime", "Adrenalin"),
        ([("gfx1036", 32)], set(), None, 0, "unsupported_card", "RX 9000 / RX 7000"),
        ([("gfx1100", 16)], {"gfx1201"}, None, 0, "amd_wrong_target", "9070 series"),
        ([("gfx1100", 16)], set(), "HIP error", 0, "amd_runtime", "HIP error"),
        ([("gfx1100", 4)], set(), None, 0, "small_card", "at least 6 GB"),
    ],
)
def test_detect_hip(monkeypatch, devices, installed, kernel_error, index, problem, reason):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from kitshot.setup import gpu_backend, hardware

    props = [
        SimpleNamespace(name=f"Card {arch}", gcnArchName=f"{arch}:xnack-", total_memory=gb * 2**30)
        for arch, gb in devices
    ]
    cuda = SimpleNamespace(
        is_available=lambda: bool(devices),
        device_count=lambda: len(devices),
        get_device_properties=props.__getitem__,
        set_device=Mock(),
    )
    ones = Mock()
    if kernel_error:
        ones.return_value.add.return_value.item.side_effect = RuntimeError(kernel_error)
    fake = SimpleNamespace(
        __version__="test torch",
        version=SimpleNamespace(hip="10.2", cuda=None),
        cuda=cuda,
        ones=ones,
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(gpu_backend, "installed_targets", lambda: installed)
    card = hardware.detect()
    assert card == Hardware.from_json(card.to_json())
    assert (card.hip, card.torch, card.device) == ("10.2", "test torch", index)
    assert card.experimental and card.problem == problem and card.blocked == bool(problem)
    assert card.has_gpu == (problem is None)
    if index is not None:
        assert (card.name, card.arch, card.total_bytes) == (
            props[index].name,
            devices[index][0],
            props[index].total_memory,
        )
    if problem:
        assert reason in card.reason and "CUDA" not in card.describe()
    if problem == "amd_wrong_target":
        assert "Start.bat --amd" in card.reason and "7900 series" in card.reason
    if problem is None or kernel_error:
        ones.assert_called_once_with(1, device=f"cuda:{index}")
        ones.return_value.add.return_value.item.assert_called_once_with()
    else:
        ones.assert_not_called()
    if len(devices) > 1:
        cuda.set_device.assert_called_once_with(index)
    else:
        cuda.set_device.assert_not_called()


def test_installed_targets_ignore_family_packages():
    from importlib.metadata import PackageNotFoundError

    from kitshot.setup.gpu_backend import installed_targets

    def version(name):
        if name in {
            "amd-torch-device-gfx110x",
            "amd-torch-device-gfx12-0",
            "amd-torch-device-gfx1101",
        }:
            return "2.15"
        raise PackageNotFoundError(name)

    assert installed_targets(version) == {"gfx1101"}
