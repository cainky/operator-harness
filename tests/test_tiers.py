"""Tier pairing rules."""

import pytest

from operator_core.tiers import TierError, resolve_tier


def r(tier, **kw):
    base = dict(runner_type=None, docker_network="none", yolo=False, check_count=1)
    base.update(kw)
    return resolve_tier(tier, **base)


def test_trusted_needs_no_checks_and_defaults_native():
    res = r("trusted", check_count=0)
    assert (res.tier, res.runner_type) == ("trusted", "native")


def test_standard_requires_a_check():
    with pytest.raises(TierError, match="--check"):
        r("standard", check_count=0)


def test_contained_forces_docker_and_refuses_native():
    assert r("contained").runner_type == "docker"
    with pytest.raises(TierError, match="docker"):
        r("contained", runner_type="native")


def test_contained_requires_no_network():
    with pytest.raises(TierError, match="network"):
        r("contained", docker_network="bridge")


@pytest.mark.parametrize("tier", ["trusted", "standard", "contained"])
def test_yolo_only_in_isolated(tier):
    with pytest.raises(TierError, match="yolo"):
        r(tier, yolo=True)
    assert r("isolated", yolo=True).tier == "isolated"


def test_unknown_tier():
    with pytest.raises(TierError, match="unknown"):
        r("paranoid")


@pytest.mark.parametrize("check_count", [-1, True, 1.0, "1", None])
def test_invalid_check_counts_cannot_satisfy_a_tier(check_count):
    with pytest.raises(TierError, match="check_count"):
        r("standard", check_count=check_count)


@pytest.mark.parametrize("tier", ["trusted", "standard", "contained", "isolated"])
def test_unknown_runner_is_rejected_for_every_tier(tier):
    with pytest.raises(TierError, match="runner"):
        r(tier, runner_type="unknown")


@pytest.mark.parametrize("value", [None, 1, "false"])
def test_yolo_requires_a_boolean(value):
    with pytest.raises(TierError, match="yolo"):
        r("isolated", yolo=value)


@pytest.mark.parametrize("value", [None, 1, True])
def test_tier_requires_a_string(value):
    with pytest.raises(TierError, match="tier"):
        r(value)


@pytest.mark.parametrize("value", ["", 1, False])
def test_runner_requires_a_known_name(value):
    with pytest.raises(TierError, match="runner"):
        r("trusted", runner_type=value)


@pytest.mark.parametrize("value", ["", None, 1])
def test_network_requires_a_nonempty_string(value):
    with pytest.raises(TierError, match="network"):
        r("trusted", docker_network=value)


def test_tier_and_runner_names_remain_case_insensitive():
    result = r("STANDARD", runner_type="WSL")
    assert (result.tier, result.runner_type) == ("standard", "wsl")
