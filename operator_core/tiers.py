"""Scrutiny tiers: one setting that ties runner isolation, approval mode and done-checks together.

Tier pairings are enforced, and an impossible combination is an error, never a silent downgrade.
The CLI requires the isolated tier for yolo, including when no tier was selected.

| tier      | runners            | yolo | done-checks |
|-----------|--------------------|------|-------------|
| trusted   | native, wsl, docker| no   | optional    |
| standard  | native, wsl, docker| no   | required    |
| contained | docker, network off| no   | required    |
| isolated  | docker, network off| yes  | required    |

A contained run that cannot start Docker fails; it never falls back to native.
"""

from __future__ import annotations

from dataclasses import dataclass

TIERS = ("trusted", "standard", "contained", "isolated")
RUNNERS = ("native", "wsl", "docker")


class TierError(ValueError):
    """The requested flags cannot satisfy the tier."""


@dataclass(frozen=True)
class TierResult:
    tier: str
    runner_type: str


def resolve_tier(
    tier: str,
    *,
    runner_type: str | None,
    docker_network: str,
    yolo: bool,
    check_count: int,
) -> TierResult:
    """Validate flags against a tier and return the runner to use."""
    if not isinstance(tier, str):
        raise TierError("tier must be a string")
    if type(check_count) is not int or check_count < 0:
        raise TierError("check_count must be a non-negative integer")
    if type(yolo) is not bool:
        raise TierError("yolo must be a boolean")
    if runner_type is not None and (not isinstance(runner_type, str) or not runner_type):
        raise TierError("runner must be native, wsl, or docker")
    if not isinstance(docker_network, str) or not docker_network:
        raise TierError("docker network must be a non-empty string")
    name = tier.lower()
    if name not in TIERS:
        raise TierError(f"unknown --tier {tier!r} (use {', '.join(TIERS)})")
    runner = (runner_type or ("docker" if name in ("contained", "isolated") else "native")).lower()
    if runner not in RUNNERS:
        raise TierError(f"unknown runner {runner!r} (use {', '.join(RUNNERS)})")

    if yolo and name != "isolated":
        raise TierError(
            f"--tier {name} does not allow yolo: yolo is only for --tier isolated"
        )
    if name in ("standard", "contained", "isolated") and check_count == 0:
        raise TierError(
            f"--tier {name} needs at least one --check: the run must be verified by a "
            "command you chose, not by the model saying it is done"
        )
    if name in ("contained", "isolated"):
        if runner != "docker":
            raise TierError(f"--tier {name} requires --runner docker (got {runner})")
        if docker_network != "none":
            raise TierError(
                f"--tier {name} requires --docker-network none (got {docker_network})"
            )
    return TierResult(tier=name, runner_type=runner)
