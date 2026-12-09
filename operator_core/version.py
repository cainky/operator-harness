"""Operator version and API stability contract.

CORE_API_VERSION defines the stable interface boundary.  Anything at this
version is safe to depend on:

  Stable (v1):
    - Event schemas (field names, types, semantics)
    - Tool names and parameter schemas
    - CLI exit codes
    - Policy modes and semantics
    - Budget fields and enforcement
    - Run log JSONL format

  Unstable (may change between minor releases):
    - Provider adapter internals
    - Doctor check set
    - Compaction heuristics
    - Text formatting of human-readable output

Upgrade policy: CORE_API_VERSION increments only when a breaking change
is made to a stable surface.  Log readers should warn on
core_api_version > max(SUPPORTED_API_VERSIONS).
"""

from __future__ import annotations

# Bump this only on breaking changes to the stable surface.
CORE_API_VERSION: int = 1

# All versions this build can read/verify.
SUPPORTED_API_VERSIONS: frozenset[int] = frozenset({1})

# Human-readable package version (independent of API version).
PACKAGE_VERSION: str = "1.0.0"
