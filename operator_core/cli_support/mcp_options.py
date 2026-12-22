"""Validation of the `mcp-serve` command options."""

from __future__ import annotations

import ipaddress
import math

import typer


def _is_loopback_host(host: str) -> bool:
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip().strip("[]")).is_loopback
    except ValueError:
        return False


def validate_mcp_serve_options(host: str, token: str | None, rate_limit: float) -> bool:
    """Reject unsafe `mcp-serve` option combinations; returns whether ``host`` is loopback."""
    if not math.isfinite(rate_limit) or rate_limit <= 0:
        typer.echo("Error: --rate-limit must be a finite positive number.", err=True)
        raise typer.Exit(code=1)

    loopback = _is_loopback_host(host)
    if not token and not loopback:
        typer.echo(
            f"Error: --host {host} exposes the server beyond this machine; "
            "a bearer token is required (--token or OPERATOR_HARNESS_MCP_TOKEN).",
            err=True,
        )
        raise typer.Exit(code=1)
    if token and not loopback and len(token.encode("utf-8")) < 32:
        typer.echo(
            "Error: a non-loopback MCP server requires a bearer token of at least "
            "32 bytes; generate one with a cryptographically secure random source.",
            err=True,
        )
        raise typer.Exit(code=1)
    return loopback
