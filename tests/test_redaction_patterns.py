"""Every credential format documented in SECURITY.md is actually redacted."""

from __future__ import annotations

import json
import time

import pytest

from operator_core.redaction import Redactor

AWS = "AKIAIOSFODNN7EXAMPL" + "E"
GH36 = "A" * 36
B64 = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"


def redact(text: str) -> tuple[str, dict[str, int]]:
    out, info = Redactor().redact(text)
    return out, {k: v for k, v in info.counts.items() if v}


@pytest.mark.parametrize("secret,label", [
    ("ghp_" + GH36, "GITHUB_TOKEN"),
    ("gho_" + GH36, "GITHUB_TOKEN"),
    ("ghs_" + GH36, "GITHUB_TOKEN"),
    ("github_pat_" + "A1b2C3d4E5f6G7h8I9j0K1_" + "x" * 40, "GITHUB_TOKEN"),
    ("sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2", "API_KEY"),
    ("sk-ant-api03-" + "a1B2c3D4e5F6g7H8i9J0k1L2", "API_KEY"),
    ("AIza" + "SyA-abcdefghijklmnopqrstuvwxyz01234"[:35], "GOOGLE_API_KEY"),
    (JWT, "JWT"),
    ("postgresql://admin:hunter2pass@db.internal:5432/app", "CONNECTION_STRING"),
    ("mongodb+srv://u:p4ssw0rd@cluster0.example.net/db", "CONNECTION_STRING"),
    ("Authorization: Bearer abcdef0123456789ABCDEF.tok", "BEARER_TOKEN"),
    ('api_key = "abcdef0123456789abcdef"', "API_KEY_ASSIGNMENT"),
    ("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "AWS_SECRET_ACCESS_KEY"),
])
def test_documented_formats_are_redacted(secret, label):
    out, counts = redact(f"before {secret} after")
    assert label in counts, (out, counts)
    for fragment in secret.split()[-1:]:
        assert fragment[-12:] not in out
    assert "before" in out and "after" in out


@pytest.mark.parametrize("wrapper", ["X_{}", "TOKEN_{}", "{}_suffix", "export K={}"])
def test_underscore_adjacent_secrets_are_caught(wrapper):
    for secret, label in [(AWS, "AWS_ACCESS_KEY_ID"), ("ghp_" + GH36, "GITHUB_TOKEN")]:
        out, counts = redact(wrapper.format(secret))
        assert label in counts and secret not in out


def test_encrypted_pem_with_header_lines():
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "Proc-Type: 4,ENCRYPTED\n"
        "DEK-Info: AES-128-CBC,0123456789ABCDEF0123456789ABCDEF\n\n"
        f"{B64}\n-----END RSA PRIVATE KEY-----"
    )
    out, counts = redact(f"x\n{pem}\ny")
    assert counts.get("PEM") == 1 and "DEK-Info" not in out


def test_pem_inside_json_with_escaped_newlines():
    key = f"-----BEGIN PRIVATE KEY-----\n{B64}\n-----END PRIVATE KEY-----\n"
    doc = json.dumps({"type": "service_account", "private_key": key})
    out, counts = redact(doc)
    assert counts.get("PEM") == 1 and B64 not in out


def test_many_begin_lines_without_end_is_not_quadratic():
    text = "-----BEGIN CERTIFICATE-----\n" + ("A" * 40 + "\n")
    blob = text * 3000
    t0 = time.perf_counter()
    Redactor().redact(blob)
    assert time.perf_counter() - t0 < 5.0


def test_ordinary_text_is_untouched():
    text = "task-force skill sk-learn bearer of news; api key rotation postgresql is a database"
    out, counts = redact(text)
    assert out == text and counts == {}
