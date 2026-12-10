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


# --- Round 2: formats measured as leaking before (each failed on 74ce632) -----------

PGP_BODY = "lQOYBGJ4abc" + "A1b2C3d4E5" * 40 + "=ab12"


@pytest.mark.parametrize("header", [
    "Version: GnuPG v2.0.22 (GNU/Linux)",
    "Comment: Alice's key.",
    "Charset: UTF-8",
])
def test_pgp_private_key_blocks_with_armor_headers(header):
    block = (
        f"-----BEGIN PGP PRIVATE KEY BLOCK-----\n{header}\n\n{PGP_BODY}\n"
        "-----END PGP PRIVATE KEY BLOCK-----"
    )
    out, counts = redact(f"x\n{block}\ny")
    assert counts.get("PGP_BLOCK", 0) + counts.get("PEM", 0) == 1  # whichever matches first
    assert PGP_BODY[:40] not in out and header not in out
    assert out.startswith("x\n") and out.endswith("\ny")


@pytest.mark.parametrize("secret,label", [
    ("sk_live_" + "A1b2C3d4E5f6G7h8I9j0K1l2", "VENDOR_TOKEN"),
    ("rk_live_" + "A1b2C3d4E5f6G7h8I9j0K1l2", "VENDOR_TOKEN"),
    ("npm_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8", "VENDOR_TOKEN"),
    ("glpat-" + "A1b2C3d4E5f6G7h8I9j0", "VENDOR_TOKEN"),
    ("hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7", "VENDOR_TOKEN"),
    ("SG." + "A1b2C3d4E5f6G7h8I9j0K1" + "." + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4", "VENDOR_TOKEN"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZDEyMzQ1Njc4OQ==", "AUTH_HEADER"),
    ("Authorization: token S3cr3tValueXYZ98765abcdef", "AUTH_HEADER"),
    ("AccountKey=" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0==", "AZURE_KEY"),
    ("PASSWORD=S3cr3tValueXYZ98765abcdef", "NAMED_SECRET"),
    ('{"db_password": "S3cr3tValueXYZ98765abcdef"}', "NAMED_SECRET"),
    ("CLIENT_SECRET: S3cr3tValueXYZ98765abcdef", "NAMED_SECRET"),
    ("AUTH_TOKEN=S3cr3tValueXYZ98765abcdef", "NAMED_SECRET"),
])
def test_more_credential_formats(secret, label):
    out, counts = redact(f"before {secret} after")
    assert label in counts, (out, counts)
    tail = secret[-12:].rstrip('"}=')
    assert tail not in out
    assert "before" in out and "after" in out


@pytest.mark.parametrize("url,host", [
    ("https://deploy:S3cr3tValueXYZ@git.example.com/x.git", "git.example.com/x.git"),
    ("ftp://admin:S3cr3tValueXYZ@10.0.0.5/", "10.0.0.5/"),
    ("ssh://git:S3cr3tValueXYZ@host.example/repo", "host.example/repo"),
])
def test_url_credentials_redacted_host_kept(url, host):
    out, counts = redact(f"origin {url} (fetch)")
    assert counts.get("URL_CREDENTIALS") == 1 and "S3cr3tValueXYZ" not in out
    assert host in out


def test_many_cert_begin_lines_stay_fast_at_one_megabyte():
    # Measured on 74ce632: 38000 BEGIN lines (1 MB) took 5.2 s in the PEM pattern alone.
    blob = "-----BEGIN CERTIFICATE-----\n" * 38000
    t0 = time.perf_counter()
    Redactor().redact(blob)
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize("text", [
    "max_tokens=4096 token_count: 123456789012345 tokens: 50000",
    "http://localhost:8080/api/v1/users?email=a@b.com",
    "ssh://git@github.com/x/y.git git@github.com:cainky/operator.git",
    "secret_name=my-secret-ref ok",
    "password: required",
    "my_password = get_password_from_vault_service()",
    "PASSWORD_FILE=/run/secrets/pw",
    "Authorization: required for this endpoint",
    "npm_config_cache=/tmp/x sk_live is the Stripe prefix hf_ glpat docs",
])
def test_new_patterns_leave_ordinary_output_alone(text):
    out, counts = redact(text)
    assert out == text and counts == {}
