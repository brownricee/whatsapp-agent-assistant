from app.core.signature import verify_signature

SECRET = "test-app-secret"
BODY = b'{"hello":"world"}'
# Reference value from `openssl dgst -sha256 -hmac test-app-secret`, not from the code under test.
VALID_DIGEST = "c3089f31e137ed0192db28b06f069b1b4e49ae9db35160a2031d142cdb418a5a"


def test_accepts_correct_signature() -> None:
    assert verify_signature(BODY, f"sha256={VALID_DIGEST}", SECRET) is True


def test_rejects_wrong_digest() -> None:
    assert verify_signature(BODY, "sha256=" + "0" * 64, SECRET) is False


def test_rejects_signature_for_a_different_body() -> None:
    assert verify_signature(b'{"hello":"mars"}', f"sha256={VALID_DIGEST}", SECRET) is False


def test_rejects_signature_made_with_a_different_secret() -> None:
    assert verify_signature(BODY, f"sha256={VALID_DIGEST}", "another-secret") is False


def test_rejects_missing_header() -> None:
    assert verify_signature(BODY, "", SECRET) is False


def test_rejects_wrong_prefix() -> None:
    assert verify_signature(BODY, f"sha1={VALID_DIGEST}", SECRET) is False
    assert verify_signature(BODY, VALID_DIGEST, SECRET) is False


def test_rejects_uppercase_hex_digest() -> None:
    # Meta sends lowercase hex; the spec's expected string is lowercase. Pin that on purpose.
    assert verify_signature(BODY, f"sha256={VALID_DIGEST.upper()}", SECRET) is False


def test_rejects_non_ascii_header_without_raising() -> None:
    assert verify_signature(BODY, "sha256=éé", SECRET) is False
