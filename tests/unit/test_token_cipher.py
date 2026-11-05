import pytest
from pydantic import SecretStr

from app.core.token_cipher import TokenCipher, TokenDecryptError

KEY = SecretStr("Ir4CqGprdHPkb0VX_HEMauTme_3WLmQeHI2Oj0rjo20=")
OTHER_KEY = SecretStr("z8AbuP5-FRaicVPqbhhAY1CFdcsd3NHgdcCfqV0JqTA=")
PLAINTEXT = "1//refresh-token-from-google"


def test_round_trip_returns_the_plaintext() -> None:
    cipher = TokenCipher(KEY)

    ciphertext = cipher.encrypt(PLAINTEXT)

    assert ciphertext != PLAINTEXT
    assert PLAINTEXT not in ciphertext
    assert cipher.decrypt(ciphertext) == PLAINTEXT


def test_decryption_with_a_wrong_key_fails() -> None:
    ciphertext = TokenCipher(KEY).encrypt(PLAINTEXT)

    with pytest.raises(TokenDecryptError):
        TokenCipher(OTHER_KEY).decrypt(ciphertext)


def test_tampered_ciphertext_fails() -> None:
    ciphertext = TokenCipher(KEY).encrypt(PLAINTEXT)

    with pytest.raises(TokenDecryptError):
        TokenCipher(KEY).decrypt(ciphertext[:-4] + "AAAA")


def test_a_key_that_is_not_a_fernet_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        TokenCipher(SecretStr("not-a-fernet-key"))
