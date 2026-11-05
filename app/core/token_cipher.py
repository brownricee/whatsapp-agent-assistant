"""Encryption at rest for stored Google tokens: Fernet (AES-128-CBC + HMAC-SHA256) with
``TOKEN_ENCRYPTION_KEY``.

Ciphertext is the Fernet token as text, which is what the ``*_enc`` columns hold. Neither the key
nor any plaintext ever appears in an exception raised here.
"""

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr


class TokenDecryptError(Exception):
    """The ciphertext was not produced with this key, or was altered."""


class TokenCipher:
    def __init__(self, key: SecretStr) -> None:
        """Raises ``ValueError`` when ``key`` is not a Fernet key (32 url-safe base64 bytes)."""
        try:
            self._fernet = Fernet(key.get_secret_value())
        except ValueError:
            raise ValueError("TOKEN_ENCRYPTION_KEY is not a valid Fernet key") from None

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode()).decode()

    def decrypt(self, ciphertext: str) -> str:
        try:
            return self._fernet.decrypt(ciphertext.encode()).decode()
        except InvalidToken:
            raise TokenDecryptError("token could not be decrypted") from None
