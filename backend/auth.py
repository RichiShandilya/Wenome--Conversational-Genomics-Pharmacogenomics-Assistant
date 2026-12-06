"""auth.py - password hashing (PBKDF2, stdlib) and opaque session tokens."""
import hashlib
import hmac
import secrets

ITERATIONS = 200_000


def hash_password(password: str, salt: str = None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS).hex()
    return digest, salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    candidate, _ = hash_password(password, salt)
    return hmac.compare_digest(candidate, password_hash)


def new_token() -> str:
    return secrets.token_urlsafe(32)
