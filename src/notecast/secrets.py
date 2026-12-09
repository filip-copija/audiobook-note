"""Secrets in the system keyring (Secret Service, Windows Credential Locker).

There is deliberately no plaintext fallback: without a keyring, features that
need a secret are disabled and the user is told why.
"""

from __future__ import annotations

import keyring
import keyring.errors
from keyring.backends import fail

SERVICE = "notecast"


class SecretsUnavailable(RuntimeError):
    """No usable keyring backend, or the keyring refused the operation."""


def available() -> bool:
    """Returns whether a real keyring backend is configured.

    Checks the backend only, without reading a secret, so it never triggers an
    unlock prompt.
    """
    try:
        backend = keyring.get_keyring()
    except keyring.errors.KeyringError:
        return False
    return not isinstance(backend, fail.Keyring) and backend.priority > 0


def get(name: str) -> str | None:
    """Returns the secret stored under ``name``, or None if there is none.

    Raises:
        SecretsUnavailable: If the keyring cannot be used.
    """
    try:
        return keyring.get_password(SERVICE, name)
    except keyring.errors.KeyringError as exc:
        raise SecretsUnavailable(_reason(exc)) from exc


def set(name: str, value: str) -> None:
    """Stores ``value`` under ``name``, replacing any previous value.

    Raises:
        SecretsUnavailable: If the keyring cannot be used.
    """
    try:
        keyring.set_password(SERVICE, name, value)
    except keyring.errors.KeyringError as exc:
        raise SecretsUnavailable(_reason(exc)) from exc


def delete(name: str) -> None:
    """Removes the secret stored under ``name``; does nothing if there is none.

    Raises:
        SecretsUnavailable: If the keyring cannot be used.
    """
    try:
        keyring.delete_password(SERVICE, name)
    except keyring.errors.PasswordDeleteError:
        if get(name) is not None:
            raise SecretsUnavailable(f"could not delete secret {name!r}") from None
    except keyring.errors.KeyringError as exc:
        raise SecretsUnavailable(_reason(exc)) from exc


def _reason(exc: Exception) -> str:
    return f"system keyring unavailable ({type(exc).__name__}): {exc}"
