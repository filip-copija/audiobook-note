from collections.abc import Iterator

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.backends import fail
from keyring.errors import PasswordDeleteError

from notecast import secrets


class MemoryKeyring(KeyringBackend):
    priority = 1  # type: ignore[assignment]

    def __init__(self) -> None:
        super().__init__()
        self.store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.store.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.store[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        if self.store.pop((service, username), None) is None:
            raise PasswordDeleteError("not found")


@pytest.fixture
def use_backend() -> Iterator[None]:
    previous = keyring.get_keyring()
    yield
    keyring.set_keyring(previous)


def test_memory_backend_round_trip(use_backend: None) -> None:
    backend = MemoryKeyring()
    keyring.set_keyring(backend)
    assert secrets.available()
    assert secrets.get("azure_key") is None
    secrets.set("azure_key", "value-1")
    assert secrets.get("azure_key") == "value-1"
    assert backend.store == {("notecast", "azure_key"): "value-1"}
    secrets.delete("azure_key")
    assert secrets.get("azure_key") is None
    secrets.delete("azure_key")  # deleting a missing secret is fine


def test_fail_backend_raises_unavailable(use_backend: None) -> None:
    keyring.set_keyring(fail.Keyring())
    assert not secrets.available()
    with pytest.raises(secrets.SecretsUnavailable):
        secrets.get("azure_key")
    with pytest.raises(secrets.SecretsUnavailable):
        secrets.set("azure_key", "x")
    with pytest.raises(secrets.SecretsUnavailable):
        secrets.delete("azure_key")
