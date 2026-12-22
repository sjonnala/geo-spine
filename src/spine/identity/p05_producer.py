"""Product 05 producer privacy (Identity context, board ruling 5; Director decision 5, 2026-12-22).

``ProducerName`` in an operator's plot file may be personal data. It is never stored, logged or
echoed. When the caller supplies a salt, a plot carries a deterministic salted SHA-256
``producer_hash`` so plots from one producer can be grouped (de-duplicated) without the name;
without a salt, or when the name is absent, the hash is ``None``.

The salt is a secret held outside the repo and the data store: the CLI reads it from the
``P05_PRODUCER_SALT`` environment variable only, and it is never written to a receipt, a log line
or an error message. A salt shorter than ``MIN_SALT_CHARS`` is refused, because a short salt can be
guessed and then every common name can be hashed and matched.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Mapping

PRODUCER_NAME_KEY = "ProducerName"
# Postal addresses of Art. 4a(5) records can also identify a natural person: same treatment.
PERSONAL_KEYS = frozenset({PRODUCER_NAME_KEY, "PostalAddress"})
HASH_PREFIX = "p05-producer-v1"
MIN_SALT_CHARS = 16


class WeakSaltError(ValueError):
    """The producer salt is too short to keep names from being guessed. The salt is not echoed."""


def check_salt(salt: str) -> None:
    """Refuse a salt shorter than ``MIN_SALT_CHARS``. The message never contains the salt."""
    if len(salt) < MIN_SALT_CHARS:
        raise WeakSaltError(f"producer salt must be at least {MIN_SALT_CHARS} characters")


def normalise_name(name: str) -> str:
    """NFC, case-folded, inner whitespace collapsed: one producer spelled two ways hashes once."""
    return " ".join(unicodedata.normalize("NFC", name).casefold().split())


def producer_hash(name: object, salt: str | None) -> str | None:
    """Salted SHA-256 hex of the normalised name, or ``None`` with no salt or no usable name."""
    if not salt or not isinstance(name, str) or not name.strip():
        return None
    check_salt(salt)
    msg = f"{HASH_PREFIX}\x1f{salt}\x1f{normalise_name(name)}".encode()
    return hashlib.sha256(msg).hexdigest()


def safe_properties(props: Mapping[str, object]) -> dict[str, object]:
    """A copy of a feature's properties with every personal key removed."""
    return {k: v for k, v in props.items() if k not in PERSONAL_KEYS}
