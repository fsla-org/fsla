# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check both version and installed Python sources of the independent entmax oracle."""
from __future__ import annotations

import hashlib
import json
from importlib import metadata
from pathlib import Path

PIN_PATH = Path(__file__).resolve().parent / "entmax_pin.json"


def load_pin() -> dict:
    return json.loads(PIN_PATH.read_text())


def installed_package_root() -> Path:
    """Where pip put `entmax`, not a path this repository owns."""
    import entmax as _entmax_pkg
    return Path(_entmax_pkg.__file__).resolve().parent


def package_sha256(root: Path) -> tuple[str, int]:
    """The recipe `entmax_pin.json` states, re-implemented from the RECIPE so that a digest
    checked by the same code that wrote it checks something."""
    digest = hashlib.sha256()
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts)
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest(), len(files)


def gate() -> None:
    """Refuse to proceed if the installed `entmax` is not the ratified one.

    Two independent checks, because either alone is beatable: a version string does
    not prove the files it names are the files on disk (an editable or re-published
    install can carry the same version string over different bytes), and a bare
    digest with no recorded version gives a reader nothing to look up. Called at
    `reference.py`'s import site -- the crown-jewel routing reference is unusable
    without a live `entmax` import, so this is the one place that import cannot be
    skipped.
    """
    pin = load_pin()
    installed_version = metadata.version("entmax")
    if installed_version != pin["version"]:
        raise RuntimeError(
            f"CLOSED-WORLD: installed entmax=={installed_version}, ratified pin "
            f"names {pin['version']} ({PIN_PATH}). The routing reference's measured "
            "figures (the 1.421e-14 dual-run agreement, PRODUCER_ATOL) describe the "
            "ratified version only. The dual-run protocol imports the same install on "
            "both sides and cannot see this drift itself -- re-measure against the "
            "new version and re-pin (update entmax_pin.json's version and package_sha256) "
            "before using it as a reference.")
    root = installed_package_root()
    here, count = package_sha256(root)
    if count != pin["file_count"] or here != pin["package_sha256"]:
        raise RuntimeError(
            f"CLOSED-WORLD: installed entmax=={installed_version} at {root} does not "
            f"match its pinned digest ({PIN_PATH}) -- {count} files on disk vs "
            f"{pin['file_count']} pinned, digest {here} vs {pin['package_sha256']}. "
            "Same version string, different bytes: an editable or re-published "
            "install moved under the pin. Re-measure and re-pin before trusting it as "
            "a reference.")
