"""Provision the local credentials and TLS identity for the A1 workspace."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
from tempfile import TemporaryDirectory

from embodied_ops.artifacts import atomic_write_json

WEB_MOUNT = Path("/run/a1-web")
AUTH_DIRECTORY = "auth"
PASSWORD_FILE = f"{AUTH_DIRECTORY}/password.json"
INITIAL_PASSWORD_FILE = "initial-password"
CERTIFICATE_FILE = "workspace.crt"
KEY_FILE = "workspace.key"
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 256


def local_web_directory() -> Path:
    return Path.home() / ".config" / "galaxea-a1-runtime" / "web"


def set_password(directory: Path, password: str) -> None:
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Use {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_LENGTH} characters."
        )
    salt = secrets.token_bytes(16)
    atomic_write_json(
        directory / PASSWORD_FILE,
        {"salt": salt.hex(), "digest": _hash(password, salt).hex()},
    )


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)


def verify_password(directory: Path, password: str) -> bool:
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        return False
    try:
        record = json.loads((directory / PASSWORD_FILE).read_text(encoding="utf-8"))
        salt = bytes.fromhex(record["salt"])
        expected = bytes.fromhex(record["digest"])
        return hmac.compare_digest(_hash(password, salt), expected)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def provision(directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    (directory / AUTH_DIRECTORY).mkdir(mode=0o700, exist_ok=True)
    record = directory / PASSWORD_FILE
    if not record.is_file():
        initial = directory / INITIAL_PASSWORD_FILE
        if not initial.is_file():
            with os.fdopen(
                os.open(initial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
            ) as handle:
                handle.write(secrets.token_urlsafe(24) + "\n")
        set_password(directory, initial.read_text(encoding="utf-8").strip())

    if not all(
        (directory / filename).is_file() for filename in (CERTIFICATE_FILE, KEY_FILE)
    ):
        _provision_certificate(directory)


def _provision_certificate(directory: Path) -> None:
    hostname = socket.gethostname()
    result = subprocess.run(
        ["ip", "-j", "-4", "address", "show", "up", "scope", "global"],
        check=True,
        capture_output=True,
        text=True,
    )
    addresses = {"127.0.0.1"}
    for interface in json.loads(result.stdout):
        for entry in interface.get("addr_info", []):
            addresses.add(str(ipaddress.IPv4Address(entry["local"])))
    names = [f"DNS:{name}" for name in {hostname, f"{hostname}.local", "localhost"}]
    names.extend(f"IP:{ip}" for ip in sorted(addresses))
    with TemporaryDirectory(dir=directory) as staging:
        certificate = Path(staging) / CERTIFICATE_FILE
        key = Path(staging) / KEY_FILE
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-nodes",
                "-days",
                "365",
                "-subj",
                f"/CN={hostname}",
                "-addext",
                "subjectAltName=" + ",".join(sorted(names)),
                "-keyout",
                str(key),
                "-out",
                str(certificate),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        key.chmod(0o600)
        for item in (key, certificate):
            os.replace(item, directory / item.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "path"))
    args = parser.parse_args()
    directory = local_web_directory()
    if args.action == "init":
        provision(directory)
    print(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
