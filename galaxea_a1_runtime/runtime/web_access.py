"""Provision and check local credentials for the A1 workspace."""

from __future__ import annotations

import argparse
from getpass import getpass
from pathlib import Path

from embodied_ops.workspace.credentials import (
    AUTH_DIRECTORY,
    INITIAL_PASSWORD_FILE,
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
    PASSWORD_FILE,
    SECONDARY_PASSWORD_FILE,
    add_secondary_password,
    change_password,
    provision_credentials as provision,
    set_password,
    verify_password,
)

WEB_MOUNT = Path("/run/a1-web")


def local_web_directory() -> Path:
    return Path.home() / ".config" / "galaxea-a1-runtime" / "web"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "path", "add-password"))
    args = parser.parse_args()
    directory = local_web_directory()
    if args.action == "add-password":
        try:
            add_secondary_password(directory, getpass("Second workspace password: "))
        except (ValueError, FileExistsError) as exc:
            parser.exit(2, f"{exc}\n")
        print("Second workspace password added.")
        return 0
    if args.action == "init":
        provision(directory)
    print(directory)
    return 0


__all__ = [
    "AUTH_DIRECTORY",
    "INITIAL_PASSWORD_FILE",
    "MAX_PASSWORD_LENGTH",
    "MIN_PASSWORD_LENGTH",
    "PASSWORD_FILE",
    "SECONDARY_PASSWORD_FILE",
    "WEB_MOUNT",
    "add_secondary_password",
    "change_password",
    "local_web_directory",
    "main",
    "provision",
    "set_password",
    "verify_password",
]


if __name__ == "__main__":
    raise SystemExit(main())
