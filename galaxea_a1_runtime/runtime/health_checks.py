"""Shared check results for runtime doctors."""

from embodied_ops import CheckResult as Check


def add_check(
    checks: list[Check],
    name: str,
    ok: bool,
    detail: str,
    *,
    required: bool = True,
) -> None:
    level = "PASS" if ok else ("FAIL" if required else "WARN")
    checks.append(Check(name, level, detail))


def add_level(checks: list[Check], name: str, level: str, detail: str) -> None:
    checks.append(Check(name, level, detail))
