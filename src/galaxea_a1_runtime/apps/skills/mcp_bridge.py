"""Thin Galaxea A1 MCP stdio bridge backed by ``embodied_ops.skills.SkillMcpBridge``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, TextIO

from embodied_ops.skills import (
    MCP_PROTOCOL_VERSION,
    SkillMcpBridge,
    run_skill_mcp_stdio,
)

from galaxea_a1_runtime.configuration.paths import SYSTEM_CONFIG

from .service import A1SkillService, build_a1_skill_service

__all__ = ["A1McpServer", "MCP_PROTOCOL_VERSION", "serve_a1_mcp_stdio"]


class A1McpServer:
    """Exposes Galaxea A1's unified ``SkillRegistry`` as MCP tools over stdio."""

    def __init__(
        self,
        *,
        service: A1SkillService | None = None,
        skill_url: str | None = None,
        max_workers: int = 4,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        if (service is None) == (skill_url is None):
            raise ValueError("Specify either `service` or `skill_url`")
        self.service = service
        self.skill_url = skill_url.rstrip("/") if skill_url else None
        self._bridge = SkillMcpBridge(
            registry=service.build_registry() if service is not None else None,
            skill_url=self.skill_url,
            server_name="galaxea-a1-robot-skills",
            server_version="0.1.0",
            max_workers=max_workers,
            stdin=stdin,
            stdout=stdout,
        )

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        return self._bridge.handle_request(request)

    def serve_stdio(self) -> None:
        self._bridge.serve_stdio()

    def close(self) -> None:
        try:
            self._bridge.close()
        finally:
            if self.service is not None:
                self.service.close()


def serve_a1_mcp_stdio(
    *,
    backend: str = "dryrun",
    skill_url: str | None = None,
    system_config: Path = SYSTEM_CONFIG,
    camera_preview_url: str | None = None,
    direct_cameras: bool = False,
) -> int:
    if skill_url and (camera_preview_url or direct_cameras):
        raise ValueError(
            "Cannot combine --skill-url with local camera options "
            "(--camera-preview-url / --direct-cameras)"
        )
    if skill_url:
        return run_skill_mcp_stdio(
            default_url=skill_url,
            server_name="galaxea-a1-robot-skills",
            server_version="0.1.0",
            argv=["--skill-url", skill_url],
        )
    service = build_a1_skill_service(
        backend,
        system_config=system_config,
        camera_preview_url=camera_preview_url,
        direct_cameras=direct_cameras,
    )
    server: A1McpServer | None = None
    try:
        server = A1McpServer(service=service)
        server.serve_stdio()
    finally:
        if server is not None:
            server.close()
        elif service is not None:
            service.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Galaxea A1 MCP stdio bridge")
    parser.add_argument("--backend", default="dryrun", choices=("dryrun", "real"))
    parser.add_argument("--skill-url", default=None)
    parser.add_argument("--system-config", type=Path, default=SYSTEM_CONFIG)
    parser.add_argument(
        "--camera-preview-url",
        default=None,
        help="Read-only HTTP camera preview URL when running in-process",
    )
    parser.add_argument(
        "--direct-cameras",
        action="store_true",
        help="Use exclusive SDK capture in-process while the host camera daemon is stopped",
    )
    args = parser.parse_args(argv)
    return serve_a1_mcp_stdio(
        backend=args.backend,
        skill_url=args.skill_url,
        system_config=args.system_config,
        camera_preview_url=args.camera_preview_url,
        direct_cameras=args.direct_cameras,
    )


if __name__ == "__main__":
    raise SystemExit(main())
