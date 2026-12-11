"""Unified ROS-free Skill Server and MCP Bridge for Galaxea A1."""

from .mcp_bridge import A1McpServer, MCP_PROTOCOL_VERSION, serve_a1_mcp_stdio
from .service import (
    DEFAULT_A1_SKILL_HOST,
    DEFAULT_A1_SKILL_PORT,
    A1SkillService,
    build_a1_skill_service,
    create_a1_skill_http_server,
    serve_a1_skill_server,
)

__all__ = [
    "DEFAULT_A1_SKILL_HOST",
    "DEFAULT_A1_SKILL_PORT",
    "MCP_PROTOCOL_VERSION",
    "A1McpServer",
    "A1SkillService",
    "build_a1_skill_service",
    "create_a1_skill_http_server",
    "serve_a1_mcp_stdio",
    "serve_a1_skill_server",
]
