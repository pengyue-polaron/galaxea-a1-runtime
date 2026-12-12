#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/runtime/a1_console.sh"

config_args=(--repo-root "${ROOT}" --shell)
if [[ -n "${A1_SYSTEM_CONFIG_PATH:-}" ]]; then
  config_args+=("${A1_SYSTEM_CONFIG_PATH}")
fi
"${ROOT}/.venv/bin/python" -m galaxea_a1_runtime.configuration.system "${config_args[@]}" >/dev/null

if [[ "$(loginctl show-user "$(id -u)" -p Linger --value)" != "yes" ]]; then
  loginctl enable-linger "$(id -un)"
fi
unit_root="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
mkdir -p "${unit_root}"
unit="${unit_root}/a1-workspace.service"
escaped_root="${ROOT//%/%%}"
escaped_root="${escaped_root//\\/\\\\}"
escaped_root="${escaped_root//\"/\\\"}"
cat > "${unit}" <<EOF
[Unit]
Description=Galaxea A1 web workspace

[Service]
Type=simple
WorkingDirectory=${ROOT//%/%%}
Environment="PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin"
ExecStart="${escaped_root}/scripts/runtime/a1_observability_runtime.sh" viser service
ExecStop="${escaped_root}/scripts/runtime/a1_observability_runtime.sh" viser stop
ExecStopPost="${escaped_root}/scripts/runtime/a1_observability_runtime.sh" viser stop-all
Restart=on-failure
RestartSec=5
KillSignal=SIGINT
KillMode=mixed
SendSIGKILL=no
TimeoutStopSec=40

[Install]
WantedBy=default.target
EOF
systemd-analyze --user verify "${unit}"
systemctl --user daemon-reload
systemctl --user enable a1-workspace.service
systemctl --user restart a1-workspace.service
a1_success "A1 workspace is enabled in the user service manager."
