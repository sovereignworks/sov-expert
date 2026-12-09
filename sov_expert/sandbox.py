"""bwrap-sandboxed vendor CLI ACP host: host-side Unix socket gateway + built-in tool lockdown."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from sov_expert.acp import AcpSubprocessClient
from sov_expert.config import RouterConfig, SubscriptionLaneConfig
from sov_expert.gateway import GatewayUnixServer, PolicyGateway

SANDBOX_GATEWAY_SOCK = "/run/sov-gateway.sock"
SANDBOX_BRIDGE_PATH = "/run/sov-mcp-bridge.py"
SANDBOX_MCP_CFG_PATH = "/run/sov-mcp-config.json"

_MCP_SOCKET_BRIDGE_SRC = f"""import socket, sys
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect({SANDBOX_GATEWAY_SOCK!r})
r, w = sock.makefile('r', encoding='utf-8'), sock.makefile('w', encoding='utf-8')
for line in sys.stdin:
    if line.strip():
        w.write(line if line.endswith('\\n') else line + '\\n')
        w.flush()
        resp = r.readline()
        if resp:
            sys.stdout.write(resp)
            sys.stdout.flush()
"""


class SandboxError(RuntimeError):
    """Raised when sandbox isolation, mount allowlist, or lockdown profile checks fail."""


def vendor_lockdown_args(vendor_profile: str, mcp_config_path: str) -> list[str]:
    """Fail-closed verified CLI flags disabling built-in tools and pinning our MCP gateway."""
    if vendor_profile == "claude":
        return ["--restricted", "--tools", "", "--strict-mcp-config", "--mcp-config", mcp_config_path]
    if vendor_profile == "agy":
        return ["--stdio", "--sandbox", "--disable-telemetry", "--include-default-customizations=false"]
    if vendor_profile == "acp-peer":
        return ["--mcp-socket", SANDBOX_GATEWAY_SOCK]
    raise SandboxError(f"Unsupported or unverified vendor_profile: {vendor_profile!r}")


def _validate_allowlisted_files(
    ro_files: tuple[Path, ...], allowed_roots: tuple[Path, ...]
) -> list[Path]:
    """Strict allowlist: only regular non-symlink files inside explicitly allowed roots."""
    resolved_roots = tuple(r.resolve() for r in allowed_roots)
    validated: list[Path] = []
    for raw in ro_files:
        p = Path(raw)
        if p.is_symlink() or not p.is_file():
            raise SandboxError(f"Sandbox ro_files must be regular non-symlink files: {p}")
        resolved = p.resolve()
        if not any(resolved.is_relative_to(root) for root in resolved_roots):
            raise SandboxError(f"Refusing to mount host file outside allowed sandbox roots: {resolved}")
        validated.append(resolved)
    return validated


def build_bwrap_argv(
    command: tuple[str, ...], *, allow_network: bool = False, env_allowlist: tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None, ro_files: tuple[Path, ...] = (),
    allowed_ro_roots: tuple[Path, ...] = (), mount_pairs: tuple[tuple[Path, str, bool], ...] = (),
    bwrap_bin: str | None = None,
) -> list[str]:
    """Build a locked-down bwrap argv: empty /work, no host HOME/secrets, strict allowlist."""
    bwrap = bwrap_bin or shutil.which("bwrap")
    if not bwrap or not command:
        raise SandboxError("bwrap binary and non-empty command are required")
    argv = [
        bwrap, "--die-with-parent", "--new-session",
        "--unshare-pid", "--unshare-ipc", "--unshare-uts",
    ] + ([] if allow_network else ["--unshare-net"])
    for sys_dir in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(sys_dir).exists():
            argv.extend(["--ro-bind", sys_dir, sys_dir])
    if allow_network:
        for net_path in ("/etc/ssl", "/etc/resolv.conf"):
            if Path(net_path).exists():
                argv.extend(["--ro-bind", net_path, net_path])
    argv.extend(["--tmpfs", "/tmp", "--tmpfs", "/run", "--tmpfs", "/work", "--chdir", "/work"])
    for fp in _validate_allowlisted_files(ro_files, allowed_ro_roots):
        argv.extend(["--ro-bind", str(fp), str(fp)])
    for host_p, guest_p, writable in mount_pairs:
        argv.extend(["--bind" if writable else "--ro-bind", str(host_p), guest_p])
    argv.extend([
        "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/work", "--setenv", "SOV_EXPERT_SANDBOX", "1",
    ])
    for key in env_allowlist:
        if (val := os.environ.get(key)) is not None:
            argv.extend(["--setenv", key, val])
    for key, val in (extra_env or {}).items():
        argv.extend(["--setenv", key, val])
    return argv + ["--", *command]


class SandboxedAcpHost:
    """Runs PolicyGateway OUTSIDE bwrap on a Unix socket and hosts an isolated ACP peer inside."""

    def __init__(self, router: RouterConfig) -> None:
        self.router = router
        self._tmpdirs: list[tempfile.TemporaryDirectory[str]] = []
        self._servers: list[GatewayUnixServer] = []

    def _prepare_gateway_mounts(
        self, gateway: PolicyGateway, *, session_id: str, lane: str
    ) -> tuple[Path, list[tuple[Path, str, bool]], dict[str, object]]:
        td = tempfile.TemporaryDirectory(prefix="sov-expert-sbx-")
        os.chmod(td.name, 0o700)
        self._tmpdirs.append(td)
        root = Path(td.name)
        sock_path, bridge_path, cfg_path = root / "gateway.sock", root / "mcp_bridge.py", root / "mcp.json"
        self._servers.append(GatewayUnixServer(gateway, sock_path, session_id=session_id, lane=lane))
        bridge_path.write_text(_MCP_SOCKET_BRIDGE_SRC, encoding="utf-8")
        mcp_entry: dict[str, object] = {
            "name": "sov-expert-gateway",
            "command": "/usr/bin/python3",
            "args": [SANDBOX_BRIDGE_PATH],
        }
        cfg_text = json.dumps({"mcpServers": {"sov-expert-gateway": mcp_entry}}, indent=2)
        cfg_path.write_text(cfg_text, encoding="utf-8")
        mounts = [
            (sock_path, SANDBOX_GATEWAY_SOCK, True),
            (bridge_path, SANDBOX_BRIDGE_PATH, False),
            (cfg_path, SANDBOX_MCP_CFG_PATH, False),
        ]
        return root, mounts, mcp_entry

    def launch_subscription(
        self, lane_id: str, *, gateway: PolicyGateway, session_id: str,
        ro_files: tuple[Path, ...] = (), allowed_ro_roots: tuple[Path, ...] = (),
    ) -> tuple[AcpSubprocessClient, dict[str, object]]:
        resolved = self.router.resolve(lane_id)
        if resolved.kind != "subscription" or resolved.subscription is None:
            raise SandboxError(f"Lane {lane_id!r} is not an enabled subscription lane")
        return self._spawn(
            resolved.subscription, gateway=gateway, session_id=session_id,
            ro_files=ro_files, allowed_ro_roots=allowed_ro_roots,
        )

    def _spawn(
        self, sub: SubscriptionLaneConfig, *, gateway: PolicyGateway, session_id: str,
        ro_files: tuple[Path, ...] = (), allowed_ro_roots: tuple[Path, ...] = (),
    ) -> tuple[AcpSubprocessClient, dict[str, object]]:
        sbx_root, mounts, mcp_entry = self._prepare_gateway_mounts(
            gateway, session_id=session_id, lane=sub.name
        )
        lockdown = vendor_lockdown_args(sub.vendor_profile, SANDBOX_MCP_CFG_PATH)
        argv = build_bwrap_argv(
            tuple(sub.command) + tuple(lockdown), allow_network=sub.allow_network,
            env_allowlist=sub.env_allowlist, ro_files=ro_files,
            allowed_ro_roots=(sbx_root,) + allowed_ro_roots, mount_pairs=tuple(mounts),
        )
        proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        return AcpSubprocessClient(proc), mcp_entry

    def cleanup(self) -> None:
        for srv in self._servers:
            srv.close()
        self._servers.clear()
        for td in self._tmpdirs:
            td.cleanup()
        self._tmpdirs.clear()
