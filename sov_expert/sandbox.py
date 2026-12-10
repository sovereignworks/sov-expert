"""bwrap-sandboxed ACP host: host-side Unix socket gateway + bidirectional stdio bridge."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from sov_expert.acp import AcpSubprocessClient
from sov_expert.config import RouterConfig
from sov_expert.egress import EgressAllowlistProxy
from sov_expert.gateway import GatewayUnixServer, PolicyGateway

SANDBOX_GATEWAY_SOCK = "/run/sov-gateway.sock"
SANDBOX_EGRESS_SOCK = "/run/sov-egress.sock"
SANDBOX_BRIDGE_PATH = "/run/sov-mcp-bridge.py"
SANDBOX_MCP_CFG_PATH = "/run/sov-mcp-config.json"
_KNOWN_VENDOR_BINS = frozenset({"claude", "codex", "agy", "grok", "muse", "openclient", "opencode"})

_MCP_SOCKET_BRIDGE_SRC = f"""import socket, sys, threading
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect({SANDBOX_GATEWAY_SOCK!r})
def _in():
    try:
        for line in sys.stdin.buffer:
            if line.strip(): sock.sendall(line if line.endswith(b'\\n') else line + b'\\n')
    finally:
        try: sock.shutdown(socket.SHUT_WR)
        except OSError: pass
t = threading.Thread(target=_in, daemon=True); t.start()
for line in sock.makefile('rb'):
    sys.stdout.buffer.write(line); sys.stdout.buffer.flush()
t.join(timeout=1)
"""


class SandboxError(RuntimeError):
    """Raised when sandbox isolation, mount allowlist, or verified profile checks fail."""


def vendor_lockdown_args(
    vendor_profile: str, mcp_config_path: str, command: tuple[str, ...] = ()
) -> list[str]:
    """Fail-closed profile registry: 'acp-stdio' refuses bare vendor CLIs without lockdown proof."""
    _ = mcp_config_path
    if vendor_profile == "acp-stdio":
        if command and Path(command[0]).name.lower() in _KNOWN_VENDOR_BINS:
            raise SandboxError(
                f"Refusing to run vendor binary {command[0]!r} under generic 'acp-stdio' profile"
            )
        return []
    raise SandboxError(
        f"Unsupported or unverified vendor_profile {vendor_profile!r} (v1 allows 'acp-stdio')"
    )


def _validate_allowlisted_files(
    ro_files: tuple[Path, ...], allowed_roots: tuple[Path, ...]
) -> list[Path]:
    """Strict allowlist: only regular non-symlink files inside explicitly allowed roots."""
    roots = tuple(r.resolve() for r in allowed_roots)
    out: list[Path] = []
    for raw in ro_files:
        p = Path(raw)
        if p.is_symlink() or not p.is_file():
            raise SandboxError(f"Sandbox ro_files must be regular non-symlink files: {p}")
        resolved = p.resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            raise SandboxError(
                f"Refusing to mount host file outside allowed sandbox roots: {resolved}"
            )
        out.append(resolved)
    return out


def build_bwrap_argv(
    command: tuple[str, ...],
    *,
    env_allowlist: tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None,
    ro_files: tuple[Path, ...] = (),
    allowed_ro_roots: tuple[Path, ...] = (),
    mount_pairs: tuple[tuple[Path, str, bool], ...] = (),
    bwrap_bin: str | None = None,
) -> list[str]:
    """Build locked-down bwrap argv: unconditional --unshare-net, empty /work, strict allowlist."""
    bwrap = bwrap_bin or shutil.which("bwrap")
    if not bwrap or not command:
        raise SandboxError("bwrap binary and non-empty command are required")
    argv = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-net",
    ]
    for d in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(d).exists():
            argv.extend(["--ro-bind", d, d])
    argv.extend(["--tmpfs", "/tmp", "--tmpfs", "/run", "--tmpfs", "/work", "--chdir", "/work"])
    for fp in _validate_allowlisted_files(ro_files, allowed_ro_roots):
        argv.extend(["--ro-bind", str(fp), str(fp)])
    for host_p, guest_p, writable in mount_pairs:
        argv.extend(["--bind" if writable else "--ro-bind", str(host_p), guest_p])
    argv.extend(
        [
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "SOV_EXPERT_SANDBOX",
            "1",
        ]
    )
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
        self._servers: list[GatewayUnixServer | EgressAllowlistProxy] = []

    def _prepare_gateway_mounts(
        self, gateway: PolicyGateway, *, session_id: str, lane: str
    ) -> tuple[Path, list[tuple[Path, str, bool]], dict[str, object]]:
        td = tempfile.TemporaryDirectory(prefix="sov-expert-sbx-")
        os.chmod(td.name, 0o700)
        self._tmpdirs.append(td)
        root = Path(td.name)
        sock_p, bridge_p, cfg_p = root / "gateway.sock", root / "mcp_bridge.py", root / "mcp.json"
        self._servers.append(GatewayUnixServer(gateway, sock_p, session_id=session_id, lane=lane))
        bridge_p.write_text(_MCP_SOCKET_BRIDGE_SRC, encoding="utf-8")
        mcp_entry: dict[str, object] = {
            "name": "sov-expert-gateway",
            "command": "/usr/bin/python3",
            "args": [SANDBOX_BRIDGE_PATH],
            "env": [],
        }
        cfg_p.write_text(
            json.dumps({"mcpServers": {"sov-expert-gateway": mcp_entry}}), encoding="utf-8"
        )
        return (
            root,
            [
                (sock_p, SANDBOX_GATEWAY_SOCK, True),
                (bridge_p, SANDBOX_BRIDGE_PATH, False),
                (cfg_p, SANDBOX_MCP_CFG_PATH, False),
            ],
            mcp_entry,
        )

    def launch_subscription(
        self,
        lane_id: str,
        *,
        gateway: PolicyGateway,
        session_id: str,
        ro_files: tuple[Path, ...] = (),
        allowed_ro_roots: tuple[Path, ...] = (),
    ) -> tuple[AcpSubprocessClient, dict[str, object]]:
        resolved = self.router.resolve(lane_id)
        if resolved.kind != "subscription" or resolved.subscription is None:
            raise SandboxError(f"Lane {lane_id!r} is not an enabled subscription lane")
        sub = resolved.subscription
        # Validate lockdown profile BEFORE starting any host sockets or tempdirs.
        lockdown = vendor_lockdown_args(sub.vendor_profile, SANDBOX_MCP_CFG_PATH, sub.command)
        try:
            sbx_root, mounts, mcp_entry = self._prepare_gateway_mounts(
                gateway, session_id=session_id, lane=sub.name
            )
            extra_env: dict[str, str] = {}
            if sub.allowed_egress_hosts:
                egress_sock = sbx_root / "egress.sock"
                self._servers.append(EgressAllowlistProxy(egress_sock, sub.allowed_egress_hosts))
                mounts.append((egress_sock, SANDBOX_EGRESS_SOCK, True))
                extra_env["SOV_EGRESS_SOCK"] = SANDBOX_EGRESS_SOCK
            argv = build_bwrap_argv(
                tuple(sub.command) + tuple(lockdown),
                env_allowlist=sub.env_allowlist,
                extra_env=extra_env,
                ro_files=ro_files,
                allowed_ro_roots=(sbx_root,) + allowed_ro_roots,
                mount_pairs=tuple(mounts),
            )
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            return AcpSubprocessClient(proc), mcp_entry
        except Exception:
            self.cleanup()
            raise

    def cleanup(self) -> None:
        first_err: Exception | None = None
        while self._servers:
            srv = self._servers.pop()
            try:
                srv.close()
            except Exception as exc:  # noqa: BLE001
                first_err = first_err or exc
        while self._tmpdirs:
            td = self._tmpdirs.pop()
            try:
                td.cleanup()
            except Exception as exc:  # noqa: BLE001
                first_err = first_err or exc
        if first_err is not None:
            raise first_err
