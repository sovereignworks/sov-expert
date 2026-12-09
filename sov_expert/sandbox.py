"""bwrap-sandboxed vendor CLI ACP host with built-in tool lockdown."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from sov_expert.acp import AcpSubprocessClient
from sov_expert.config import RouterConfig, SubscriptionLaneConfig


class SandboxError(RuntimeError):
    """Raised when sandbox setup violates isolation invariants."""


def vendor_lockdown_args(vendor_profile: str, mcp_config_path: str) -> list[str]:
    """Return vendor-specific flags that disable built-in shell/FS tools and force MCP gateway."""
    if vendor_profile == "claude":
        return [
            "--tools",
            "",
            "--strict-mcp-config",
            "--mcp-config",
            mcp_config_path,
        ]
    if vendor_profile == "codex":
        return [
            "--sandbox",
            "read-only",
            "--disable-shell",
            "--mcp-config",
            mcp_config_path,
        ]
    if vendor_profile == "agy":
        return [
            "--no-builtin-tools",
            "--mcp-config",
            mcp_config_path,
        ]
    return ["--mcp-config", mcp_config_path]


_FORBIDDEN_EXACT = frozenset({"/", "/etc", "/home", "/root", "/proc", "/sys", "/var"})
_FORBIDDEN_SUBTREES = ("/etc/sovworks", "/root")


def _validate_ro_binds(ro_binds: tuple[str, ...]) -> list[str]:
    validated: list[str] = []
    home = str(Path.home().resolve())
    secret_home = tuple(f"{home}/{d}" for d in (".ssh", ".config", ".aws", ".gnupg"))
    for raw in ro_binds:
        resolved = str(Path(raw).resolve())
        if (
            resolved in _FORBIDDEN_EXACT
            or resolved == home
            or any(resolved == p or resolved.startswith(p + "/") for p in _FORBIDDEN_SUBTREES)
            or any(resolved == p or resolved.startswith(p + "/") for p in secret_home)
        ):
            raise SandboxError(f"Refusing to mount sensitive host path into sandbox: {resolved}")
        validated.append(resolved)
    return validated


def build_bwrap_argv(
    command: tuple[str, ...],
    *,
    allow_network: bool = False,
    env_allowlist: tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None,
    ro_binds: tuple[str, ...] = (),
    bwrap_bin: str | None = None,
) -> list[str]:
    """Build a locked-down bwrap command with empty workspace, no host HOME/secrets, clearenv."""
    bwrap = bwrap_bin or shutil.which("bwrap")
    if not bwrap:
        raise SandboxError("bwrap binary not found; refusing to run unsandboxed vendor CLI")
    if not command:
        raise SandboxError("Command must be non-empty")

    argv: list[str] = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    if not allow_network:
        argv.append("--unshare-net")

    for sys_dir in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(sys_dir).exists():
            argv.extend(["--ro-bind", sys_dir, sys_dir])

    if allow_network:
        for net_path in ("/etc/ssl", "/etc/resolv.conf"):
            if Path(net_path).exists():
                argv.extend(["--ro-bind", net_path, net_path])

    argv.extend(["--tmpfs", "/tmp", "--tmpfs", "/work", "--chdir", "/work"])

    for path in _validate_ro_binds(ro_binds):
        argv.extend(["--ro-bind", path, path])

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
        val = os.environ.get(key)
        if val is not None:
            argv.extend(["--setenv", key, val])
    for key, val in (extra_env or {}).items():
        argv.extend(["--setenv", key, val])

    argv.append("--")
    argv.extend(command)
    return argv


class SandboxedAcpHost:
    """Launches an authorized vendor CLI (or isolated test peer) inside bwrap speaking ACP."""

    def __init__(self, router: RouterConfig) -> None:
        self.router = router
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def _write_mcp_config(
        self, gateway_cmd: tuple[str, ...], directory: Path
    ) -> Path:
        cfg_path = directory / "mcp-gateway.json"
        payload = {
            "mcpServers": {
                "sov-expert-gateway": {
                    "command": gateway_cmd[0],
                    "args": list(gateway_cmd[1:]),
                }
            }
        }
        cfg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return cfg_path

    def launch_subscription(
        self,
        lane_id: str,
        *,
        gateway_cmd: tuple[str, ...],
        ro_binds: tuple[str, ...] = (),
    ) -> AcpSubprocessClient:
        resolved = self.router.resolve(lane_id)
        if resolved.kind != "subscription" or resolved.subscription is None:
            raise SandboxError(f"Lane {lane_id!r} is not an enabled subscription lane")
        return self._spawn(resolved.subscription, gateway_cmd=gateway_cmd, ro_binds=ro_binds)

    def _spawn(
        self,
        sub: SubscriptionLaneConfig,
        *,
        gateway_cmd: tuple[str, ...],
        ro_binds: tuple[str, ...] = (),
    ) -> AcpSubprocessClient:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="sov-expert-sbx-")
        cfg_path = self._write_mcp_config(gateway_cmd, Path(self._tmpdir.name))
        full_cmd = tuple(sub.command) + tuple(
            vendor_lockdown_args(sub.vendor_profile, str(cfg_path))
        )
        argv = build_bwrap_argv(
            full_cmd,
            allow_network=sub.allow_network,
            env_allowlist=sub.env_allowlist,
            ro_binds=(str(cfg_path),) + ro_binds,
        )
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return AcpSubprocessClient(proc)

    def launch_isolated_test_peer(
        self,
        command: tuple[str, ...],
        *,
        ro_binds: tuple[str, ...] = (),
    ) -> AcpSubprocessClient:
        """Launch a networkless, secret-free sandboxed ACP test peer inside real bwrap."""
        argv = build_bwrap_argv(command, allow_network=False, ro_binds=ro_binds)
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return AcpSubprocessClient(proc)

    def cleanup(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
