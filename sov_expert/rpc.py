"""Shared unbuffered stdio JSON-RPC 2.0 transport with stderr drain, chunking, and timeouts."""

from __future__ import annotations

import contextlib
import json
import os
import select
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import IO, Any

from sov_expert.pack import ServerSpec


def drain_stderr(stream: IO[bytes] | None, buf: deque[str]) -> None:
    if stream is None:
        return
    with contextlib.suppress(Exception):
        for raw in stream:
            buf.append(raw.decode("utf-8", errors="replace").rstrip())


def close_subprocess(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            with contextlib.suppress(Exception):
                pipe.close()


def jsonrpc_err(req_id: Any, code: int, message: str) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def read_jsonrpc_response(
    fd: int, rbuf: bytearray, expected_id: int, timeout_s: float, stderr_buf: deque[str],
    *, chunks: list[str] | None = None, on_agent_request: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Read JSON-RPC response matching expected_id (no 'method'), collecting ACP text chunks."""
    end = time.monotonic() + timeout_s
    while True:
        nl = rbuf.find(b"\n")
        if nl != -1:
            raw = bytes(rbuf[:nl]).decode("utf-8", errors="replace").strip()
            del rbuf[: nl + 1]
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            if "method" in msg:
                if "id" in msg and on_agent_request is not None:
                    on_agent_request(msg)
                elif chunks is not None and msg.get("method") == "session/update":
                    upd = (msg.get("params") or {}).get("update") or {}
                    if upd.get("sessionUpdate") == "agent_message_chunk":
                        txt = (upd.get("content") or {}).get("text")
                        if isinstance(txt, str):
                            chunks.append(txt)
                continue
            if msg.get("id") == expected_id:
                if "error" in msg:
                    raise RuntimeError(f"JSON-RPC error: {msg['error']}")
                return dict(msg.get("result") or {})
            continue
        rem = end - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"JSON-RPC timeout after {timeout_s}s: {'; '.join(stderr_buf)}")
        if select.select([fd], [], [], rem)[0]:
            chunk = os.read(fd, 4096)
            if not chunk:
                raise RuntimeError(f"Peer closed stdout: {'; '.join(stderr_buf)}")
            rbuf.extend(chunk)


class McpStdioClient:
    """Minimal JSON-RPC 2.0 MCP client over stdio with stderr drain and read timeout."""

    def __init__(self, spec: ServerSpec, timeout_s: float = 30.0) -> None:
        self.spec, self.timeout_s = spec, timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_buf: deque[str] = deque(maxlen=50)
        self._rbuf = bytearray()
        self._req_id = 0

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               **{k: os.environ[k] for k in self.spec.env_allowlist if k in os.environ}}
        self._stderr_buf.clear()
        self._rbuf.clear()
        self._proc = subprocess.Popen(
            list(self.spec.command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, bufsize=0, cwd=self.spec.cwd, env=env,
        )
        threading.Thread(target=drain_stderr, args=(self._proc.stderr, self._stderr_buf), daemon=True).start()
        try:
            self._rpc("initialize", {"protocolVersion": "2024-11-05", "clientInfo": {"name": "sov-expert"}})
        except Exception:
            self.close()
            raise
        return self._proc

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError(f"MCP server {self.spec.name} is not running")
        self._req_id += 1
        req = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params}
        proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        proc.stdin.flush()
        return read_jsonrpc_response(
            proc.stdout.fileno(), self._rbuf, self._req_id, self.timeout_s, self._stderr_buf
        )

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        return self._rpc("tools/call", {"name": name, "arguments": arguments})

    def close(self) -> None:
        proc, self._proc = self._proc, None
        close_subprocess(proc)
