"""Shared unbuffered stdio JSON-RPC 2.0 transport with stderr drain, chunking, and timeouts."""

from __future__ import annotations

import contextlib
import json
import os
import select
import socket
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from sov_expert.pack import ServerSpec


class UnixSocketServer:
    """Reusable 0600 host-side Unix socket accept loop (shared by Gateway & Egress proxy)."""

    def __init__(
        self, sock_path: Path, handler: Callable[[socket.socket], None], backlog: int = 16
    ) -> None:
        self.sock_path, self._handler, self._stop = sock_path, handler, threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock_path.unlink(missing_ok=True)
        self._sock.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        self._sock.listen(backlog)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handler, args=(conn,), daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=2)
        with contextlib.suppress(OSError):
            self.sock_path.unlink(missing_ok=True)


def drain_stderr(stream: IO[bytes] | None, buf: deque[str]) -> None:
    if stream is not None:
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


def send_and_read_rpc(
    proc: subprocess.Popen[bytes] | None,
    req_id: int,
    method: str,
    params: dict[str, Any],
    rbuf: bytearray,
    timeout_s: float,
    stderr_buf: deque[str],
    *,
    chunks: list[str] | None = None,
    on_agent_request: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if proc is None or proc.stdin is None or proc.stdout is None:
        raise RuntimeError("Subprocess pipes unavailable")
    proc.stdin.write(
        (
            json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n"
        ).encode()
    )
    proc.stdin.flush()
    return read_jsonrpc_response(
        proc.stdout.fileno(),
        rbuf,
        req_id,
        timeout_s,
        stderr_buf,
        chunks=chunks,
        on_agent_request=on_agent_request,
    )


def _handle_rpc_notification(
    msg: dict[str, Any],
    chunks: list[str] | None,
    on_agent_request: Callable[[dict[str, Any]], None] | None,
) -> None:
    if msg.get("id") is not None and on_agent_request is not None:
        on_agent_request(msg)
        return
    if chunks is None or msg.get("method") != "session/update":
        return
    upd = (msg.get("params") or {}).get("update") or {}
    if not isinstance(upd, dict) or upd.get("sessionUpdate") != "agent_message_chunk":
        return
    content = upd.get("content")
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        chunks.append(content["text"])


def _pop_jsonrpc_message(rbuf: bytearray) -> dict[str, Any] | None:
    nl = rbuf.find(b"\n")
    if nl == -1:
        return None
    raw = bytes(rbuf[:nl]).decode("utf-8", errors="replace").strip()
    del rbuf[: nl + 1]
    if not raw:
        return {}
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return msg if isinstance(msg, dict) else {}


def _read_next_chunk(
    fd: int, rbuf: bytearray, end: float, timeout_s: float, stderr_buf: deque[str]
) -> None:
    rem = end - time.monotonic()
    if rem <= 0:
        raise TimeoutError(f"JSON-RPC timeout after {timeout_s}s: {'; '.join(stderr_buf)}")
    if select.select([fd], [], [], rem)[0]:
        chunk = os.read(fd, 4096)
        if not chunk:
            raise RuntimeError(f"Peer closed stdout: {'; '.join(stderr_buf)}")
        rbuf.extend(chunk)


def read_jsonrpc_response(
    fd: int,
    rbuf: bytearray,
    expected_id: int,
    timeout_s: float,
    stderr_buf: deque[str],
    *,
    chunks: list[str] | None = None,
    on_agent_request: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Read JSON-RPC response matching expected_id (no 'method'), collecting ACP text chunks."""
    end = time.monotonic() + timeout_s
    while True:
        msg = _pop_jsonrpc_message(rbuf)
        if msg is None:
            _read_next_chunk(fd, rbuf, end, timeout_s, stderr_buf)
            continue
        if not msg:
            continue
        if "method" in msg:
            _handle_rpc_notification(msg, chunks, on_agent_request)
            continue
        if msg.get("id") != expected_id:
            continue
        if "error" in msg:
            raise RuntimeError(f"JSON-RPC error: {msg['error']}")
        return dict(msg.get("result") or {})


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
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            **{k: os.environ[k] for k in self.spec.env_allowlist if k in os.environ},
        }
        self._stderr_buf.clear()
        self._rbuf.clear()
        self._proc = subprocess.Popen(
            list(self.spec.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            cwd=self.spec.cwd,
            env=env,
        )
        threading.Thread(
            target=drain_stderr, args=(self._proc.stderr, self._stderr_buf), daemon=True
        ).start()
        try:
            self._rpc(
                "initialize",
                {"protocolVersion": "2024-11-05", "clientInfo": {"name": "sov-expert"}},
            )
        except Exception:
            self.close()
            raise
        return self._proc

    def _reject_server_req(self, req: dict[str, Any]) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(
                (jsonrpc_err(req.get("id"), -32601, "Unsupported server request") + "\n").encode()
            )
            self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._req_id += 1
        return send_and_read_rpc(
            self._proc,
            self._req_id,
            method,
            params,
            self._rbuf,
            self.timeout_s,
            self._stderr_buf,
            on_agent_request=self._reject_server_req,
        )

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        return self._rpc("tools/call", {"name": name, "arguments": arguments})

    def close(self) -> None:
        proc, self._proc = self._proc, None
        close_subprocess(proc)
