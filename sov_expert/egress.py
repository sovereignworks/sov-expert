"""Host-side HTTPS CONNECT egress allowlist proxy for --unshare-net bwrap sandboxes."""

from __future__ import annotations

import contextlib
import ipaddress
import socket
import threading
from collections.abc import Callable
from pathlib import Path

from sov_expert.rpc import UnixSocketServer

ResolveFn = Callable[[str, int], list[str]]
DialFn = Callable[[str, int, float], socket.socket]


def is_public_ip(ip_str: str) -> bool:
    """Return True only for globally routable unicast IPs (blocks loopback, LAN, link-local)."""
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(addr.is_global) and not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _default_resolve(host: str, port: int) -> list[str]:
    return list(
        dict.fromkeys(str(i[4][0]) for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
    )


def _pump(src: socket.socket, dst: socket.socket) -> None:
    try:
        while chunk := src.recv(16384):
            dst.sendall(chunk)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            dst.shutdown(socket.SHUT_WR)


class EgressAllowlistProxy:
    """Unix-socket HTTPS CONNECT proxy enforcing exact host allowlist + public-IP-only dialing."""

    def __init__(
        self,
        sock_path: Path,
        allowed_hosts: tuple[str, ...],
        *,
        allowed_ports: tuple[int, ...] = (443,),
        timeout_s: float = 15.0,
        resolve_fn: ResolveFn | None = None,
        dial_fn: DialFn | None = None,
    ) -> None:
        self.allowed_hosts = frozenset(h.strip().lower() for h in allowed_hosts if h.strip())
        self.allowed_ports, self.timeout_s = frozenset(allowed_ports), timeout_s
        self._resolve = resolve_fn or _default_resolve
        self._dial = dial_fn or (
            lambda ip, port, to: socket.create_connection((ip, port), timeout=to)
        )
        self._srv = UnixSocketServer(sock_path, self._handle)

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(self.timeout_s)
            head = bytearray()
            while b"\r\n\r\n" not in head and len(head) < 8192:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                head.extend(chunk)
            sep = head.find(b"\r\n\r\n")
            if sep == -1:
                conn.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                return
            req_line = bytes(head[:sep]).decode("latin-1", errors="replace").split("\r\n", 1)[0]
            parts = req_line.split()
            if len(parts) != 3 or parts[0].upper() != "CONNECT" or ":" not in parts[1]:
                conn.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                return
            host_raw, port_raw = parts[1].rsplit(":", 1)
            try:
                host = host_raw.strip("[]").lower()
                port = int(port_raw)
            except ValueError:
                conn.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                return
            if host not in self.allowed_hosts or port not in self.allowed_ports:
                conn.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                return
            try:
                ips = self._resolve(host, port)
                public_ips = [ip for ip in ips if is_public_ip(ip)]
            except OSError:
                conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                return
            if not public_ips or len(public_ips) != len(ips):
                conn.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                return
            try:
                upstream = self._dial(public_ips[0], port, self.timeout_s)
            except OSError:
                conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                return
            with upstream:
                conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                extra = bytes(head[sep + 4 :])
                if extra:
                    upstream.sendall(extra)
                conn.settimeout(None)
                upstream.settimeout(None)
                t = threading.Thread(target=_pump, args=(conn, upstream), daemon=True)
                t.start()
                _pump(upstream, conn)
                t.join(timeout=2)

    def close(self) -> None:
        self._srv.close()
