"""CLI-first interface for sov-expert with --json output on every command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sov_expert.acp import LocalAcpAgent, run_session_turn, switch_session_lane
from sov_expert.config import load_router_config
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.state import StateStore

EXIT_CONFIRM_REQUIRED = 3


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sov-expert", description="SOV Expert Kit CLI")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    p.add_argument("--state", default=".sov-expert-state.db", help="Separated SQLite state path")
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("pack", help="Validate or inspect an Expert Pack")
    pk_sub = pk.add_subparsers(dest="pack_cmd", required=True)
    for name in ("validate", "show"):
        pk_sub.add_parser(name).add_argument("pack_dir")

    ap = sub.add_parser("approvals", help="Manage confirmation tickets")
    ap_sub = ap.add_subparsers(dest="ap_cmd", required=True)
    ap_sub.add_parser("list").add_argument(
        "--status", choices=["pending", "approved", "denied", "consumed"]
    )
    for act in ("approve", "deny"):
        sp = ap_sub.add_parser(act)
        sp.add_argument("ticket_id")
        sp.add_argument("--by", required=True)
        sp.add_argument("--note", default="")

    mem = sub.add_parser("memory", help="Search, add, or export expert memory")
    mem_sub = mem.add_subparsers(dest="mem_cmd", required=True)
    m_add = mem_sub.add_parser("add")
    for fl in ("--expert", "--key", "--content"):
        m_add.add_argument(fl, required=True)
    m_add.add_argument("--tags", default="")
    m_s = mem_sub.add_parser("search")
    m_s.add_argument("--expert", required=True)
    m_s.add_argument("--query", default="")
    m_s.add_argument("--limit", type=int, default=10)
    m_e = mem_sub.add_parser("export")
    m_e.add_argument("--expert", required=True)
    m_e.add_argument("--out", required=True)

    au = sub.add_parser("audit", help="Inspect private-data & tool audit log")
    au.add_subparsers(dest="au_cmd", required=True).add_parser("tail").add_argument(
        "--limit", type=int, default=30
    )

    se = sub.add_parser("session", help="Create sessions and switch lanes")
    se_sub = se.add_subparsers(dest="se_cmd", required=True)
    se_new = se_sub.add_parser("create")
    se_new.add_argument("--pack", required=True)
    se_new.add_argument("--lane", default="fast-local")
    se_new.add_argument("--config")
    se_sw = se_sub.add_parser("switch-lane")
    se_sw.add_argument("--session", required=True)
    se_sw.add_argument("--lane", required=True)
    se_sw.add_argument("--pack")
    se_sw.add_argument("--config")
    se_sw.add_argument("--handshake", action="store_true")

    tl = sub.add_parser("tool", help="Invoke a declared tool through the MCP Policy Gateway")
    tl_call = tl.add_subparsers(dest="tl_cmd", required=True).add_parser("call")
    tl_call.add_argument("--pack", required=True)
    tl_call.add_argument("--session", required=True)
    tl_call.add_argument("--lane", default="cli")
    tl_call.add_argument("--name", required=True)
    tl_call.add_argument("--args", default="{}")
    tl_call.add_argument("--ticket")

    ch = sub.add_parser("chat", help="Send one turn through the active ACP lane")
    ch.add_argument("--pack", required=True)
    ch.add_argument("--session", required=True)
    ch.add_argument("--message", required=True)
    ch.add_argument("--config")
    ch.add_argument("--ticket")

    gw = sub.add_parser("gateway", help="Run MCP Policy Gateway over stdio")
    gw_s = gw.add_subparsers(dest="gw_cmd", required=True).add_parser("serve")
    gw_s.add_argument("--pack", required=True)
    gw_s.add_argument("--session", required=True)
    gw_s.add_argument("--lane", default="acp-client")

    acp = sub.add_parser("acp", help="Run local ACP stdio server")
    acp_s = acp.add_subparsers(dest="acp_cmd", required=True).add_parser("serve-local")
    acp_s.add_argument("--pack", required=True)
    acp_s.add_argument("--config")
    return p


def _run(args: argparse.Namespace) -> int:
    as_json: bool = args.as_json
    if args.cmd == "pack":
        pack = load_pack(args.pack_dir)
        data: dict[str, Any] = {
            "ok": True, "expert_id": pack.expert_id, "pack_sha256": pack.pack_sha256,
            "index_bytes": pack.index_bytes, "max_index_bytes": pack.policy.max_index_bytes,
            "skills": sorted(pack.skills), "tools": sorted(pack.tools),
        }
        if args.pack_cmd == "show":
            data["index_text"] = pack.index_text
        _emit(data, as_json)
        return 0

    if args.cmd == "approvals":
        with StateStore(args.state) as st:
            if args.ap_cmd == "list":
                _emit({"tickets": st.list_confirmations(args.status)}, as_json)
            else:
                dec = "approved" if args.ap_cmd == "approve" else "denied"
                t = st.resolve_confirmation(args.ticket_id, dec, resolved_by=args.by, note=args.note)
                _emit({"ok": True, "ticket": t}, as_json)
        return 0

    if args.cmd == "memory":
        with StateStore(args.state) as st:
            if args.mem_cmd == "add":
                rec = st.add_memory(args.expert, args.key, args.content, args.tags)
                _emit({"ok": True, "memory": rec}, as_json)
            elif args.mem_cmd == "search":
                _emit({"items": st.search_memory(args.expert, args.query, args.limit)}, as_json)
            else:
                md = st.export_memories_markdown(args.expert)
                Path(args.out).write_text(md, encoding="utf-8")
                _emit({"ok": True, "exported": args.out, "bytes": len(md.encode("utf-8"))}, as_json)
        return 0

    if args.cmd == "audit":
        with StateStore(args.state) as st:
            _emit({"entries": st.tail_audit(args.limit)}, as_json)
        return 0

    if args.cmd == "session":
        router = load_router_config(args.config)
        if args.se_cmd == "create":
            pack = load_pack(args.pack)
            resolved = router.resolve(args.lane)
            with StateStore(args.state, pack_root=pack.root) as st:
                sess = st.create_session(pack.expert_id, resolved.lane_id, pack_sha256=pack.pack_sha256)
                _emit({"ok": True, "session": sess}, as_json)
        else:
            pack = load_pack(args.pack) if args.pack else None
            with StateStore(args.state, pack_root=pack.root if pack else None) as st:
                gw = PolicyGateway(pack, st) if pack else None
                try:
                    res = switch_session_lane(
                        st, router, args.session, args.lane, pack=pack, gateway=gw, handshake=args.handshake
                    )
                finally:
                    if gw is not None:
                        gw.close()
                _emit({"ok": True, **res}, as_json)
        return 0

    if args.cmd == "tool":
        pack = load_pack(args.pack)
        with StateStore(args.state, pack_root=pack.root) as st:
            gw = PolicyGateway(pack, st)
            try:
                res = gw.call_tool(
                    args.name, json.loads(args.args), session_id=args.session,
                    lane=args.lane, confirmation_ticket_id=args.ticket,
                )
            finally:
                gw.close()
        _emit(res, as_json)
        return 0 if res.get("ok") else (
            EXIT_CONFIRM_REQUIRED if res.get("status") == "REQUIRES_CONFIRMATION" else 1
        )

    if args.cmd == "chat":
        pack, router = load_pack(args.pack), load_router_config(args.config)
        with StateStore(args.state, pack_root=pack.root) as st:
            gw = PolicyGateway(pack, st)
            try:
                out = run_session_turn(
                    pack=pack, state=st, gateway=gw, router=router,
                    session_id=args.session, message=args.message, confirmation_ticket_id=args.ticket,
                )
            finally:
                gw.close()
        _emit(out, as_json)
        return EXIT_CONFIRM_REQUIRED if out.get("pending_confirmation") else 0

    if args.cmd == "gateway":
        pack = load_pack(args.pack)
        with StateStore(args.state, pack_root=pack.root) as st:
            st.get_session(args.session, expected_expert_id=pack.expert_id)
            gw = PolicyGateway(pack, st)
            try:
                gw.serve_mcp_stdio(session_id=args.session, lane=args.lane)
            finally:
                gw.close()
        return 0

    if args.cmd == "acp":
        pack, router = load_pack(args.pack), load_router_config(args.config)
        resolved = router.resolve("fast-local")
        if resolved.local is None:
            raise RuntimeError("fast-local tier must resolve to a local lane")
        with StateStore(args.state, pack_root=pack.root) as st:
            gw = PolicyGateway(pack, st)
            try:
                LocalAcpAgent(
                    pack=pack, state=st, gateway=gw, broker=resolved.local, lane_id=resolved.lane_id
                ).serve_stdio()
            finally:
                gw.close()
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except Exception as exc:  # noqa: BLE001
        if getattr(args, "as_json", False):
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
