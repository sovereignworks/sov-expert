"""CLI-first interface for sov-expert with --json output on every command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sov_expert.acp import LocalAcpAgent, switch_session_lane
from sov_expert.config import load_router_config
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.state import StateStore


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

    # pack
    pk = sub.add_parser("pack", help="Validate or inspect an Expert Pack")
    pk_sub = pk.add_subparsers(dest="pack_cmd", required=True)
    for name in ("validate", "show"):
        sp = pk_sub.add_parser(name)
        sp.add_argument("pack_dir")

    # approvals
    ap = sub.add_parser("approvals", help="Manage confirmation tickets")
    ap_sub = ap.add_subparsers(dest="ap_cmd", required=True)
    ap_list = ap_sub.add_parser("list")
    ap_list.add_argument("--status", choices=["pending", "approved", "denied", "consumed"])
    for act in ("approve", "deny"):
        sp = ap_sub.add_parser(act)
        sp.add_argument("ticket_id")
        sp.add_argument("--by", required=True)
        sp.add_argument("--note", default="")

    # memory
    mem = sub.add_parser("memory", help="Search, add, or export expert memory")
    mem_sub = mem.add_subparsers(dest="mem_cmd", required=True)
    m_add = mem_sub.add_parser("add")
    m_add.add_argument("--expert", required=True)
    m_add.add_argument("--key", required=True)
    m_add.add_argument("--content", required=True)
    m_add.add_argument("--tags", default="")
    m_search = mem_sub.add_parser("search")
    m_search.add_argument("--expert", required=True)
    m_search.add_argument("--query", default="")
    m_search.add_argument("--limit", type=int, default=10)
    m_exp = mem_sub.add_parser("export")
    m_exp.add_argument("--expert", required=True)
    m_exp.add_argument("--out", required=True)

    # audit
    au = sub.add_parser("audit", help="Inspect private-data & tool audit log")
    au_sub = au.add_subparsers(dest="au_cmd", required=True)
    au_tail = au_sub.add_parser("tail")
    au_tail.add_argument("--limit", type=int, default=30)

    # session
    se = sub.add_parser("session", help="Create sessions and switch lanes")
    se_sub = se.add_subparsers(dest="se_cmd", required=True)
    se_new = se_sub.add_parser("create")
    se_new.add_argument("--pack", required=True)
    se_new.add_argument("--lane", default="fast-local")
    se_new.add_argument("--config")
    se_sw = se_sub.add_parser("switch-lane")
    se_sw.add_argument("--session", required=True)
    se_sw.add_argument("--lane", required=True)
    se_sw.add_argument("--config")

    # tool (direct deterministic gateway invocation)
    tl = sub.add_parser("tool", help="Invoke a declared tool through the MCP Policy Gateway")
    tl_sub = tl.add_subparsers(dest="tl_cmd", required=True)
    tl_call = tl_sub.add_parser("call")
    tl_call.add_argument("--pack", required=True)
    tl_call.add_argument("--session", required=True)
    tl_call.add_argument("--lane", default="cli")
    tl_call.add_argument("--name", required=True)
    tl_call.add_argument("--args", default="{}")
    tl_call.add_argument("--ticket")

    # chat
    ch = sub.add_parser("chat", help="Send one turn through the local ACP adapter")
    ch.add_argument("--pack", required=True)
    ch.add_argument("--session", required=True)
    ch.add_argument("--message", required=True)
    ch.add_argument("--config")
    ch.add_argument("--ticket")

    # gateway serve / acp serve-local
    gw = sub.add_parser("gateway", help="Run MCP Policy Gateway over stdio")
    gw_sub = gw.add_subparsers(dest="gw_cmd", required=True)
    gw_s = gw_sub.add_parser("serve")
    gw_s.add_argument("--pack", required=True)
    gw_s.add_argument("--session", required=True)
    gw_s.add_argument("--lane", default="acp-client")

    acp = sub.add_parser("acp", help="Run local ACP stdio server")
    acp_sub = acp.add_subparsers(dest="acp_cmd", required=True)
    acp_s = acp_sub.add_parser("serve-local")
    acp_s.add_argument("--pack", required=True)
    acp_s.add_argument("--config")
    return p


def _run(args: argparse.Namespace) -> int:
    as_json: bool = args.as_json
    if args.cmd == "pack":
        pack = load_pack(args.pack_dir)
        data: dict[str, Any] = {
            "ok": True,
            "expert_id": pack.expert_id,
            "pack_sha256": pack.pack_sha256,
            "index_bytes": pack.index_bytes,
            "max_index_bytes": pack.policy.max_index_bytes,
            "skills": sorted(pack.skills.keys()),
            "tools": sorted(pack.tools.keys()),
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
                decision = "approved" if args.ap_cmd == "approve" else "denied"
                t = st.resolve_confirmation(
                    args.ticket_id, decision, resolved_by=args.by, note=args.note
                )
                _emit({"ok": True, "ticket": t}, as_json)
        return 0

    if args.cmd == "memory":
        with StateStore(args.state) as st:
            if args.mem_cmd == "add":
                rec = st.add_memory(args.expert, args.key, args.content, args.tags)
                _emit({"ok": True, "memory": rec}, as_json)
            elif args.mem_cmd == "search":
                items = st.search_memory(args.expert, args.query, args.limit)
                _emit({"items": items}, as_json)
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
                sess = st.create_session(pack.expert_id, resolved.lane_id)
                _emit({"ok": True, "session": sess}, as_json)
        else:
            with StateStore(args.state) as st:
                res = switch_session_lane(st, router, args.session, args.lane)
                _emit({"ok": True, **res}, as_json)
        return 0

    if args.cmd == "tool":
        pack = load_pack(args.pack)
        with StateStore(args.state, pack_root=pack.root) as st:
            gw = PolicyGateway(pack, st)
            try:
                res = gw.call_tool(
                    args.name,
                    json.loads(args.args),
                    session_id=args.session,
                    lane=args.lane,
                    confirmation_ticket_id=args.ticket,
                )
            finally:
                gw.close()
        _emit(res, as_json)
        return 0 if res.get("ok") else 2

    if args.cmd == "chat":
        pack = load_pack(args.pack)
        router = load_router_config(args.config)
        with StateStore(args.state, pack_root=pack.root) as st:
            sess = st.get_session(args.session)
            resolved = router.resolve(sess["active_lane"])
            if resolved.kind != "local" or resolved.local is None:
                raise RuntimeError("Direct CLI chat supports local lanes; use ACP host for subscriptions")
            gw = PolicyGateway(pack, st)
            try:
                agent = LocalAcpAgent(
                    pack=pack, state=st, gateway=gw, broker=resolved.local, lane_id=resolved.lane_id
                )
                out = agent.run_turn(
                    session_id=args.session,
                    message=args.message,
                    confirmation_ticket_id=args.ticket,
                )
            finally:
                gw.close()
        _emit(out, as_json)
        return 0

    if args.cmd == "gateway":
        pack = load_pack(args.pack)
        with StateStore(args.state, pack_root=pack.root) as st:
            gw = PolicyGateway(pack, st)
            try:
                gw.serve_mcp_stdio(session_id=args.session, lane=args.lane)
            finally:
                gw.close()
        return 0

    if args.cmd == "acp":
        pack = load_pack(args.pack)
        router = load_router_config(args.config)
        resolved = router.resolve("fast-local")
        assert resolved.local is not None
        with StateStore(args.state, pack_root=pack.root) as st:
            gw = PolicyGateway(pack, st)
            try:
                agent = LocalAcpAgent(
                    pack=pack, state=st, gateway=gw, broker=resolved.local, lane_id=resolved.lane_id
                )
                agent.serve_stdio()
            finally:
                gw.close()
        return 0

    return 2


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
