"""CLI-first interface for sov-expert supporting multi-pack Mega-Apps and work-product scoping."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sov_expert.acp import LocalAcpAgent, run_session_turn, switch_session_lane
from sov_expert.check_pack import check_pack
from sov_expert.config import load_router_config
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import compose_packs
from sov_expert.state import StateStore

EXIT_CONFIRM_REQUIRED = 3


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


def _add_opts(sp: argparse.ArgumentParser, *opts: tuple[Any, ...]) -> None:
    for o in opts:
        sp.add_argument(*o[:-1], **o[-1])


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sov-expert", description="SOV Expert Kit CLI")
    _add_opts(
        p,
        ("--json", {"dest": "as_json", "action": "store_true"}),
        ("--state", {"default": ".sov-expert-state.db"}),
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pack").add_subparsers(dest="pack_cmd", required=True)
    for n in ("validate", "show"):
        pk.add_parser(n).add_argument("pack_dirs", nargs="+")
    sub.add_parser("check-pack").add_argument("pack_dir")
    ap = sub.add_parser("approvals").add_subparsers(dest="ap_cmd", required=True)
    ap.add_parser("list").add_argument(
        "--status", choices=["pending", "approved", "denied", "consumed"]
    )
    for act in ("approve", "deny"):
        _add_opts(
            ap.add_parser(act),
            ("ticket_id", {}),
            ("--by", {"required": True}),
            ("--note", {"default": ""}),
        )
    mem = sub.add_parser("memory").add_subparsers(dest="mem_cmd", required=True)
    _add_opts(
        mem.add_parser("add"),
        ("--expert", {"required": True}),
        ("--key", {"required": True}),
        ("--content", {"required": True}),
        ("--tags", {"default": ""}),
        ("--scope", {"default": ""}),
    )
    _add_opts(
        mem.add_parser("search"),
        ("--expert", {"required": True}),
        ("--query", {"default": ""}),
        ("--scope", {"default": ""}),
        ("--limit", {"type": int, "default": 10}),
    )
    _add_opts(
        mem.add_parser("export"),
        ("--expert", {"required": True}),
        ("--scope", {}),
        ("--out", {"required": True}),
    )
    au = sub.add_parser("audit").add_subparsers(dest="au_cmd", required=True)
    au.add_parser("tail").add_argument("--limit", type=int, default=30)
    se = sub.add_parser("session").add_subparsers(dest="se_cmd", required=True)
    _add_opts(
        se.add_parser("create"),
        ("--pack", {"action": "append", "required": True}),
        ("--scope", {"default": ""}),
        ("--lane", {"default": "fast-local"}),
        ("--config", {}),
    )
    _add_opts(
        se.add_parser("switch-lane"),
        ("--session", {"required": True}),
        ("--lane", {"required": True}),
        ("--pack", {"action": "append"}),
        ("--config", {}),
        ("--handshake", {"action": "store_true"}),
    )
    _add_opts(
        sub.add_parser("tool").add_subparsers(dest="tl_cmd", required=True).add_parser("call"),
        ("--pack", {"action": "append", "required": True}),
        ("--session", {"required": True}),
        ("--name", {"required": True}),
        ("--lane", {"default": "cli"}),
        ("--args", {"default": "{}"}),
        ("--ticket", {}),
    )
    _add_opts(
        sub.add_parser("chat"),
        ("--pack", {"action": "append", "required": True}),
        ("--session", {"required": True}),
        ("--message", {"required": True}),
        ("--config", {}),
        ("--ticket", {}),
    )
    _add_opts(
        sub.add_parser("gateway").add_subparsers(dest="gw_cmd", required=True).add_parser("serve"),
        ("--pack", {"action": "append", "required": True}),
        ("--session", {"required": True}),
        ("--lane", {"default": "acp-client"}),
    )
    _add_opts(
        sub.add_parser("acp")
        .add_subparsers(dest="acp_cmd", required=True)
        .add_parser("serve-local"),
        ("--pack", {"action": "append", "required": True}),
        ("--config", {}),
    )
    return p


def _run_pack(args: argparse.Namespace) -> int:
    pack = compose_packs(args.pack_dirs)
    payload: dict[str, Any] = {
        "ok": True,
        "expert_id": pack.expert_id,
        "pack_sha256": pack.pack_sha256,
        "index_bytes": pack.index_bytes,
        "max_index_bytes": pack.policy.max_index_bytes,
        "skills": sorted(pack.skills),
        "tools": sorted(pack.tools),
    }
    if args.pack_cmd == "show":
        payload["index_text"] = pack.index_text
    _emit(payload, args.as_json)
    return 0


def _run_approvals(args: argparse.Namespace) -> int:
    with StateStore(args.state) as st:
        if args.ap_cmd == "list":
            _emit({"tickets": st.list_confirmations(args.status)}, args.as_json)
        else:
            decision = "approved" if args.ap_cmd == "approve" else "denied"
            ticket = st.resolve_confirmation(
                args.ticket_id, decision, resolved_by=args.by, note=args.note
            )
            _emit({"ok": True, "ticket": ticket}, args.as_json)
    return 0


def _run_memory(args: argparse.Namespace) -> int:
    with StateStore(args.state) as st:
        if args.mem_cmd == "add":
            rec = st.add_memory(args.expert, args.key, args.content, args.tags, scope=args.scope)
            _emit({"ok": True, "memory": rec}, args.as_json)
        elif args.mem_cmd == "search":
            items = st.search_memory(args.expert, args.query, args.limit, scope=args.scope)
            _emit({"items": items}, args.as_json)
        else:
            md = st.export_memories_markdown(args.expert, scope=args.scope)
            Path(args.out).write_text(md, encoding="utf-8")
            _emit(
                {"ok": True, "exported": args.out, "bytes": len(md.encode("utf-8"))}, args.as_json
            )
    return 0


def _run_session(args: argparse.Namespace) -> int:
    router = load_router_config(args.config)
    pack = compose_packs(args.pack) if getattr(args, "pack", None) else None
    with StateStore(args.state, pack_roots=pack.all_roots() if pack else ()) as st:
        if args.se_cmd == "create":
            assert pack is not None
            resolved = router.resolve(args.lane)
            sess = st.create_session(
                pack.expert_id, resolved.lane_id, pack_sha256=pack.pack_sha256, scope=args.scope
            )
            _emit({"ok": True, "session": sess}, args.as_json)
            return 0
        gw = PolicyGateway(pack, st) if pack else None
        try:
            res = switch_session_lane(
                st,
                router,
                args.session,
                args.lane,
                pack=pack,
                gateway=gw,
                handshake=args.handshake,
            )
        finally:
            if gw is not None:
                gw.close()
        _emit({"ok": True, **res}, args.as_json)
    return 0


def _run_with_gateway(args: argparse.Namespace) -> int:
    pack = compose_packs(args.pack)
    with StateStore(args.state, pack_roots=pack.all_roots()) as st:
        gw = PolicyGateway(pack, st)
        try:
            if args.cmd == "tool":
                res = gw.call_tool(
                    args.name,
                    json.loads(args.args),
                    session_id=args.session,
                    lane=args.lane,
                    confirmation_ticket_id=args.ticket,
                )
                _emit(res, args.as_json)
                if res.get("ok"):
                    return 0
                return EXIT_CONFIRM_REQUIRED if res.get("status") == "REQUIRES_CONFIRMATION" else 1
            if args.cmd == "chat":
                out = run_session_turn(
                    pack=pack,
                    state=st,
                    gateway=gw,
                    router=load_router_config(args.config),
                    session_id=args.session,
                    message=args.message,
                    confirmation_ticket_id=args.ticket,
                )
                _emit(out, args.as_json)
                return EXIT_CONFIRM_REQUIRED if out.get("pending_confirmation") else 0
            if args.cmd == "gateway":
                st.get_session(args.session, expected_expert_id=pack.expert_id)
                gw.serve_mcp_stdio(session_id=args.session, lane=args.lane)
                return 0
            resolved = load_router_config(args.config).resolve("fast-local")
            if resolved.local is None:
                raise RuntimeError("fast-local tier must resolve to a local lane")
            LocalAcpAgent(
                pack=pack, state=st, gateway=gw, broker=resolved.local, lane_id=resolved.lane_id
            ).serve_stdio()
            return 0
        finally:
            gw.close()


def _run(args: argparse.Namespace) -> int:
    if args.cmd == "check-pack":
        res = check_pack(args.pack_dir)
        _emit(res, args.as_json)
        return 0 if res["ok"] else 1
    if args.cmd == "pack":
        return _run_pack(args)
    if args.cmd == "approvals":
        return _run_approvals(args)
    if args.cmd == "memory":
        return _run_memory(args)
    if args.cmd == "audit":
        with StateStore(args.state) as st:
            _emit({"entries": st.tail_audit(args.limit)}, args.as_json)
        return 0
    if args.cmd == "session":
        return _run_session(args)
    return _run_with_gateway(args)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _run(args)
    except Exception as exc:  # noqa: BLE001
        as_json = bool(getattr(args, "as_json", False))
        print(
            json.dumps({"ok": False, "error": str(exc)}) if as_json else f"ERROR: {exc}",
            file=sys.stdout if as_json else sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
