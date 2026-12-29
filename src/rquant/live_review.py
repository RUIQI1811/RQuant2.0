"""Read the live strategy's daily reports, flag what needs a person, and explain the gap to the backtest.

A report is the block ``trading/ptrade/runtime/live_report.py`` mails (between RQREPORT-BEGIN and RQREPORT-END) or, when
the mail does not work, logs as ``live.report.<kind>.<n>/<m>=`` lines. Codes are PTrade's (``600000.SS``); the functions
that meet market data turn them into Qlib's (``SH600000``). See ``docs/live-review.md``.
"""

from __future__ import annotations

import base64
import json
import re
import zlib
from typing import Any

from rquant.errors import DataContractError

VERSION = 1
MAIL_BLOCK = re.compile(r"RQREPORT-BEGIN(.*?)RQREPORT-END", re.DOTALL)
LOG_PART = re.compile(r"live\.report\.(\w+)\.(\d+)/(\d+)=([A-Za-z0-9+/=]+)")
FILLED, CANCELLED, REJECTED = "8", "6", "9"  # PTrade order states
SNAPSHOT_GAP = 0.01  # largest accepted gap between a closing snapshot and the published daily bar
COMMISSION, MINIMUM_COMMISSION, STAMP_TAX = 0.0001, 5.0, 0.0005  # the account's rates (docs/PROJECT_STATUS.md)


def parse_reports(text: str) -> list[dict[str, Any]]:
    """Every report found in a mail body or a pasted PTrade log, in order."""
    blocks = [re.sub(r"[^A-Za-z0-9+/=]", "", re.sub(r"<[^>]*>", "", block)) for block in MAIL_BLOCK.findall(text)]
    parts: dict[int, str] = {}
    for _, number, total, part in LOG_PART.findall(text):
        if int(number) == 1:
            parts = {}
        parts[int(number)] = part
        if len(parts) == int(total):
            blocks.append("".join(parts[at] for at in sorted(parts)))
            parts = {}
    if parts:
        raise DataContractError(f"The log holds only {len(parts)} parts of a report")
    reports = []
    for block in blocks:
        try:
            report = json.loads(zlib.decompress(base64.b64decode(block, validate=True)))
        except (ValueError, zlib.error) as error:
            raise DataContractError(f"A report block is damaged: {error}") from error
        if report.get("version") != VERSION:
            raise DataContractError(f"Unknown report version {report.get('version')}")
        reports.append(report)
    return reports


def daily_issues(report: dict[str, Any]) -> list[tuple[str, str]]:
    """What is off in one report, as ("alert" | "note", text in Chinese). An alert needs the user; a note goes into the
    weekly summary."""
    if not report["trading"]:
        return []
    issues: list[tuple[str, str]] = []
    lines = [line.split(" ", 1) for line in report["lines"]]
    texts = [(moment, *line.split("=", 1)) for moment, line in lines]
    if report["dry_run"]:
        issues.append(("alert", "策略在只打印模式，没有真实下单"))
    if not report["self_check"]:
        last = [value for _, key, value in texts if key == "live.self_check"]
        issues.append(("alert", f"启动自检没有通过，策略不下单：{last[-1] if last else '还没有跑'}"))
    if not report["done"]:
        issues.append(("alert", "当天没有完成下单"))
    errors = [(moment, value) for moment, key, value in texts if key == "live.error"]
    if errors:
        # An error that a later planning time made good is only worth a note.
        recovered = report["done"] and _plan_ready(report)
        issues.append(("note" if recovered else "alert",
                       f"{len(errors)} 条报错，最后一条 {errors[-1][0]}：{errors[-1][1]}"))
    failed = [value for _, key, value in texts if key == "live.order_failed"]
    rejected = [code for code, _, _, status in report["statuses"] if status == REJECTED]
    if failed or rejected:
        issues.append(("alert", f"{len(failed) + len(rejected)} 笔委托被拒：{', '.join([*failed, *rejected])}"))
    if any(key == "live.done" and value == "orders sent after the open" for _, key, value in texts):
        issues.append(("note", "没赶上 09:21 竞价，开盘后才下单"))
    if report["kind"] == "daily":
        if not _plan_ready(report):
            issues.append(("alert", "收盘后没有做出下一个交易日的计划"))
        if report["close"] is None:
            issues.append(("note", "没有取到收盘时的账户数据"))
        else:
            missed = unfilled_orders(report)
            if missed:
                text = "、".join(f"{'买' if side != 'sell' else '卖'} {code} 差 {shares} 股"
                                for side, code, shares in missed)
                issues.append(("note", f"{len(missed)} 笔没有全部成交：{text}"))
    for _, key, value in texts:
        if key == "live.snapshot_check":
            gaps = {name: float(gap) for name, gap in re.findall(r"(\w+)=([0-9.e+-]+)", value)}
            wide = {name: gap for name, gap in gaps.items() if gap > SNAPSHOT_GAP}
            if wide:
                issues.append(("note", "收盘快照和正式日线对不上："
                               + "、".join(f"{k} {v:.1%}" for k, v in wide.items())))
        if key == "live.microcap_pool":
            pool, scored = (int(number) for number in re.findall(r"(\d+) (?:stocks|scored)", value)[:2])
            if pool < report["pool"] or scored < 0.95 * pool:
                issues.append(("alert", f"候选池不完整：{pool} 只，{scored} 只有分数，应为 {report['pool']} 只"))
    return issues


def _plan_ready(report: dict[str, Any]) -> bool:
    return report["plan"] is not None and report["plan"]["date"] == report["latest"]


def unfilled_orders(report: dict[str, Any]) -> list[tuple[str, str, int]]:
    """(side, code, missing shares) of the day's orders, from the order states."""
    filled: dict[str, int] = {}
    for code, _, shares, _ in report["statuses"]:
        filled[code] = filled.get(code, 0) + shares
    missing = []
    for side, code, shares, _ in report["orders"]:
        short = shares - min(shares, filled.get(code, 0))
        if short > 0:
            missing.append((side, code, short))
    return missing


def qlib_code(code: str) -> str:
    number, market = code.split(".")
    return ("SH" if market in ("SS", "SH") else "SZ") + number


def fee(value: float, sell: bool) -> float:
    if value <= 0:
        return 0.0
    return max(MINIMUM_COMMISSION, value * COMMISSION) + (value * STAMP_TAX if sell else 0.0)


def execution_gap(report: dict[str, Any], bars: Any) -> dict[str, float]:
    """The day's cost, in yuan, of dealing away from the open (``price``) and of orders that did not fill
    (``unfilled``), both negative when they cost money, and the estimated ``fees`` paid. ``bars`` holds the day's
    ``raw_open`` and ``raw_close`` by Qlib code. What an unfilled order does to later days is left to the holdings
    difference."""
    sides = {code: side for side, code, _, _ in report["orders"]}
    price = unfilled = fees = 0.0
    for code, shares, value in report["fills"]:
        sell = sides.get(code) == "sell"
        opened = float(bars.at[qlib_code(code), "raw_open"])
        price += (value - shares * opened) * (1 if sell else -1)
        fees += fee(value, sell)
    for side, code, shares in unfilled_orders(report):
        name = qlib_code(code)
        if name not in bars.index:
            continue  # suspended: the backtest could not deal either
        move = float(bars.at[name, "raw_close"] - bars.at[name, "raw_open"]) * shares
        if move == move:
            unfilled += move if side == "sell" else -move
    return {"price": price, "unfilled": unfilled, "fees": fees}
