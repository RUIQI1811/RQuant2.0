from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

HAS_PANDAS = all(importlib.util.find_spec(name) is not None for name in ("pandas", "pyarrow"))


class FakeTushare:
    """Answers moneyflow, margin_detail and top_list by trade_date with offset/limit pages, and counts the calls."""

    def __init__(self, pd, codes: list[str], unpublished: str | None = None) -> None:
        self.pd = pd
        self.codes = codes
        self.unpublished = unpublished
        self.calls: list[tuple[str, dict]] = []

    def _page(self, frame, offset: int, limit: int):
        return frame.iloc[offset : offset + limit].reset_index(drop=True)

    def moneyflow(self, trade_date: str, offset: int, limit: int):
        self.calls.append(("moneyflow", {"trade_date": trade_date, "offset": offset}))
        if trade_date == self.unpublished:
            return self.pd.DataFrame()
        day = int(trade_date[-2:])
        frame = self.pd.DataFrame(
            {
                "ts_code": self.codes,
                "trade_date": trade_date,
                "buy_elg_amount": [day * 10.0 + number for number in range(len(self.codes))],
                "net_mf_amount": [day * 1.0] * len(self.codes),
            }
        )
        return self._page(frame, offset, limit)

    def margin_detail(self, trade_date: str, offset: int, limit: int):
        self.calls.append(("margin_detail", {"trade_date": trade_date, "offset": offset}))
        frame = self.pd.DataFrame(
            {"trade_date": trade_date, "ts_code": self.codes[:1], "name": "x", "rzye": [float(trade_date[-2:])]}
        )
        return self._page(frame, offset, limit)

    def top_list(self, trade_date: str, offset: int, limit: int):
        self.calls.append(("top_list", {"trade_date": trade_date, "offset": offset}))
        if trade_date != "20200106":
            return self.pd.DataFrame()
        frame = self.pd.DataFrame(
            {
                "trade_date": trade_date,
                "ts_code": [self.codes[0], self.codes[0]],
                "name": "x",
                "close": 10.0,
                "l_buy": [100.0, 300.0],
                "l_sell": [50.0, 50.0],
                "l_amount": [150.0, 350.0],
                "net_amount": [50.0, 250.0],
                "net_rate": [1.0, 3.0],
                "amount_rate": [2.0, 4.0],
                "reason": ["a", "b"],
            }
        )
        return self._page(frame, offset, limit)


def sync_fake(raw: Path, days: list[date], codes: list[str], **kwargs):
    import pandas as pd

    from rquant.data.alt_daily import sync_alt_daily
    from rquant.data.collector import TushareCollector

    client = FakeTushare(pd, codes, **kwargs)
    collector = TushareCollector(raw, client=client, retries=1, base_backoff=0)
    manifest = sync_alt_daily(collector, ["moneyflow", "margin_detail", "top_list"], days, workers=2)
    return client, manifest


@unittest.skipUnless(HAS_PANDAS, "pandas is required")
class AltDailyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.raw = Path(self.temporary.name) / "raw"
        self.days = [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6), date(2020, 1, 7)]

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_sync_pages_full_days_and_reuses_cached_partitions(self) -> None:
        from rquant.data import alt_daily

        codes = [f"60{number:04d}.SH" for number in range(7)]
        original = alt_daily.PAGE_ROWS
        alt_daily.PAGE_ROWS = 3
        try:
            client, manifest = sync_fake(self.raw, self.days, codes)
            moneyflow_calls = [call for call in client.calls if call[0] == "moneyflow"]
            # Seven stocks in pages of three: 3 + 3 + 1 rows per day.
            self.assertEqual(12, len(moneyflow_calls))
            self.assertEqual(28, manifest["endpoints"]["moneyflow"]["rows"])
            self.assertEqual(4, manifest["endpoints"]["top_list"]["days"])
            self.assertEqual(2, manifest["endpoints"]["top_list"]["rows"])
            again, _ = sync_fake(self.raw, self.days, codes)
            self.assertEqual([], again.calls)
        finally:
            alt_daily.PAGE_ROWS = original
        stored = json.loads((self.raw / alt_daily.ALT_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual("complete", stored["status"])
        self.assertTrue(stored["fingerprint"])

    def test_unpublished_day_is_an_error(self) -> None:
        from rquant.errors import DataContractError

        with self.assertRaises(DataContractError):
            sync_fake(self.raw, self.days, ["600000.SH"], unpublished="20200107")

    def test_load_shifts_margin_to_the_next_day_and_keeps_one_listing_row(self) -> None:
        import pandas as pd

        from rquant.data.alt_daily import load_alt_daily

        sync_fake(self.raw, self.days, ["600000.SH", "000001.SZ", "300001.SZ"])
        members = ["SH600000", "SZ000001"]
        start, end = date(2020, 1, 1), date(2020, 1, 7)

        flow = load_alt_daily(self.raw, "moneyflow", members, start, end, self.days)
        self.assertEqual(["$buy_elg_amount", "$net_mf_amount"], list(flow.columns))
        self.assertEqual(["SH600000", "SZ000001"], sorted(flow.index.get_level_values("instrument").unique()))
        self.assertEqual(21.0, float(flow.loc[(pd.Timestamp("2020-01-02"), "SZ000001"), "$buy_elg_amount"]))
        self.assertEqual("float32", str(flow.dtypes.iloc[0]))

        margin = load_alt_daily(self.raw, "margin_detail", members, start, end, self.days)
        # 2020-01-02's balance becomes known on 2020-01-03; the last day's is not known before the end.
        self.assertEqual(
            [pd.Timestamp(day) for day in ("2020-01-03", "2020-01-06", "2020-01-07")],
            list(margin.index.get_level_values("datetime")),
        )
        self.assertEqual(2.0, float(margin["$rzye"].iloc[0]))

        listing = load_alt_daily(self.raw, "top_list", members, start, end, self.days)
        self.assertEqual(1, len(listing))
        row = listing.iloc[0]
        self.assertEqual(2.0, float(row["$lhb_entries"]))
        self.assertEqual(200.0, float(row["$lhb_buy"]))
        self.assertEqual(150.0, float(row["$lhb_net_amount"]))
        self.assertNotIn("$close", listing.columns)


if __name__ == "__main__":
    unittest.main()
