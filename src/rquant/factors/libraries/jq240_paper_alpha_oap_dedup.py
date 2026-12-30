"""jq240_paper_alpha_oap_dedup: jq240, paper_alpha and the oap columns that repeat no older column and not each other.

Requested on 2026-12-30: the first test of oap (``jq240_oap``) had added all 142 columns without removing repeats. An
oap column is left out when the absolute value of its mean daily cross-sectional rank correlation reaches 0.70 with a
jq240 or paper_alpha column, or with an oap column that is kept and has more values (``main`` members, every fifth
trading day of 2015 to 2021, stocks where both columns have a value;
``scripts/factor_selection/dedup_new_columns.py``). The rule looks at correlations only, never at returns. The set
copies the published columns of the three stores of the same universe; compare it with ``jq240_paper_alpha``.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.oap import OAPLibrary
from rquant.factors.libraries.paper_alpha import PaperAlphaLibrary

# Source name of an oap column: the column it repeats most closely (jq240's or a kept oap one) and their correlation.
REPEATED: dict[str, tuple[str, float]] = {
    "Size": ("market_cap", 1.00),
    "Price": ("price_no_fq", 1.00),
    "STreversal": ("ROC20", 0.95),
    "Mom6m": ("ROC120", 0.80),
    "Mom12m": ("momentum", 0.85),
    "Mom12mOffSeason": ("Price1Y", 0.82),
    "MaxRet": ("Variance20", 0.81),
    "ReturnSkew": ("Skewness20", 0.96),
    "IdioVol3F": ("Variance20", 0.86),
    "RealizedVol": ("Variance20", 0.99),
    "IdioVolAHT": ("Variance120", 0.83),
    "PriceDelayTstat": ("PriceDelaySlope", 1.00),
    "High52": ("fifty_two_week_close_rank", 0.82),
    "FirmAgeMom": ("ROC120", 0.80),
    "MomRev": ("LRreversal", -0.99),
    "MomVol": ("ROC120", 0.82),
    "DolVol": ("money_flow_20", 0.86),
    "Illiquidity": ("circulating_market_cap", -0.77),
    "ShareVol": ("VOL60", 0.96),
    "std_turn": ("VOL240", 0.72),
    "VolSD": ("VEMA26", 0.78),
    "VolMkt": ("VOL240", 0.77),
    "zerotrade1M": ("VOL20", -0.90),
    "zerotrade12M": ("zerotrade6M", 0.77),
    "AM": ("book_to_price_ratio", 0.84),
    "BM": ("book_to_price_ratio", 0.88),
    "BMdec": ("book_to_price_ratio", 0.93),
    "BookLeverage": ("debt_to_equity_ratio", 0.99),
    "Leverage": ("leverage", 0.88),
    "EP": ("earnings_yield", 0.91),
    "CF": ("earnings_yield", 0.85),
    "cfp": ("cash_flow_to_price_ratio", 1.00),
    "SP": ("sales_to_price_ratio", 1.00),
    "EBM": ("book_to_price_ratio", 0.74),
    "NetDebtPrice": ("net_debt", 0.91),
    "EntMult": ("earnings_yield", -0.82),
    "CashProd": ("book_to_price_ratio", -0.80),
    "EquityDuration": ("book_to_price_ratio", -0.79),
    "IntanBM": ("book_to_price_ratio", -0.71),
    "IntanCFP": ("IntanSP", 0.89),
    "IntanEP": ("IntanSP", 0.85),
    "Cash": ("cash_to_current_liability", 0.71),
    "OperProf": ("roe_ttm", 0.74),
    "OperProfRD": ("ROAEBITTTM", 0.83),
    "RoE": ("roe_ttm", 0.97),
    "roaq": ("operating_profit_per_share", 0.78),
    "OPLeverage": ("total_asset_turnover_rate", 0.96),
    "OScore": ("debt_to_asset_ratio", 0.86),
    "MeanRankRevGrowth": ("SGI", 0.71),
    "GrSaleToGrOverhead": ("SGAI", -0.82),
    "AssetGrowth": ("total_asset_growth_rate", 1.00),
    "ChEQ": ("net_asset_growth_rate", 1.00),
    "InvGrowth": ("ChInv", 0.89),
    "InvestPPEInv": ("ChInv", 0.72),
    "DelEqu": ("net_asset_growth_rate", 0.93),
    "DelNetFin": ("DelFINL", -0.80),
    "GrLTNOA": ("ChNNCOA", 0.79),
    "Accruals": ("ChNWC", 0.84),
    "AbnormalAccruals": ("ACCA", -0.96),
    "AccrualsBM": ("book_to_price_ratio", -0.99),
    "PctAcc": ("ACCA", -0.90),
    "TotalAccruals": ("PctTotAcc", 0.83),
    "Investment": ("grcapx", 0.77),
    "grcapx3y": ("grcapx", 0.88),
    "ShareIss5Y": ("CompEquIss", 1.00),
    "NetDebtFinance": ("DelFINL", 0.84),
    "XFIN": ("net_finance_cash_flow_ttm", 0.79),
    "HerfBE": ("Herf", 0.80),
    "HerfAsset": ("Herf", 0.84),
    "DivYieldST": ("DivSeason", 0.99),
}

JQ240_PAPER_ALPHA_OAP_DEDUP_SELECTION = FactorSelection(
    name="jq240_paper_alpha_oap_dedup",
    source_factor_sets=("jq240", "paper_alpha", "oap"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), PaperAlphaLibrary(), OAPLibrary())
        for spec in library.specs
        if not (library.family == "oap" and spec.source_name in REPEATED)
    ),
    criteria={
        "returns_used": False,
        "rule": "jq240, paper_alpha and the oap columns whose |mean rank correlation| with every older column and "
        "every kept oap column is below 0.70",
    },
    provenance={"sources": ["jq240", "paper_alpha", "oap"], "left_out": sorted(REPEATED)},
)
