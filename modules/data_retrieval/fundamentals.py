"""Retrieve quarterly fundamental data from Compustat via WRDS."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from modules.data_retrieval.utils import connection

# Used only when Compustat has no report date (rdq). Set well past the 10-Q/10-K
# filing deadlines so an imputed date is never earlier than the real one.
_FALLBACK_REPORT_LAG_DAYS = 90
# Compustat reports dollar items in millions; prices and shares are in units.
_COMPUSTAT_UNIT = 1_000_000
_LOG_PATH = Path(__file__).resolve().parents[2] / 'data' / 'logs' / 'imputed_filing_dates.csv'

# Compustat quarterly item -> canonical metric name
_QUARTERLY_ITEMS = {
    'saleq': 'revenue',
    'cogsq': 'cost_of_goods_sold',
    'oiadpq': 'operating_income',
    'xintq': 'interest_expense',
    'niq': 'net_income',
    'atq': 'total_assets',
    'ltq': 'total_liabilities',
    'seqq': 'shareholders_equity',
    'cheq': 'cash_and_equivalents',
    'actq': 'current_assets',
    'lctq': 'current_liabilities',
    'ppentq': 'property_plant_equipment',
    'dlttq': 'long_term_debt',
    'dlcq': 'short_term_debt',
    'req': 'retained_earnings',
    'pstkq': 'preferred_stock',
    'mibtq': 'minority_interest',
    'ivstq': 'short_term_investments',
    'ivaoq': 'investment_and_advances',
    'intanq': 'intangible_assets',
    'aoq': 'other_assets',
    'loq': 'other_liabilities',
    'invtq': 'inventories',
    'ppegtq': 'gross_property_plant_equipment',
    'rectq': 'receivables',
    'xsgaq': 'selling_general_admin',
    'txtq': 'income_taxes',
    'piq': 'pretax_income',
    'spiq': 'special_items',
    'nopiq': 'nonoperating_income',
    'icaptq': 'invested_capital',
}

# Compustat cash-flow items are reported year-to-date within each fiscal year
_YTD_ITEMS = {
    'oancfy': 'operating_cash_flow',
    'capxy': 'capital_expenditures',
    'dpy': 'depreciation_amortization',
    'sstky': 'stock_issuance',
    'prstkcy': 'stock_repurchases',
    'dvy': 'dividends',
    'dltisy': 'debt_issuance',
    'dltry': 'debt_repayment',
    'xrdy': 'research_and_development',
    'dlcchy': 'short_term_debt_change',
}

METRICS = [
    'revenue', 'cost_of_goods_sold', 'gross_profit', 'operating_income',
    'interest_expense', 'net_income',
    'total_assets', 'total_liabilities', 'shareholders_equity', 'cash_and_equivalents',
    'current_assets', 'current_liabilities', 'property_plant_equipment', 'long_term_debt',
    'short_term_debt', 'retained_earnings', 'preferred_stock', 'minority_interest',
    'short_term_investments', 'investment_and_advances', 'intangible_assets', 'other_assets', 'other_liabilities',
    'inventories', 'gross_property_plant_equipment', 'receivables',
    'selling_general_admin', 'income_taxes',
    'operating_cash_flow', 'capital_expenditures', 'depreciation_amortization',
    'stock_issuance', 'stock_repurchases', 'dividends', 'debt_issuance', 'debt_repayment',
    'research_and_development',
    'pretax_income', 'special_items', 'nonoperating_income', 'invested_capital',
    'short_term_debt_change',
]


def load_fundamentals(
    permnos: list[int],
    start_date: str | date | pd.Timestamp,
    end_date: str | date | pd.Timestamp,
    history_quarters: int = 5,
) -> pd.DataFrame:
    """Load discrete quarterly fundamentals and availability dates from Compustat.

    PERMNOs map to Compustat ``gvkey`` through the CRSP-Compustat link table
    (valid on the fiscal period end; includes link type ``LS`` and joint
    share-class links ``J`` so secondary classes such as DISCK resolve).

    All metrics are returned in dollars (Compustat's millions are scaled up).
    ``interest_expense`` is Compustat ``xintq``, already a discrete quarterly
    income-statement amount (no year-to-date differencing needed).
    Cash-flow items (including ``dividends``, ``debt_issuance`` and
    ``debt_repayment``) are discrete quarterly amounts, as positive magnitudes.
    ``preferred_stock``, ``minority_interest``, ``short_term_investments``
    (``ivstq``) and ``investment_and_advances`` (``ivaoq``) are balance-sheet
    values and are left null where Compustat reports nothing. The same holds for
    ``intangible_assets`` (``intanq``), ``other_assets`` (``aoq``),
    ``other_liabilities`` (``loq``), ``inventories`` (``invtq``) and
    ``gross_property_plant_equipment`` (``ppegtq``) and ``receivables``
    (``rectq``). ``selling_general_admin`` (``xsgaq``) and ``income_taxes``
    (``txtq``) are discrete quarterly income-statement amounts, null where
    Compustat reports nothing. ``research_and_development`` is Compustat ``xrdy`` (year-to-date,
    differenced to discrete quarters, since ``xrdq`` is often blank in Q4); it is
    null where the firm reports no R&D. ``pretax_income`` (``piq``),
    ``special_items`` (``spiq``) and ``nonoperating_income`` (``nopiq``) are
    discrete quarterly income-statement amounts, null where Compustat reports
    nothing. ``invested_capital`` (``icaptq``) is a balance-sheet value, null
    where Compustat reports nothing. ``short_term_debt_change`` (``dlcchy``) is a year-to-date
    cash-flow item differenced to discrete quarters; unlike issuance and
    repayment it keeps its sign (positive is a net increase in debt).
    Compustat's quarterly file has no long-term debt change item (``ltdch`` is annual only).

    Point-in-time handling:
        ``filing_date`` is the earnings report date (``rdq``) plus one day, since
        no acceptance time is available and many reports come after the close.
        Quarters with no ``rdq`` use period end plus 90 days, are flagged in
        ``filing_date_imputed``, and are appended to ``data/logs/imputed_filing_dates.csv``.
        Values are Compustat's current (restated) figures, not an as-first-reported
        snapshot.

    Args:
        permnos (list[int]): CRSP PERMNOs to query.
        start_date (str | date | pd.Timestamp): Inclusive analysis start date.
        end_date (str | date | pd.Timestamp): Inclusive analysis end date.
        history_quarters (int): Observations retained before ``start_date``.

    Returns:
        pd.DataFrame: ``permno, period_end, filing_date, filing_timestamp,
            filing_date_imputed`` plus every metric in ``METRICS``;
            ``filing_timestamp`` is always null.
    """
    start, end = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
    if start > end:
        raise ValueError('start_date must be on or before end_date')
    if history_quarters < 1:
        raise ValueError('history_quarters must be at least 1')

    # Extra year of lookback so year-to-date items can be differenced.
    query_start = start - pd.DateOffset(months=3 * (history_quarters + 4))
    select_items = ', '.join(f'f.{item}' for item in [*_QUARTERLY_ITEMS, *_YTD_ITEMS])
    raw = connection().raw_sql(
        f"""
        SELECT l.lpermno AS permno, f.gvkey, f.datadate AS period_end,
               f.rdq, f.fyearq, f.fqtr, {select_items}
        FROM comp.fundq AS f
        JOIN crsp.ccmxpf_linktable AS l
          ON f.gvkey = l.gvkey
         AND l.linktype IN ('LC', 'LU', 'LS')
         AND l.linkprim IN ('P', 'C', 'J')
         AND f.datadate >= l.linkdt
         AND (f.datadate <= l.linkenddt OR l.linkenddt IS NULL)
        WHERE l.lpermno IN %(permnos)s
          AND f.datadate BETWEEN %(start)s AND %(end)s
          AND f.indfmt = 'INDL' AND f.datafmt = 'STD'
          AND f.popsrc = 'D' AND f.consol = 'C'
        """,
        params={
            'permnos': tuple(int(permno) for permno in permnos),
            'start': query_start.date(),
            'end': end.date(),
        },
        date_cols=['period_end', 'rdq'],
    )
    columns = [
        'permno', 'period_end', 'filing_date', 'filing_timestamp',
        'filing_date_imputed', *METRICS,
    ]
    if raw.empty:
        return pd.DataFrame(columns=columns)

    # WRDS can return nullable integer/float dtypes; plain floats keep NA out of boolean logic.
    numeric = [*_QUARTERLY_ITEMS, *_YTD_ITEMS, 'fyearq', 'fqtr']
    raw[numeric] = raw[numeric].apply(pd.to_numeric, errors='coerce').astype('float64')
    raw['permno'] = raw['permno'].astype('int64')
    raw = (
        raw.sort_values(['permno', 'period_end', 'rdq'])
        .drop_duplicates(['permno', 'period_end'], keep='last')
        .rename(columns={**_QUARTERLY_ITEMS})
        .reset_index(drop=True)
    )
    raw = _ytd_to_discrete(raw)
    raw = raw.rename(columns=_YTD_ITEMS)

    raw['gross_profit'] = raw['revenue'] - raw['cost_of_goods_sold']
    raw['shareholders_equity'] = raw['shareholders_equity'].fillna(
        raw['total_assets'] - raw['total_liabilities']
    )
    raw[METRICS] = raw[METRICS] * _COMPUSTAT_UNIT

    raw['filing_date_imputed'] = raw['rdq'].isna()
    report_date = raw['rdq'].fillna(
        raw['period_end'] + pd.Timedelta(days=_FALLBACK_REPORT_LAG_DAYS)
    )
    raw['filing_date'] = report_date.dt.normalize() + pd.Timedelta(days=1)
    raw['filing_timestamp'] = pd.NaT

    raw = raw.loc[raw['filing_date'].le(end)]
    parts = []
    for _, group in raw.groupby('permno', sort=False):
        group = group.sort_values('period_end')
        history = group.loc[group['filing_date'].le(start)].tail(history_quarters)
        analysis = group.loc[group['filing_date'].gt(start)]
        parts.append(pd.concat([history, analysis]))
    result = pd.concat(parts, ignore_index=True) if parts else raw.iloc[0:0]
    result = (
        result.reindex(columns=columns)
        .sort_values(['permno', 'period_end'])
        .reset_index(drop=True)
    )
    _log_imputed_filing_dates(result)
    return result


def _log_imputed_filing_dates(result: pd.DataFrame) -> None:
    """Append quarters whose filing date was imputed to ``data/logs``."""
    imputed = result.loc[
        result['filing_date_imputed'].astype(bool),
        ['permno', 'period_end', 'filing_date'],
    ]
    if imputed.empty:
        return
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    imputed.to_csv(
        _LOG_PATH, mode='a', index=False, header=not _LOG_PATH.exists()
    )


def _ytd_to_discrete(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert year-to-date cash-flow items to discrete quarters.

    A quarter is differenced only against the immediately preceding fiscal
    quarter of the same year; if that quarter is missing the value is ``NaN``
    rather than a multi-quarter total.
    """
    frame = frame.sort_values(['permno', 'fyearq', 'fqtr']).copy()
    group = frame.groupby(['permno', 'fyearq'], sort=False)
    consecutive = group['fqtr'].diff().eq(1).fillna(False).astype(bool)
    first_quarter = frame['fqtr'].eq(1).fillna(False).astype(bool)
    for item in _YTD_ITEMS:
        discrete = group[item].diff()
        frame[item] = np.where(first_quarter, frame[item], discrete.where(consecutive))
    return frame
