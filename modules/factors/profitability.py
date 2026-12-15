"""Implement profitability factors."""

import numpy as np
import pandas as pd

from modules.factors.utils import (
    calculate_trailing_sum,
    drop_invalid_factor,
    lag_quarterly_values,
    require_columns,
)

_VOLUME_WINDOW = 126

def dollar_volume_variation(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical coefficient of variation for dollar trading volume - Chordia, Subrahmanyam, and Anshuman (2001).

    Construction:
        ``DOLVOL_VAR = std_126d(DOLVOL) / mean_126d(DOLVOL), DOLVOL = |close| * volume``
        JKP: ``dolvol_var_126d``, Table 8 p. 30.

    Implementation notes:
        The PDF does not state a minimum number of observations or the standard
        deviation's degrees of freedom. A full 126-day window is required and
        the sample standard deviation (``ddof=1``) is used.

    Required cached columns:
        ``ticker``, ``date``, ``close``, and ``volume``.

    Point-in-time handling:
        Uses only the current and preceding 125 trading-day rows of each ticker,
        so no future data enters. The first valid signal needs 126 trading days
        of price history; the cache carries two years of pre-period prices.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel containing
            ``ticker``, ``date``, ``close``, and ``volume`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``dolvol_var_126d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'close', 'volume'})
    result = _prepare_daily(data)
    dollar_volume = _numeric(result, 'close').abs() * _numeric(result, 'volume')
    result['dolvol_var_126d'] = _rolling_variation(result, dollar_volume)
    return drop_invalid_factor(result, 'dolvol_var_126d')

def piotroski_f_score(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical Piotroski F-score factor - Piotroski (2000).

    Construction:
        ``F = 1[ROA>0] + 1[CROA>0] + 1[dROA>0] + 1[ACC>0] + 1[dLEV<0] + 1[dLIQ>0] + 1[EQIS=0] + 1[dGM>0] + 1[dATURN>0]``

        with, for annual (TTM) flows and 4-quarter lags ``(-12)``:
            ``ROA = NI(t) / AT(t-12)``, ``CROA = OCF(t) / AT(t-12)``,
            ``dROA = ROA(t) - ROA(t-12)``, ``ACC = CROA(t) - ROA(t)``,
            ``dLEV = DLTT(t)/AT(t) - DLTT(t-12)/AT(t-12)``,
            ``dLIQ = CA(t)/CL(t) - CA(t-12)/CL(t-12)``, ``EQIS = SSTK(t)``,
            ``dGM = GP(t)/SALE(t) - GP(t-12)/SALE(t-12)``,
            ``dATURN = SALE(t)/AT(t-12) - SALE(t-12)/AT(t-24)``.

        JKP: ``f_score``, Section 8 p. 32.

    Implementation notes:
        As the PDF specifies, the score is missing if any component other than
        ``EQIS`` is missing; a missing ``EQIS`` simply does not score. Non-positive
        assets, current liabilities, or sales make the affected components
        missing. The "12 or fewer observations" rules are enforced implicitly by
        the lagged values being required.

    Required cached columns:
        ``ticker``, ``period_end``, ``net_income``, ``operating_cash_flow``,
        ``total_assets``, ``long_term_debt``, ``current_assets``,
        ``current_liabilities``, ``stock_issuance``, ``gross_profit``, and
        ``revenue``.

    Point-in-time handling:
        Flows (NI, OCF, SSTK, GP, SALE) are summed over four unique fiscal
        quarters; balance-sheet items use the latest filing. A ``t-12`` lag is four
        unique fiscal quarters and ``t-24`` is eight. The first valid signal
        needs nine quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``f_score`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'net_income', 'operating_cash_flow',
            'total_assets', 'long_term_debt', 'current_assets',
            'current_liabilities', 'stock_issuance', 'gross_profit', 'revenue',
        },
    )
    result = data.copy()
    net_income = calculate_trailing_sum(result, 'net_income', quarters=4)
    operating_cash_flow = calculate_trailing_sum(
        result, 'operating_cash_flow', quarters=4
    )
    gross_profit = calculate_trailing_sum(result, 'gross_profit', quarters=4)
    sales = calculate_trailing_sum(result, 'revenue', quarters=4)
    equity_issuance = calculate_trailing_sum(result, 'stock_issuance', quarters=4)

    assets = _positive(_numeric(result, 'total_assets'))
    assets_l4 = lag_quarterly_values(result, assets, quarters=4)
    assets_l8 = lag_quarterly_values(result, assets, quarters=8)
    long_debt = _numeric(result, 'long_term_debt')
    current_assets = _numeric(result, 'current_assets')
    current_liabilities = _positive(_numeric(result, 'current_liabilities'))
    sales = _positive(sales)

    roa = net_income / assets_l4
    croa = operating_cash_flow / assets_l4
    droa = roa - lag_quarterly_values(result, roa, quarters=4)
    accruals = croa - roa
    leverage = long_debt / assets - lag_quarterly_values(
        result, long_debt, quarters=4
    ) / assets_l4
    liquidity_ratio = current_assets / current_liabilities
    liquidity = liquidity_ratio - lag_quarterly_values(
        result, liquidity_ratio, quarters=4
    )
    gross_margin = gross_profit / sales
    gross_margin_change = gross_margin - lag_quarterly_values(
        result, gross_margin, quarters=4
    )
    lagged_sales = lag_quarterly_values(result, sales, quarters=4)
    turnover_change = sales / assets_l4 - lagged_sales / assets_l8

    components = pd.concat(
        [
            roa.gt(0), croa.gt(0), droa.gt(0), accruals.gt(0),
            leverage.lt(0), liquidity.gt(0), gross_margin_change.gt(0),
            turnover_change.gt(0),
        ],
        axis=1,
    ).astype('float64')
    required = pd.concat(
        [roa, croa, droa, accruals, leverage, liquidity, gross_margin_change,
         turnover_change],
        axis=1,
    )
    score = components.sum(axis=1) + equity_issuance.eq(0).astype('float64')
    result['f_score'] = score.where(required.notna().all(axis=1))
    return drop_invalid_factor(result, 'f_score')

def profit_margin(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical profit margin factor - Soliman (2008).

    Construction:
        ``Profit margin = TTM EBIT(t) / TTM SALE(t)``
        JKP: ``ebit_sale``, Table 6 p. 18.

    Implementation notes:
        EBIT is the cached ``operating_income`` (Compustat OIADPQ, operating
        income after depreciation), which is JKP's second preference after
        EBIT itself.

    Required cached columns:
        ``ticker``, ``period_end``, ``operating_income``, and ``revenue``.

    Point-in-time handling:
        Both flows are summed over four unique fiscal quarters of the latest
        available filings. The first valid signal needs four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``operating_income``, and ``revenue`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ebit_sales`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'operating_income', 'revenue'})
    result = data.copy()
    ebit = calculate_trailing_sum(result, 'operating_income', quarters=4)
    sales = calculate_trailing_sum(result, 'revenue', quarters=4)
    result['ebit_sales'] = ebit / sales
    return drop_invalid_factor(result, 'ebit_sales')

def operating_cash_flow_to_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical operating-cash-flow-to-assets factor - Bouchaud et al. (2019).

    Construction:
        ``OCF / A = TTM OCF(t) / total assets(t)``
        JKP: ``ocf_at``, Table 6 p. 22.

    Required cached columns:
        ``ticker``, ``period_end``, ``operating_cash_flow``, and ``total_assets``.

    Point-in-time handling:
        Operating cash flow (discrete quarters derived from Compustat's
        year-to-date values) is summed over four unique fiscal quarters and
        divided by the latest available total assets. The first valid signal
        needs four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``operating_cash_flow``, and ``total_assets`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ocf_assts`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'operating_cash_flow', 'total_assets'}
    )
    result = data.copy()
    operating_cash_flow = calculate_trailing_sum(
        result, 'operating_cash_flow', quarters=4
    )
    result['ocf_assts'] = operating_cash_flow / _numeric(result, 'total_assets')
    return drop_invalid_factor(result, 'ocf_assts')

def operating_profit_to_book_equity(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical operating-profits-to-book-equity factor - Fama and French (2015).

    Construction:
        ``OPE / BE = TTM (EBITDA - XINT)(t) / BE(t), BE = SEQ - PSTK``
        JKP: ``ope_be``, Table 6 p. 18.

    Implementation notes:
        EBITDA is cached ``operating_income + depreciation_amortization``
        (JKP's first preference, ``OIBDP``, is operating income before
        depreciation). Deferred taxes are not cached, so ``TXDITC*`` is zero in
        book equity; missing preferred stock is also zero.

    Required cached columns:
        ``ticker``, ``period_end``, ``operating_income``,
        ``depreciation_amortization``, ``interest_expense``,
        ``shareholders_equity``, and ``preferred_stock``.

    Point-in-time handling:
        Operating profit is summed over four unique fiscal quarters and divided
        by book equity from the latest available balance sheet. The first valid
        signal needs four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ope_be`` factor column.
    """
    require_columns(data, _OPE_COLUMNS)
    result = data.copy()
    result['ope_be'] = _trailing_operating_profit_to_equity(result)
    return drop_invalid_factor(result, 'ope_be')

def operating_profit_to_lagged_book_equity(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the operating-profits-to-lagged-book-equity factor.

    Construction:
        ``OPE / BE(t-12) = TTM (EBITDA - XINT)(t) / BE(t-12), BE = SEQ - PSTK``
        JKP: ``ope_bel1``, Table 6 p. 24.

    Implementation notes:
        No original citation listed in JKP Table 9. See
        ``operating_profit_to_book_equity`` for the EBITDA and book-equity
        approximations.

    Required cached columns:
        ``ticker``, ``period_end``, ``operating_income``,
        ``depreciation_amortization``, ``interest_expense``,
        ``shareholders_equity``, and ``preferred_stock``.

    Point-in-time handling:
        Operating profit is summed over four unique fiscal quarters and divided
        by book equity from four unique fiscal quarters earlier. The first valid
        signal needs five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ope_bel1`` factor column.
    """
    require_columns(data, _OPE_COLUMNS)
    result = data.copy()
    lagged_equity = lag_quarterly_values(result, _book_equity(result), quarters=4)
    result['ope_bel1'] = _trailing_operating_profit(result) / lagged_equity
    return drop_invalid_factor(result, 'ope_bel1')

def quarterly_return_on_equity(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical quarterly return on equity factor - Hou, Xue, and Zhang (2015).

    Construction:
        ``Quarterly ROE = NI_QTR(t) / BE(t-3)``, where ``t-3`` is three months
        (one fiscal quarter) earlier and ``BE = SEQ - PSTK``.
        JKP: ``niq_be``, Table 6 p. 23.

    Implementation notes:
        JKP's book equity is ``SEQ* + TXDITC* - PSTK*``. Deferred taxes are not
        cached, so ``TXDITC*`` is treated as zero (the PDF's treatment when it
        is missing). Missing preferred stock is likewise zero. ``net_income`` is
        Compustat NIQ (including extraordinary items) rather than JKP's IBQ.

    Required cached columns:
        ``ticker``, ``period_end``, ``net_income``, ``shareholders_equity``, and
        ``preferred_stock``.

    Point-in-time handling:
        The single latest quarter of net income is divided by book equity from
        the previous unique fiscal quarter. The first valid signal needs two
        quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``niq_be`` factor column.
    """
    require_columns(
        data,
        {'ticker', 'period_end', 'net_income', 'shareholders_equity', 'preferred_stock'},
    )
    result = data.copy()
    net_income = _numeric(result, 'net_income')
    lagged_equity = lag_quarterly_values(result, _book_equity(result), quarters=1)
    result['niq_be'] = net_income / lagged_equity
    return drop_invalid_factor(result, 'niq_be')

def return_on_equity(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical return on equity factor - Haugen and Baker (1996).

    Construction:
        ``ROE = TTM net income(t) / BE(t), BE = SEQ - PSTK``
        JKP: ``ni_be``, Table 6 p. 18.

    Implementation notes:
        JKP's book equity is ``SEQ* + TXDITC* - PSTK*``. Deferred taxes are not
        cached, so ``TXDITC*`` is treated as zero. Missing preferred stock is
        also zero. Book equity is shareholders' equity less preferred stock
        rather than total assets less total liabilities, which would include
        preferred stock and minority interest. ``net_income`` is Compustat NIQ
        (including extraordinary items) rather than JKP's IBQ.

    Required cached columns:
        ``ticker``, ``period_end``, ``net_income``, ``shareholders_equity``, and
        ``preferred_stock``.

    Point-in-time handling:
        Net income is summed over four unique fiscal quarters and divided by
        book equity from the latest available balance sheet. The first valid
        signal needs four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``roe`` factor column.
    """
    require_columns(
        data,
        {'ticker', 'period_end', 'net_income', 'shareholders_equity', 'preferred_stock'},
    )
    result = data.copy()
    trailing_net_income = calculate_trailing_sum(result, 'net_income', quarters=4)
    result['roe'] = trailing_net_income / _book_equity(result)
    return drop_invalid_factor(result, 'roe')

def return_net_operating_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical return on net operating assets factor - Soliman (2008).

    Construction:
        ``EBIT(t) / BEV(t)``, where ``BEV = SEQ + (DLTT + DLC - CHE) + MIB``
        and EBIT is TTM operating income.
        JKP: ``ebit_bev``, Table 6 p. 19.

    Implementation notes:
        JKP prefers ``BEV = ICAPT + DLC - CHE`` and falls back to the form above.
        Invested capital (ICAPT) is not cached, so only the fallback is used.
        Either debt item may be missing (but not both); missing cash and
        minority interest count as zero. EBIT is the cached ``operating_income``
        (Compustat OIADPQ). The PDF states no positivity rule for BEV.

    Required cached columns:
        ``ticker``, ``period_end``, ``operating_income``, ``shareholders_equity``,
        ``long_term_debt``, ``short_term_debt``, ``cash_and_equivalents``, and
        ``minority_interest``.

    Point-in-time handling:
        Operating income is summed over four unique fiscal quarters and divided
        by book enterprise value from the latest available balance sheet. The
        first valid signal needs four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ebit_bev`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'operating_income', 'shareholders_equity',
            'long_term_debt', 'short_term_debt', 'cash_and_equivalents',
            'minority_interest',
        },
    )
    result = data.copy()
    ebit = calculate_trailing_sum(result, 'operating_income', quarters=4)
    debt = _numeric(result, 'long_term_debt').add(
        _numeric(result, 'short_term_debt'), fill_value=0.0
    )
    net_debt = debt - _numeric(result, 'cash_and_equivalents').fillna(0.0)
    book_enterprise_value = (
        _numeric(result, 'shareholders_equity')
        + net_debt
        + _numeric(result, 'minority_interest').fillna(0.0)
    )
    result['ebit_bev'] = ebit / book_enterprise_value
    return drop_invalid_factor(result, 'ebit_bev')

def turnover_variation(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical coefficient of variation for share turnover - Chordia et al. (2001).

    Construction:
        ``TURNOVER_VAR = std_126d(TURNOVER) / mean_126d(TURNOVER), TURNOVER = volume / shares outstanding``
        JKP: ``turnover_var_126d``, Table 8 p. 30.

    Implementation notes:
        The PDF scales shares by 1,000,000, which cancels in a coefficient of
        variation. It states no minimum number of observations or degrees of
        freedom; a full 126-day window and ``ddof=1`` are used.

    Required cached columns:
        ``ticker``, ``date``, ``volume``, and ``shares_outstanding``.

    Point-in-time handling:
        Uses only the current and preceding 125 trading-day rows of each ticker,
        so no future data enters. The first valid signal needs 126 trading days
        of price history; the cache carries two years of pre-period prices.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel containing
            ``ticker``, ``date``, ``volume``, and ``shares_outstanding`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``turnover_var_126d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'volume', 'shares_outstanding'})
    result = _prepare_daily(data)
    shares = _positive(_numeric(result, 'shares_outstanding'))
    turnover = _numeric(result, 'volume') / shares
    result['turnover_var_126d'] = _rolling_variation(result, turnover)
    return drop_invalid_factor(result, 'turnover_var_126d')

def _numeric(data: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a column to numeric values.

    Args:
        data (pd.DataFrame): Data containing ``column``.
        column (str): Column to convert.

    Returns:
        pd.Series: Numeric column with unparseable entries set to ``NaN``.
    """
    return pd.to_numeric(data[column], errors='coerce')

_OPE_COLUMNS = {
    'ticker',
    'period_end',
    'operating_income',
    'depreciation_amortization',
    'interest_expense',
    'shareholders_equity',
    'preferred_stock',
}

def _trailing_operating_profit(data: pd.DataFrame) -> pd.Series:
    """Calculate trailing JKP operating profit, ``EBITDA - XINT``.

    Args:
        data (pd.DataFrame): Quarterly panel containing operating income, D&A,
            and interest expense.

    Returns:
        pd.Series: Trailing-four-quarter operating profit aligned to ``data``.
    """
    return (
        calculate_trailing_sum(data, 'operating_income', quarters=4)
        + calculate_trailing_sum(data, 'depreciation_amortization', quarters=4)
        - calculate_trailing_sum(data, 'interest_expense', quarters=4)
    )

def _trailing_operating_profit_to_equity(data: pd.DataFrame) -> pd.Series:
    """Calculate trailing operating profit scaled by current book equity.

    Args:
        data (pd.DataFrame): Quarterly panel with the ``_OPE_COLUMNS`` fields.

    Returns:
        pd.Series: Operating profit divided by book equity, aligned to ``data``.
    """
    return _trailing_operating_profit(data) / _book_equity(data)

def _positive(values: pd.Series) -> pd.Series:
    """Set non-positive observations to missing.

    Args:
        values (pd.Series): Numeric observations.

    Returns:
        pd.Series: ``values`` with entries at or below zero replaced by ``NaN``.
    """
    return values.where(values.gt(0))

def _book_equity(data: pd.DataFrame) -> pd.Series:
    """Calculate book equity as shareholders' equity less preferred stock.

    Args:
        data (pd.DataFrame): Data containing ``shareholders_equity`` and
            ``preferred_stock``.

    Returns:
        pd.Series: Book equity, treating missing preferred stock as zero.
    """
    return _numeric(data, 'shareholders_equity') - _numeric(
        data, 'preferred_stock'
    ).fillna(0.0)

def _prepare_daily(data: pd.DataFrame) -> pd.DataFrame:
    """Sort a daily panel by ticker and date with normalized dates.

    Args:
        data (pd.DataFrame): Daily data containing ``ticker`` and ``date``.

    Returns:
        pd.DataFrame: Sorted copy with a fresh index.
    """
    result = data.copy()
    result['date'] = pd.to_datetime(result['date'], errors='raise')
    return result.sort_values(['ticker', 'date']).reset_index(drop=True)

def _rolling_variation(data: pd.DataFrame, values: pd.Series) -> pd.Series:
    """Calculate the trailing coefficient of variation within each ticker.

    Args:
        data (pd.DataFrame): Ticker-date-sorted data with a fresh index.
        values (pd.Series): Daily observations aligned to ``data``.

    Returns:
        pd.Series: ``std / mean`` over the last 126 rows, ``NaN`` until the
            window is full or when the mean is zero.
    """
    window = values.groupby(data['ticker'], sort=False).rolling(
        _VOLUME_WINDOW, min_periods=_VOLUME_WINDOW
    )
    variation = (window.std() / window.mean()).reset_index(level=0, drop=True)
    return variation.replace([np.inf, -np.inf], np.nan).reindex(data.index)

__all__ = [
    'dollar_volume_variation',
    'operating_cash_flow_to_assets',
    'operating_profit_to_book_equity',
    'operating_profit_to_lagged_book_equity',
    'piotroski_f_score',
    'profit_margin',
    'quarterly_return_on_equity',
    'return_net_operating_assets',
    'return_on_equity',
    'turnover_variation',
]
