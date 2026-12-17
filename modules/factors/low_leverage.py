"""Implement low leverage factors."""

import numpy as np
import pandas as pd

from modules.factors.utils import (
    calculate_trailing_sum,
    drop_invalid_factor,
    lag_quarterly_values,
    require_columns,
)
from modules.factors.value import _lag_by_months


def altman_z_score(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical Altman Z-score factor - Dichev (1998).

    Construction:
        ``Z = 1.2 * WC/AT + 1.4 * RE/AT + 3.3 * EBITDA/AT + 0.6 * ME_FISCAL/LT + 1.0 * SALE/AT``,
        where ``WC = CA - CL``, EBITDA and SALE are trailing four-quarter sums.
        JKP: ``z_score``, Section 8 p. 33.

    Implementation notes:
        ``ME_FISCAL`` is the market capitalization on the last trading day on
        or before the fiscal ``period_end`` of the latest available quarter.
        EBITDA is ``operating_income + depreciation_amortization`` (the
        repo's EBITDA proxy; JKP's ``SALE - OPEX`` fallback is not followed).
        ``CL*`` is the cached ``current_liabilities`` (Compustat LCTQ).

    Required cached columns:
        ``ticker``, ``date``, ``period_end``, ``market_cap``,
        ``total_assets``, ``total_liabilities``, ``current_assets``,
        ``current_liabilities``, ``retained_earnings``, ``revenue``,
        ``operating_income``, and ``depreciation_amortization``.

    Point-in-time handling:
        Balance-sheet items use the latest available filing; flows are summed
        over four unique fiscal quarters. Assets must be positive and
        liabilities must be positive for the ``ME/LT`` term, otherwise the
        signal is missing. The first valid signal needs four quarters of
        history and price data on the fiscal period end.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``z_score`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'date', 'period_end', 'market_cap', 'total_assets',
            'total_liabilities', 'current_assets', 'current_liabilities',
            'retained_earnings', 'revenue', 'operating_income',
            'depreciation_amortization',
        },
    )
    result = _prepare_daily(data)
    assets = _numeric(result, 'total_assets')
    assets = assets.where(assets > 0)
    liabilities = _numeric(result, 'total_liabilities')
    liabilities = liabilities.where(liabilities > 0)
    result['_ebitda'] = (
        _numeric(result, 'operating_income')
        + _numeric(result, 'depreciation_amortization')
    )
    result['_sales'] = _numeric(result, 'revenue')
    ebitda = calculate_trailing_sum(result, '_ebitda', quarters=4)
    sales = calculate_trailing_sum(result, '_sales', quarters=4)
    result = result.drop(columns=['_ebitda', '_sales'])
    market_equity = _market_cap_at_period_end(result)
    result['z_score'] = (
        1.2 * (
            _numeric(result, 'current_assets')
            - _numeric(result, 'current_liabilities')
        ) / assets
        + 1.4 * _numeric(result, 'retained_earnings') / assets
        + 3.3 * ebitda / assets
        + 0.6 * market_equity / liabilities
        + 1.0 * sales / assets
    )
    return drop_invalid_factor(result, 'z_score')


def high_low_bid_ask_spread(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 21-day high-low bid-ask spread factor - Corwin and Schultz (2012).

    Construction:
        Two-day estimate on each trading day ``t`` (Corwin and Schultz, 2012):
        ``beta = ln(H_t/L_t)^2 + ln(H_t-1/L_t-1)^2``,
        ``gamma = ln(max(H_t, H_t-1) / min(L_t, L_t-1))^2``,
        ``alpha = (sqrt(2*beta) - sqrt(beta)) / (3 - 2*sqrt(2)) - sqrt(gamma / (3 - 2*sqrt(2)))``,
        ``S = 2 * (exp(alpha) - 1) / (1 + exp(alpha))``, negative ``S`` set to
        zero; the factor is the mean of ``S`` over the last 21 trading days.
        JKP: ``bidaskhl_21d``, Table 7 p. 27.

    Implementation notes:
        The PDF only says the estimator is "created using code from Corwin and
        Schultz (2012)"; the published two-day estimator above is used, with
        no overnight-return adjustment, and JKP's exact code was not
        available to check against. CRSP ``askhi``/``bidlo`` are the daily high
        and low (``askhi``/``bidlo`` can be bid/ask quotes on days without a
        traded high/low).

    Required cached columns:
        ``ticker``, ``date``, ``high``, and ``low``.

    Point-in-time handling:
        Uses only the current and previous trading day's high and low. Days
        with a missing, non-positive, or crossed (high < low) quote have no
        estimate, and a signal needs 21 consecutive rows with valid
        estimates (22 trading days of history).

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``bidaskhl_21d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'high', 'low'})
    result = _prepare_daily(data)
    high = _numeric(result, 'high')
    low = _numeric(result, 'low')
    valid = (high > 0) & (low > 0) & (high >= low)
    high = high.where(valid)
    low = low.where(valid)
    ticker = result['ticker']
    prior_high = high.groupby(ticker, sort=False).shift(1)
    prior_low = low.groupby(ticker, sort=False).shift(1)
    k = 3 - 2 * np.sqrt(2)
    beta = np.log(high / low) ** 2 + np.log(prior_high / prior_low) ** 2
    gamma = np.log(
        np.maximum(high, prior_high) / np.minimum(low, prior_low)
    ) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    spread = (2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))).clip(lower=0.0)
    result['bidaskhl_21d'] = (
        spread.groupby(ticker, sort=False)
        .rolling(window=21, min_periods=21)
        .mean()
        .reset_index(level=0, drop=True)
    )
    return drop_invalid_factor(result, 'bidaskhl_21d')


def book_leverage(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical book leverage factor - Fama and French (1992).

    Construction:
        ``Book leverage = AT(t) / BE(t)``, ``BE = shareholders_equity - preferred_stock``
        JKP: ``at_be``, Table 6 p. 24.

    Implementation notes:
        Deferred taxes (``TXDITC*``) are not cached, so book equity is
        shareholders' equity less preferred stock (as in the profitability
        module). Preferred stock missing is treated as zero.

    Required cached columns:
        ``total_assets``, ``shareholders_equity``, and ``preferred_stock``.

    Point-in-time handling:
        Both inputs use the latest available balance sheet. Non-positive
        book equity makes the signal missing. No history is needed.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``at_be`` factor column.
    """
    require_columns(
        data, {'total_assets', 'shareholders_equity', 'preferred_stock'}
    )
    result = data.copy()
    book_equity = _book_equity(result)
    result['at_be'] = _numeric(result, 'total_assets') / book_equity.where(
        book_equity > 0
    )
    return drop_invalid_factor(result, 'at_be')


def cash_to_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical cash-to-assets factor - Palazzo (2012).

    Construction:
        ``Cash to assets = CHE(t) / AT(t)``
        JKP: ``cash_at``, Table 6 p. 23.

    Required cached columns:
        ``cash_and_equivalents`` and ``total_assets``.

    Point-in-time handling:
        Both inputs use the latest available balance sheet. Non-positive
        assets make the signal missing. No history is needed.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``cash_at`` factor column.
    """
    require_columns(data, {'cash_and_equivalents', 'total_assets'})
    result = data.copy()
    assets = _numeric(result, 'total_assets')
    result['cash_at'] = _numeric(result, 'cash_and_equivalents') / assets.where(
        assets > 0
    )
    return drop_invalid_factor(result, 'cash_at')


def rd_to_sales(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical R&D-to-sales factor - Chan, Lakonishok, and Sougiannis (2001).

    Construction:
        ``R&D to sales = TTM XRD(t) / TTM SALE(t)``
        JKP: ``rd_sale``, Table 6 p. 21.

    Required cached columns:
        ``ticker``, ``period_end``, ``research_and_development``, and
        ``revenue``.

    Point-in-time handling:
        R&D and sales are summed over four unique fiscal quarters. Firms
        that report no R&D (missing, not zero) have no signal; reported zero
        is kept. Non-positive sales make the signal missing. The first valid
        signal needs four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rd_sale`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'research_and_development', 'revenue'}
    )
    result = data.copy()
    result['_rd'] = _numeric(result, 'research_and_development')
    result['_sales'] = _numeric(result, 'revenue')
    research = calculate_trailing_sum(result, '_rd', quarters=4)
    sales = calculate_trailing_sum(result, '_sales', quarters=4)
    result = result.drop(columns=['_rd', '_sales'])
    result['rd_sale'] = research / sales.where(sales > 0)
    return drop_invalid_factor(result, 'rd_sale')


def rd_capital_to_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical R&D capital-to-assets factor - Li (2011).

    Construction:
        ``RD5 / AT = sum_{n=0..4} (1 - 0.2 * n) * XRD(t-12n) / AT(t)``
        JKP: ``rd5_at``, Table 6 p. 24.

    Required cached columns:
        ``ticker``, ``period_end``, ``research_and_development``, and
        ``total_assets``.

    Point-in-time handling:
        ``XRD(t-12n)`` is the trailing four-quarter R&D sum lagged ``4n``
        unique fiscal quarters. All five annual values must be reported (a
        missing year makes the signal missing); non-positive assets make it
        missing. The first valid signal needs 17 quarters of history, which
        pushes the first valid observations to about late 2006 given the
        cache's lookback.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rd5_at`` factor column.
    """
    require_columns(
        data,
        {'ticker', 'period_end', 'research_and_development', 'total_assets'},
    )
    result = data.copy()
    result['_rd'] = _numeric(result, 'research_and_development')
    annual = calculate_trailing_sum(result, '_rd', quarters=4)
    result = result.drop(columns='_rd')
    capital = annual.copy()
    for years in range(1, 5):
        capital = capital + (1 - 0.2 * years) * lag_quarterly_values(
            result, annual, quarters=4 * years
        )
    assets = _numeric(result, 'total_assets')
    result['rd5_at'] = capital / assets.where(assets > 0)
    return drop_invalid_factor(result, 'rd5_at')


def tangibility(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical asset tangibility factor - Hahn and Lee (2009).

    Construction:
        ``(CHE + 0.715 * RECT + 0.547 * INVT + 0.535 * PPEGT) / AT``
        JKP: ``tangibility``, Table 6 p. 24.

    Required cached columns:
        ``cash_and_equivalents``, ``receivables``, ``inventories``,
        ``gross_property_plant_equipment``, and ``total_assets``.

    Point-in-time handling:
        All inputs use the latest available balance sheet and must be
        reported; non-positive assets make the signal missing. No history is
        needed.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``tangibility`` factor column.
    """
    require_columns(
        data,
        {
            'cash_and_equivalents', 'receivables', 'inventories',
            'gross_property_plant_equipment', 'total_assets',
        },
    )
    result = data.copy()
    assets = _numeric(result, 'total_assets')
    result['tangibility'] = (
        _numeric(result, 'cash_and_equivalents')
        + 0.715 * _numeric(result, 'receivables')
        + 0.547 * _numeric(result, 'inventories')
        + 0.535 * _numeric(result, 'gross_property_plant_equipment')
    ) / assets.where(assets > 0)
    return drop_invalid_factor(result, 'tangibility')


def liquidity_of_market_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical liquidity of market assets factor - Ortiz-Molina and Phillips (2014).

    Construction:
        ``ALIQ(t) / MAT(t-12)``, where
        ``ALIQ = CHE + 0.75 * (CA - CHE) + 0.5 * (AT - CA - INTAN)`` and
        ``MAT = AT - BE + ME``
        JKP: ``aliq_mat``, Table 5 p. 13 and Table 6 p. 24.

    Implementation notes:
        ``BE`` is shareholders' equity less preferred stock (no ``TXDITC*``
        cached). Missing intangibles are zero (Table 5).

    Required cached columns:
        ``ticker``, ``date``, ``market_cap``, ``cash_and_equivalents``,
        ``current_assets``, ``total_assets``, ``intangible_assets``,
        ``shareholders_equity``, and ``preferred_stock``.

    Point-in-time handling:
        ``MAT`` is computed each trading day from the fundamentals available
        that day and the contemporaneous market capitalization, then looked
        up on the latest trading date on or before the calendar date 12
        months earlier. Non-positive lagged ``MAT`` makes the signal missing.
        The first valid signal needs one year of daily history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``aliq_mat`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'date', 'market_cap', 'cash_and_equivalents',
            'current_assets', 'total_assets', 'intangible_assets',
            'shareholders_equity', 'preferred_stock',
        },
    )
    result = _prepare_daily(data)
    cash = _numeric(result, 'cash_and_equivalents')
    current_assets = _numeric(result, 'current_assets')
    assets = _numeric(result, 'total_assets')
    liquidity = (
        cash
        + 0.75 * (current_assets - cash)
        + 0.5 * (
            assets - current_assets
            - _numeric(result, 'intangible_assets').fillna(0.0)
        )
    )
    market_assets = (
        assets - _book_equity(result) + _numeric(result, 'market_cap')
    )
    prior = _lag_by_months(result, market_assets, months=12)
    result['aliq_mat'] = liquidity / prior.where(prior > 0)
    return drop_invalid_factor(result, 'aliq_mat')


def net_debt_to_price(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical net-debt-to-price factor - Penman, Richardson, and Tuna (2007).

    Construction:
        ``Net debt to price = NETDEBT(t) / ME(t)``, ``NETDEBT = DEBT - CHE``,
        ``DEBT = DLTT + DLC``
        JKP: ``netdebt_me``, Table 5 p. 12 and Table 6 p. 24.

    Required cached columns:
        ``long_term_debt``, ``short_term_debt``, ``cash_and_equivalents``,
        and ``market_cap``.

    Point-in-time handling:
        Debt and cash use the latest available balance sheet, market equity
        the contemporaneous trading-day market capitalization. Either debt
        item may be missing (not both) and missing cash is zero (Table 5).
        Non-positive market capitalization makes the signal missing.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``netdebt_me`` factor column.
    """
    require_columns(
        data,
        {
            'long_term_debt', 'short_term_debt', 'cash_and_equivalents',
            'market_cap',
        },
    )
    result = data.copy()
    debt = _numeric(result, 'long_term_debt').add(
        _numeric(result, 'short_term_debt'), fill_value=0.0
    )
    net_debt = debt - _numeric(result, 'cash_and_equivalents').fillna(0.0)
    market_cap = _numeric(result, 'market_cap')
    result['netdebt_me'] = net_debt / market_cap.where(market_cap > 0)
    return drop_invalid_factor(result, 'netdebt_me')


def _numeric(data: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a column to numeric values.

    Args:
        data (pd.DataFrame): Data containing ``column``.
        column (str): Column to convert.

    Returns:
        pd.Series: Numeric column with unparseable entries set to ``NaN``.
    """
    return pd.to_numeric(data[column], errors='coerce')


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


def _market_cap_at_period_end(data: pd.DataFrame) -> pd.Series:
    """Look up market capitalization on the fiscal period end of each row.

    Args:
        data (pd.DataFrame): Ticker-date-sorted data with a fresh index and
            ``period_end`` and ``market_cap`` columns.

    Returns:
        pd.Series: Market cap from the latest trading date on or before
            ``period_end`` (never after the row's own date), ``NaN`` where
            price history does not reach back that far.
    """
    output = pd.Series(np.nan, index=data.index, dtype='float64')
    period_end = pd.to_datetime(data['period_end'], errors='coerce')
    for _, group in data.groupby('ticker', sort=False):
        dates = pd.DatetimeIndex(group['date'])
        targets = pd.DatetimeIndex(period_end.loc[group.index])
        positions = dates.searchsorted(targets, side='right') - 1
        valid = (positions >= 0) & ~np.isnat(targets.to_numpy())
        caps = _numeric(group, 'market_cap').to_numpy(dtype='float64')
        values = np.full(len(group), np.nan, dtype='float64')
        values[valid] = caps[positions[valid]]
        output.loc[group.index] = values
    return output


__all__ = [
    'altman_z_score',
    'book_leverage',
    'cash_to_assets',
    'high_low_bid_ask_spread',
    'liquidity_of_market_assets',
    'net_debt_to_price',
    'rd_capital_to_assets',
    'rd_to_sales',
    'tangibility',
]
