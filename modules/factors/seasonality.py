"""Implement seasonality factors."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from modules.factors.low_risk import _excess_return, _rolling_correlation
from modules.factors.utils import (
    calculate_trailing_sum,
    drop_invalid_factor,
    lag_by_months,
    lag_quarterly_values,
    numeric_column,
    prepare_daily,
    prepare_prices,
    require_columns,
)

_COSKEW_WINDOW = 21
_COSKEW_MINIMUM = 15
_BATCH_WINDOWS = 200_000


def market_correlation(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical correlation-to-market factor - Asness, Frazzini, Gormsen, and Pedersen (2020).

    Construction:
        ``CORR_1260d``, the correlation over 1260 days of three-day overlapping
        excess returns (``RET_EXC_t + RET_EXC_t-1 + RET_EXC_t-2``) with
        three-day overlapping market excess returns (``MKTRF_t + MKTRF_t-1 +
        MKTRF_t-2``). JKP: ``corr_1260d``, Table 8 p. 30.

    Implementation notes:
        ``RET_EXC = ret - rf`` with CRSP's daily holding-period return. The PDF
        states no minimum number of observations, so a full window of 1260 valid
        three-day observations is required. This is the same correlation that
        enters ``betting_against_beta`` and is computed with the same helper.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding trading rows of each ticker. The
        first valid signal needs 1262 trading days of history (about five years).

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``corr_1260d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'mktrf', 'rf'})
    result = prepare_daily(data)
    excess = _excess_return(result)
    market = numeric_column(result, 'mktrf')
    ticker = result['ticker']
    stock_3d = sum(excess.groupby(ticker, sort=False).shift(lag) for lag in range(3))
    market_3d = sum(market.groupby(ticker, sort=False).shift(lag) for lag in range(3))
    result['corr_1260d'] = _rolling_correlation(result, stock_3d, market_3d, 1260)
    return drop_invalid_factor(result, 'corr_1260d')


def coskewness(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 21-day coskewness factor - Harvey and Siddique (2000).

    Construction:
        ``mean(e * MKTRF_DM^2) / (sqrt(mean(e^2)) * mean(MKTRF_DM^2))`` over 21
        days, where ``e`` is the residual of ``RET_EXC = b0 + b1 * MKTRF + b2 *
        HML + b3 * SMB + e`` estimated over the same window and ``MKTRF_DM`` is
        ``MKTRF`` minus its window mean. JKP: ``coskew_21d``, Table 8 p. 29.

    Implementation notes:
        The PDF only says "Let e_t be defined as described here"; the residual
        ``e_t`` is the Fama-French 3-factor residual of Section 8 (the same
        notation used for ``ivol_ff3_zd``), and this is the assumption made.
        Following the changelog rule for the FF3 characteristics, at least 15 of
        the 21 rows must be valid. Means are taken over the valid rows. The
        regression is solved per rolling window with the normal equations.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, ``smb``, ``hml``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``coskew_21d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'mktrf', 'smb', 'hml', 'rf'})
    result = prepare_daily(data)
    excess = _excess_return(result).to_numpy(dtype='float64')
    factors = np.column_stack(
        [numeric_column(result, name).to_numpy(dtype='float64')
         for name in ('mktrf', 'hml', 'smb')]
    )
    signal = np.full(len(result), np.nan)
    for rows in result.groupby('ticker', sort=False).indices.values():
        if len(rows) < _COSKEW_WINDOW:
            continue
        signal[rows[_COSKEW_WINDOW - 1:]] = _rolling_coskewness(
            excess[rows], factors[rows]
        )
    result['coskew_21d'] = signal
    return drop_invalid_factor(result, 'coskew_21d')


def net_debt_issuance_to_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical net debt issuance to assets factor - Bradshaw, Richardson, and Sloan (2006).

    Construction:
        ``DBNETIS* / AT*``, with ``DBNETIS* = DLTNETIS* + DSTNETIS*`` where only
        one of the two needs to be present. ``DLTNETIS* = DLTIS - DLTR`` (one of
        the two suffices), else the one-year change in ``DLTT``;
        ``DSTNETIS* = DLCCH``, else the one-year change in ``DLC``.
        JKP: ``dbnetis_at``, Table 6 p. 19 (Table 5 p. 12).

    Implementation notes:
        Table 5 also lists ``LTDCH`` as a fallback for ``DLTNETIS*``, but it is
        an annual-only Compustat item with no quarterly counterpart, so that step
        is skipped and the chain goes straight to the one-year change in
        ``DLTT``. The balance-sheet fallbacks (change in ``DLTT`` or ``DLC``)
        apply when the four-quarter flow sum is unavailable. Missing or
        non-positive assets leave the signal missing.

    Required cached columns:
        ``ticker``, ``period_end``, ``debt_issuance``, ``debt_repayment``,
        ``short_term_debt_change``, ``long_term_debt``, ``short_term_debt``, and
        ``total_assets``.

    Point-in-time handling:
        Flows are discrete quarterly amounts summed over four unique fiscal
        quarters; stocks use the latest value and its value four quarters
        earlier. The first valid signal needs four quarters of flows (or five
        quarters of balance sheets).

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``dbnetis_at`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'debt_issuance', 'debt_repayment',
            'short_term_debt_change', 'long_term_debt', 'short_term_debt',
            'total_assets',
        },
    )
    result = data.copy()
    issuance = numeric_column(result, 'debt_issuance')
    repayment = numeric_column(result, 'debt_repayment').abs()
    issuance_net = (issuance.fillna(0.0) - repayment.fillna(0.0)).where(
        issuance.notna() | repayment.notna()
    )
    result['_long_flow'] = issuance_net
    result['_short_flow'] = numeric_column(result, 'short_term_debt_change')
    long_term = calculate_trailing_sum(result, '_long_flow', quarters=4)
    short_term = calculate_trailing_sum(result, '_short_flow', quarters=4)
    result = result.drop(columns=['_long_flow', '_short_flow'])
    long_debt = numeric_column(result, 'long_term_debt')
    short_debt = numeric_column(result, 'short_term_debt')
    long_term = long_term.fillna(
        long_debt - lag_quarterly_values(result, long_debt, quarters=4)
    )
    short_term = short_term.fillna(
        short_debt - lag_quarterly_values(result, short_debt, quarters=4)
    )
    net_issuance = (long_term.fillna(0.0) + short_term.fillna(0.0)).where(
        long_term.notna() | short_term.notna()
    )
    assets = numeric_column(result, 'total_assets')
    result['dbnetis_at'] = net_issuance / assets.where(assets.gt(0))
    return drop_invalid_factor(result, 'dbnetis_at')


def short_term_investments_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in short-term investments factor - Richardson, Sloan, Soliman, and Tuna (2005).

    Construction:
        ``(IVST(t) - IVST(t-12)) / AT(t)``, with ``IVST`` short-term investments.
        JKP: ``sti_gr1a``, Table 6 p. 23.

    Implementation notes:
        Missing ``IVST`` is left missing rather than set to zero, as the PDF
        states no fill rule. The PDF divides by ``AT`` here (no star); the cached
        ``total_assets`` is used.

    Required cached columns:
        ``ticker``, ``period_end``, ``short_term_investments``, and ``total_assets``.

    Point-in-time handling:
        The latest balance sheet is compared with the one four unique fiscal
        quarters earlier and scaled by the latest total assets. The first valid
        signal needs five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``sti_gr1a`` factor column.
    """
    return _balance_sheet_change(data, 'short_term_investments', 'sti_gr1a')


def taxable_income_to_book_income(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical taxable income to book income factor - Lev and Nissim (2004).

    Construction:
        ``PI* / NIX*``, the trailing four-quarter pre-tax income over net income
        including extraordinary items. ``PI*`` is ``PI``, else ``EBIT* - XINT +
        SPI + NOPI`` with missing ``SPI`` and ``NOPI`` set to zero.
        JKP: ``pi_nix``, Table 6 p. 24.

    Implementation notes:
        ``PI`` is taken from ``pretax_income``; the fallback is applied per
        quarter before the four-quarter sum, with ``operating_income`` as
        ``EBIT*``. ``NIX*`` is ``net_income`` (Compustat ``NIQ``, which includes
        extraordinary items). The signal is missing when ``NIX*`` is zero. The
        PDF states no sign restriction, so ratios with a negative denominator
        are kept.

    Required cached columns:
        ``ticker``, ``period_end``, ``pretax_income``, ``operating_income``,
        ``interest_expense``, ``special_items``, ``nonoperating_income``, and
        ``net_income``.

    Point-in-time handling:
        Both flows are summed over four unique fiscal quarters of the latest
        filings. The first valid signal needs four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``pi_nix`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'pretax_income', 'operating_income',
            'interest_expense', 'special_items', 'nonoperating_income',
            'net_income',
        },
    )
    result = data.copy()
    fallback = (
        numeric_column(result, 'operating_income')
        - numeric_column(result, 'interest_expense')
        + numeric_column(result, 'special_items').fillna(0.0)
        + numeric_column(result, 'nonoperating_income').fillna(0.0)
    )
    result['_pretax'] = numeric_column(result, 'pretax_income').fillna(fallback)
    pretax = calculate_trailing_sum(result, '_pretax', quarters=4)
    result = result.drop(columns=['_pretax'])
    net_income = calculate_trailing_sum(result, 'net_income', quarters=4)
    result['pi_nix'] = pretax / net_income.where(net_income.ne(0))
    return drop_invalid_factor(result, 'pi_nix')


def annual_seasonality_years_two_to_five(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical years 2-5 annual seasonality factor - Heston and Sadka (2008).

    Construction:
        Average return over the annual lags of years ``t-2`` to ``t-5``, i.e. the
        mean of the monthly returns ``RI(t-24)``, ``RI(t-36)``, ``RI(t-48)`` and
        ``RI(t-60)``. JKP: ``seas_2_5an``, Table 7 p. 28.

    Implementation notes:
        The return of month ``t-n`` is ``P(t-n) / P(t-n-1) - 1`` on adjusted
        closes at calendar-month lags, the same convention as
        ``annual_seasonality_year_one``. All four lags are required. The
        monthly-return lag helper duplicates the one used by that function, so it
        belongs in ``utils.py`` if a third module needs it.

    Required cached columns:
        ``ticker``, ``date``, and ``adjusted_close``.

    Point-in-time handling:
        Uses prices from the latest trading date on or before each calendar-month
        lag, never a later one. The first valid signal needs 61 months of price
        history.

    Args:
        data (pd.DataFrame): Daily price data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``seas_2_5an`` factor column.
    """
    return _annual_seasonality(data, 2, 5, 'seas_2_5an')


def annual_seasonality_years_six_to_ten(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical years 6-10 annual seasonality factor - Heston and Sadka (2008).

    Construction:
        Average return over the annual lags of years ``t-6`` to ``t-10``, i.e. the
        mean of the monthly returns ``RI(t-72)``, ``RI(t-84)``, ``RI(t-96)``,
        ``RI(t-108)`` and ``RI(t-120)``. JKP: ``seas_6_10an``, Table 7 p. 28.

    Implementation notes:
        Same month-return convention as ``annual_seasonality_years_two_to_five``.
        All five lags are required. The longest lag is 10 years of the roughly
        24-year price cache, so the first valid signals appear about 10 years
        after the start of the cache.

    Required cached columns:
        ``ticker``, ``date``, and ``adjusted_close``.

    Point-in-time handling:
        Uses prices from the latest trading date on or before each calendar-month
        lag, never a later one. The first valid signal needs 121 months of price
        history.

    Args:
        data (pd.DataFrame): Daily price data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``seas_6_10an`` factor column.
    """
    return _annual_seasonality(data, 6, 10, 'seas_6_10an')


def _annual_seasonality(
    data: pd.DataFrame,
    first_year: int,
    last_year: int,
    column: str,
) -> pd.DataFrame:
    """Average the monthly returns at annual lags ``first_year`` to ``last_year``.

    Args:
        data (pd.DataFrame): Daily price data containing ``ticker``, ``date`` and
            ``adjusted_close``.
        first_year (int): First annual lag, in years.
        last_year (int): Last annual lag, in years (inclusive).
        column (str): Name of the signal column.

    Returns:
        pd.DataFrame: Copy of the data with the non-null signal column.
    """
    require_columns(data, {'ticker', 'date', 'adjusted_close'})
    result = prepare_prices(data)
    price = result['adjusted_close']
    returns = [
        lag_by_months(result, price, 12 * year)
        / lag_by_months(result, price, 12 * year + 1)
        - 1
        for year in range(first_year, last_year + 1)
    ]
    result[column] = pd.concat(returns, axis=1).mean(axis=1, skipna=False)
    return drop_invalid_factor(result, column)


def _balance_sheet_change(data: pd.DataFrame, item: str, column: str) -> pd.DataFrame:
    """Calculate a one-year balance-sheet item change scaled by total assets.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``total_assets`` and ``item``.
        item (str): Balance-sheet column.
        column (str): Name of the signal column.

    Returns:
        pd.DataFrame: Copy of the data with the non-null signal column.
    """
    require_columns(data, {'ticker', 'period_end', item, 'total_assets'})
    result = data.copy()
    values = numeric_column(result, item)
    assets = numeric_column(result, 'total_assets')
    change = values - lag_quarterly_values(result, values, quarters=4)
    result[column] = change / assets.where(assets.gt(0))
    return drop_invalid_factor(result, column)


def _rolling_coskewness(excess: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Compute rolling 21-row coskewness for one ticker.

    Args:
        excess (np.ndarray): Daily excess returns, shape ``(rows,)``.
        factors (np.ndarray): Daily ``MKTRF, HML, SMB``, shape ``(rows, 3)``.

    Returns:
        np.ndarray: Coskewness for each row from the 21st onward, ``NaN`` where
            fewer than 15 rows in the window are valid or the fit is singular.
    """
    y = sliding_window_view(excess, _COSKEW_WINDOW)
    x = sliding_window_view(factors, _COSKEW_WINDOW, axis=0).transpose(0, 2, 1)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=2)
    count = valid.sum(axis=1)
    out = np.full(len(y), np.nan)
    for start in range(0, len(y), _BATCH_WINDOWS):
        block = slice(start, start + _BATCH_WINDOWS)
        weight = valid[block]
        y_block = np.where(weight, y[block], 0.0)
        x_block = np.where(weight[:, :, None], x[block], 0.0)
        design = np.concatenate(
            [weight[:, :, None].astype('float64'), x_block], axis=2
        )
        n = count[block].astype('float64')
        enough = count[block] >= _COSKEW_MINIMUM
        gram = np.einsum('wij,wik->wjk', design, design)
        moment = np.einsum('wij,wi->wj', design, y_block)
        gram[~enough] = np.eye(design.shape[2])
        try:
            beta = np.linalg.solve(gram, moment[:, :, None])[:, :, 0]
            fitted_ok = np.ones(len(beta), dtype=bool)
        except np.linalg.LinAlgError:
            beta = np.full_like(moment, np.nan)
            fitted_ok = np.zeros(len(beta), dtype=bool)
            for row in np.flatnonzero(enough):
                try:
                    beta[row] = np.linalg.solve(gram[row], moment[row])
                    fitted_ok[row] = True
                except np.linalg.LinAlgError:
                    continue
        residual = y_block - np.einsum('wij,wj->wi', design, beta)
        residual = np.where(weight, residual, 0.0)
        safe_n = np.where(enough, n, np.nan)
        market = np.where(weight, x[block][:, :, 0], 0.0)
        demeaned = np.where(
            weight, market - (market.sum(axis=1) / safe_n)[:, None], 0.0
        )
        numerator = (residual * demeaned**2).sum(axis=1) / safe_n
        residual_scale = np.sqrt((residual**2).sum(axis=1) / safe_n)
        market_scale = (demeaned**2).sum(axis=1) / safe_n
        with np.errstate(divide='ignore', invalid='ignore'):
            value = numerator / (residual_scale * market_scale)
        value[~(enough & fitted_ok)] = np.nan
        out[block] = value
    return out


__all__ = [
    'annual_seasonality_years_six_to_ten',
    'annual_seasonality_years_two_to_five',
    'coskewness',
    'market_correlation',
    'net_debt_issuance_to_assets',
    'short_term_investments_change',
    'taxable_income_to_book_income',
]
