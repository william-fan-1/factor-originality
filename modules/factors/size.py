"""Implement size factors."""

import numpy as np
import pandas as pd

from modules.factors.utils import (
    calculate_trailing_sum,
    drop_invalid_factor,
    numeric_column,
    prepare_daily,
    require_columns,
)

_WINDOW = 126


def amihud_illiquidity(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 126-day Amihud illiquidity factor - Amihud (2002).

    Construction:
        ``AMI = mean_126D(|RET| / DOLVOL) * 1000000``, with ``DOLVOL = |PRC| * TVOL``.
        JKP: ``ami_126d``, Table 7 p. 29.

    Implementation notes:
        ``RET`` is CRSP's daily holding-period return. Days with zero volume
        have an undefined ratio, and the PDF states no minimum number of
        observations, so a full window of 126 valid days is required.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``close``, and ``volume``.

    Point-in-time handling:
        Uses only the current and preceding 125 trading rows of each ticker. The
        first valid signal needs 126 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ami_126d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'close', 'volume'})
    result = prepare_daily(data)
    dollar_volume = _dollar_volume(result)
    ratio = numeric_column(result, 'ret').abs() / dollar_volume.where(dollar_volume.gt(0))
    result['ami_126d'] = _rolling_mean(result, ratio) * 1_000_000
    return drop_invalid_factor(result, 'ami_126d')


def dollar_trading_volume(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 126-day dollar trading volume factor - Brennan, Chordia, and Subrahmanyam (1998).

    Construction:
        ``DOLVOL = mean_126D(|PRC| * TVOL)``.
        JKP: ``dolvol_126d``, Table 8 p. 30.

    Implementation notes:
        A full window of 126 valid days is required, as the PDF states no
        minimum number of observations.

    Required cached columns:
        ``ticker``, ``date``, ``close``, and ``volume``.

    Point-in-time handling:
        Uses only the current and preceding 125 trading rows of each ticker. The
        first valid signal needs 126 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``dolvol_126d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'close', 'volume'})
    result = prepare_daily(data)
    result['dolvol_126d'] = _rolling_mean(result, _dollar_volume(result))
    return drop_invalid_factor(result, 'dolvol_126d')


def market_equity(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical market equity factor - Banz (1981).

    Construction:
        ``ME = |PRC| * SHARES``. JKP: ``market_equity``, Table 7 p. 28.

    Implementation notes:
        Uses the unadjusted close and shares outstanding (both in units), so the
        value is in dollars rather than JKP's millions; scaling does not change
        the ranking. Non-positive market equity is treated as missing.

    Required cached columns:
        ``close`` and ``shares_outstanding``.

    Point-in-time handling:
        Uses only the current row's price and shares. No history is needed.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``market_equity`` factor column.
    """
    require_columns(data, {'close', 'shares_outstanding'})
    result = data.copy()
    equity = _market_equity(result)
    result['market_equity'] = equity.where(equity.gt(0))
    return drop_invalid_factor(result, 'market_equity')


def price_per_share(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical price per share factor - Miller and Scholes (1982).

    Construction:
        ``PRC* = |PRC|``. JKP: ``prc``, Table 7 p. 28.

    Implementation notes:
        Uses the unadjusted close, as the PDF defines ``PRC*`` from CRSP's raw
        price (not split-adjusted). Non-positive prices are treated as missing.

    Required cached columns:
        ``close``.

    Point-in-time handling:
        Uses only the current row's price. No history is needed.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``prc`` factor column.
    """
    require_columns(data, {'close'})
    result = data.copy()
    price = numeric_column(result, 'close').abs()
    result['prc'] = price.where(price.gt(0))
    return drop_invalid_factor(result, 'prc')


def research_to_market(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical R&D-to-market factor - Chan, Lakonishok, and Sougiannis (2001).

    Construction:
        ``XRD(t) / ME(t)``, trailing four-quarter R&D over market equity.
        JKP: ``rd_me``, Table 6 p. 21.

    Implementation notes:
        Firms that report no R&D (missing, not zero) have no signal; a reported
        zero is kept. Market equity is the daily ``|close| * shares_outstanding``
        and non-positive values are missing.

    Required cached columns:
        ``ticker``, ``period_end``, ``research_and_development``, ``close``, and
        ``shares_outstanding``.

    Point-in-time handling:
        R&D is summed over four unique fiscal quarters of the latest filings and
        scaled by the same day's market equity. The first valid signal needs
        four quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time daily panel containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rd_me`` factor column.
    """
    require_columns(
        data,
        {'ticker', 'period_end', 'research_and_development', 'close', 'shares_outstanding'},
    )
    result = data.copy()
    result['_rd'] = numeric_column(result, 'research_and_development')
    research = calculate_trailing_sum(result, '_rd', quarters=4)
    result = result.drop(columns=['_rd'])
    equity = _market_equity(result)
    result['rd_me'] = research / equity.where(equity.gt(0))
    return drop_invalid_factor(result, 'rd_me')


def _market_equity(data: pd.DataFrame) -> pd.Series:
    """Calculate ``|close| * shares_outstanding``.

    Args:
        data (pd.DataFrame): Panel with ``close`` and ``shares_outstanding``.

    Returns:
        pd.Series: Market equity aligned to ``data``.
    """
    return numeric_column(data, 'close').abs() * numeric_column(data, 'shares_outstanding')


def _dollar_volume(data: pd.DataFrame) -> pd.Series:
    """Calculate daily dollar volume ``|close| * volume``.

    Args:
        data (pd.DataFrame): Panel with ``close`` and ``volume``.

    Returns:
        pd.Series: Dollar volume aligned to ``data``.
    """
    return numeric_column(data, 'close').abs() * numeric_column(data, 'volume')


def _rolling_mean(data: pd.DataFrame, values: pd.Series) -> pd.Series:
    """Calculate the trailing 126-row mean within each ticker, requiring a full valid window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted data with a fresh index.
        values (pd.Series): Daily observations aligned to ``data``.

    Returns:
        pd.Series: Mean over the last 126 rows, ``NaN`` unless all rows are valid.
    """
    mean = values.replace([np.inf, -np.inf], np.nan).groupby(
        data['ticker'], sort=False
    ).rolling(_WINDOW, min_periods=_WINDOW).mean()
    return mean.reset_index(level=0, drop=True).reindex(data.index)


__all__ = [
    'amihud_illiquidity',
    'dollar_trading_volume',
    'market_equity',
    'price_per_share',
    'research_to_market',
]
