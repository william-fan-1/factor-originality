"""Implement low risk factors."""

import numpy as np
import pandas as pd

from modules.factors.utils import (
    calculate_quarterly_rolling_stats,
    drop_invalid_factor,
    numeric_column,
    prepare_daily,
    require_columns,
)

_BATCH_ROWS = 500_000


def market_beta_60m(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 60-month CAPM beta factor - Fama and MacBeth (1973).

    Construction:
        ``beta = COVAR_60M(RET, MKTRF) / VARC_60M(MKTRF)`` over monthly returns.
        JKP: ``beta_60m``, Table 7 p. 29.

    Implementation notes:
        The PDF writes ``RET*`` (not ``RET_EXC*``) in the covariance, so the raw
        monthly stock return is used. Monthly stock returns are the month-end
        ratios of ``adjusted_close`` (a total-return index); the monthly
        market excess return compounds the Fama-French daily ``mktrf + rf`` and
        subtracts the compounded ``rf``. The PDF states no minimum number of
        observations, so all 60 consecutive months are required.

    Required cached columns:
        ``ticker``, ``date``, ``adjusted_close``, ``mktrf``, and ``rf``.

    Point-in-time handling:
        A signal on day ``t`` in month ``M`` uses the 60 completed months ending
        in ``M-1``; the current partial month is never used. The first valid
        signal needs 61 months of price history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``beta_60m`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'adjusted_close', 'mktrf', 'rf'})
    result = prepare_daily(data)
    month = result['date'].dt.to_period('M').rename('month')
    months = pd.period_range(month.min(), month.max(), freq='M')

    month_end_price = (
        numeric_column(result, 'adjusted_close')
        .groupby([result['ticker'], month])
        .last()
        .unstack(0)
        .reindex(months)
    )
    stock_return = month_end_price / month_end_price.shift(1) - 1

    market_days = result.drop_duplicates('date')
    market_month = market_days['date'].dt.to_period('M')
    log_growth = pd.DataFrame(
        {
            'market': np.log1p(
                numeric_column(market_days, 'mktrf') + numeric_column(market_days, 'rf')
            ),
            'risk_free': np.log1p(numeric_column(market_days, 'rf')),
        }
    )
    # A month is valid only when every trading day has a factor observation.
    monthly = log_growth.groupby(market_month).agg(lambda s: s.sum(min_count=len(s)))
    market_excess = (np.expm1(monthly['market']) - np.expm1(monthly['risk_free'])).reindex(months)

    covariance = stock_return.rolling(60, min_periods=60).cov(market_excess)
    variance = market_excess.rolling(60, min_periods=60).var()
    beta = covariance.div(variance, axis=0).shift(1)

    month_position = months.get_indexer(month)
    ticker_position = beta.columns.get_indexer(result['ticker'])
    found = (month_position >= 0) & (ticker_position >= 0)
    values = np.full(len(result), np.nan)
    values[found] = beta.to_numpy()[month_position[found], ticker_position[found]]
    result['beta_60m'] = values
    return drop_invalid_factor(result, 'beta_60m')


def betting_against_beta(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical Frazzini-Pedersen market beta factor - Frazzini and Pedersen (2014).

    Construction:
        ``beta = CORR_1260d * RVOL_252d / MKTVOL_252d``, where ``CORR_1260d`` is the
        correlation over 1260 days of three-day overlapping excess returns
        (``RET_EXC_t + RET_EXC_t-1 + RET_EXC_t-2``) with three-day overlapping
        market excess returns, ``RVOL_252d`` is the 252-day standard deviation
        of daily ``RET_EXC`` and ``MKTVOL_252d`` that of daily ``MKTRF``.
        JKP: ``betabab_1260d``, Table 8 p. 30.

    Implementation notes:
        ``RET_EXC = ret - rf`` with CRSP's daily holding-period return. The PDF
        states no minimum number of observations, so full windows of valid
        returns are required (1260 rows for the correlation, 252 for each
        volatility).

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding trading rows of each ticker. The
        first valid signal needs 1262 trading days of history (about five
        years); the cache carries two years of pre-period prices.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``betabab_1260d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'mktrf', 'rf'})
    result = prepare_daily(data)
    excess = _excess_return(result)
    market = numeric_column(result, 'mktrf')
    ticker = result['ticker']
    stock_3d = sum(excess.groupby(ticker, sort=False).shift(lag) for lag in range(3))
    market_3d = sum(market.groupby(ticker, sort=False).shift(lag) for lag in range(3))

    correlation = _rolling_correlation(result, stock_3d, market_3d, 1260)
    stock_volatility = _rolling_volatility(result, excess, 252)
    market_volatility = _rolling_volatility(result, market, 252)
    result['betabab_1260d'] = correlation * stock_volatility / market_volatility
    return drop_invalid_factor(result, 'betabab_1260d')


def downside_beta(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical downside beta factor - Ang, Chen, and Xing (2006).

    Construction:
        ``RET_EXC_t = b0 + b1 * MKTRF_t + e_t`` over the last 252 days, restricted
        to days with ``MKTRF_t < 0``; the factor is ``b1``.
        JKP: ``betadown_252d``, Section 8 p. 36.

    Implementation notes:
        ``RET_EXC = ret - rf`` with CRSP's daily holding-period return. The PDF
        gives no minimum number of observations; the full 252-row window of
        valid returns is required, and a slope needs at least two negative-market
        days with distinct ``mktrf``.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 251 trading rows of each ticker.
        The first valid signal needs 252 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``betadown_252d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'mktrf', 'rf'})
    result = prepare_daily(data)
    excess = _excess_return(result)
    market = numeric_column(result, 'mktrf')
    moments = _window_moments(result, excess, [market], 252, subset=market.lt(0))
    _, matrix, cross = _covariances(moments)
    complete = moments['observed'].eq(252) & moments['n'].ge(2)
    result['betadown_252d'] = (cross[0] / matrix[0][0]).where(complete)
    return drop_invalid_factor(result, 'betadown_252d')


def idiosyncratic_volatility_capm_21d(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the 21-day idiosyncratic volatility from the CAPM.

    Construction:
        ``RET_EXC_t = b0 + b1 * MKTRF_t + e_t`` over 21 days; the factor is the
        standard deviation of the window's residuals.
        JKP: ``ivol_capm_21d``, Section 8 p. 36.

    Implementation notes:
        No original citation listed in JKP Table 9. ``RET_EXC = ret - rf`` with
        CRSP's daily holding-period return. The residual standard deviation
        uses the ``n - 1`` divisor (``VARC``, Table 4). The PDF states no
        minimum number of observations for this variable, so all 21 rows must
        be valid (the 15-observation rule in the changelog covers only the
        Fama-French and HXZ variants).

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ivol_capm_21d`` factor column.
    """
    return _idiosyncratic_volatility(data, ['mktrf'], 21, 21, 'ivol_capm_21d')


def idiosyncratic_volatility_capm_252d(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 252-day CAPM idiosyncratic volatility factor - Ali, Hwang, and Trombley (2003).

    Construction:
        ``RET_EXC_t = b0 + b1 * MKTRF_t + e_t`` over 252 days; the factor is the
        standard deviation of the window's residuals.
        JKP: ``ivol_capm_252d``, Section 8 p. 36.

    Implementation notes:
        ``RET_EXC = ret - rf`` with CRSP's daily holding-period return. The
        residual standard deviation uses the ``n - 1`` divisor (``VARC``,
        Table 4). The PDF states no minimum number of observations, so all 252
        rows must be valid.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 251 trading rows of each ticker. The
        first valid signal needs 252 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ivol_capm_252d`` factor column.
    """
    return _idiosyncratic_volatility(data, ['mktrf'], 252, 252, 'ivol_capm_252d')


def idiosyncratic_volatility_ff3_21d(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 21-day Fama-French idiosyncratic volatility factor - Ang, Hodrick, Xing, and Zhang (2006).

    Construction:
        ``RET_EXC_t = b0 + b1 * MKTRF_t + b2 * HML_t + b3 * SMB_t + e_t`` over 21
        days; the factor is the standard deviation of the window's residuals.
        JKP: ``ivol_ff3_21d``, Section 8 p. 36.

    Implementation notes:
        ``RET_EXC = ret - rf`` with CRSP's daily holding-period return. The
        residual standard deviation uses the ``n - 1`` divisor (``VARC``,
        Table 4). Following the PDF changelog (01-25-2021), at least 15 valid
        observations in the 21-row window are required. ``smb`` and ``hml``
        are the Fama-French daily factors from WRDS.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, ``smb``, ``hml``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ivol_ff3_21d`` factor column.
    """
    return _idiosyncratic_volatility(
        data, ['mktrf', 'hml', 'smb'], 21, 15, 'ivol_ff3_21d'
    )


def operating_cash_flow_volatility(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical cash flow volatility factor - Huang (2009).

    Construction:
        ``sigma_16Q(OCF_QTR / SALE_QTR)``, the standard deviation of the quarterly
        operating-cash-flow-to-sales ratio over the last 16 quarters.
        JKP: ``ocfq_saleq_std``, Table 6 p. 24.

    Implementation notes:
        The standard deviation uses the ``n - 1`` divisor (``VARC``, Table 4)
        and requires all 16 quarters. Quarters with non-positive sales have no
        ratio. ``operating_cash_flow`` is the discrete quarterly value derived
        from Compustat's year-to-date figure.

    Required cached columns:
        ``ticker``, ``period_end``, ``operating_cash_flow``, and ``revenue``.

    Point-in-time handling:
        The ratio is formed for each unique fiscal quarter available as of the
        row's filing date, and the 16 most recent quarters (including the
        latest) are used. The first valid signal needs 16 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ocfq_saleq_std`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'operating_cash_flow', 'revenue'})
    result = data.copy()
    sales = numeric_column(result, 'revenue')
    ratio = numeric_column(result, 'operating_cash_flow') / sales.where(sales.gt(0))
    result['ocfq_saleq_std'] = calculate_quarterly_rolling_stats(
        result, ratio, quarters=16
    )['std']
    return drop_invalid_factor(result, 'ocfq_saleq_std')


def maximum_daily_return(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical maximum daily return factor - Bali, Cakici, and Whitelaw (2011).

    Construction:
        ``RMAX1 = max(RET)`` over the last 21 trading days.
        JKP: ``rmax1_21d``, Table 7 p. 29.

    Implementation notes:
        ``RET`` is CRSP's daily holding-period return (including dividends). All
        21 rows must have a return.

    Required cached columns:
        ``ticker``, ``date``, and ``ret``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rmax1_21d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret'})
    result = prepare_daily(data)
    result['rmax1_21d'] = _rolling_top_mean(result, numeric_column(result, 'ret'), 21, 1)
    return drop_invalid_factor(result, 'rmax1_21d')


def highest_five_day_return(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical highest five days of return factor - Bali, Brown, and Tang (2017).

    Construction:
        ``RMAX5 = (1/5) * sum of the five largest RET`` over the last 21 trading days.
        JKP: ``rmax5_21d``, Table 7 p. 29.

    Implementation notes:
        ``RET`` is CRSP's daily holding-period return (including dividends). All
        21 rows must have a return.

    Required cached columns:
        ``ticker``, ``date``, and ``ret``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rmax5_21d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret'})
    result = prepare_daily(data)
    result['rmax5_21d'] = _rolling_top_mean(result, numeric_column(result, 'ret'), 21, 5)
    return drop_invalid_factor(result, 'rmax5_21d')


def return_volatility(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 21-day return volatility factor - Ang, Hodrick, Xing, and Zhang (2006).

    Construction:
        ``RVOL = sigma_21D(RET_EXC)``, the standard deviation of daily excess
        returns over the last 21 trading days.
        JKP: ``rvol_21d``, Table 7 p. 29.

    Implementation notes:
        ``RET_EXC = ret - rf`` with CRSP's daily holding-period return and the
        Fama-French daily risk-free rate. The standard deviation uses the
        ``n - 1`` divisor (``VARC``, Table 4) and requires all 21 rows.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rvol_21d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'rf'})
    result = prepare_daily(data)
    result['rvol_21d'] = _rolling_volatility(result, _excess_return(result), 21)
    return drop_invalid_factor(result, 'rvol_21d')


def share_turnover(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 126-day share turnover factor - Datar, Naik, and Radcliffe (1998).

    Construction:
        ``TURNOVER = mean_126D(TVOL / SHARES)``, the average daily share volume
        scaled by shares outstanding over the last 126 trading days.
        JKP: ``turnover_126d``, Table 8 p. 30.

    Implementation notes:
        The PDF scales shares by 1,000,000 because CRSP reports them in
        different units; the cached ``volume`` and ``shares_outstanding`` are
        both in shares, so no scaling is applied (a constant factor does not
        change the ranking). All 126 rows must be valid.

    Required cached columns:
        ``ticker``, ``date``, ``volume``, and ``shares_outstanding``.

    Point-in-time handling:
        Uses only the current and preceding 125 trading rows of each ticker. The
        first valid signal needs 126 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``turnover_126d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'volume', 'shares_outstanding'})
    result = prepare_daily(data)
    result['turnover_126d'] = _mean_turnover(result, 126)
    return drop_invalid_factor(result, 'turnover_126d')


def zero_trades_1m(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical one-month zero trades factor - Liu (2006).

    Construction:
        ``Zero trades = number of zero-volume days in the last 21 trading days``,
        with ties broken by turnover (see Implementation notes).
        JKP: ``zero_trades_21d``, Table 8 p. 30.

    Implementation notes:
        The PDF says equal counts are decided by ``turnover_zd`` "following
        Liu (2006)" without giving a formula. Liu (2006) ranks lower-turnover
        stocks as more illiquid, so ``0.5 / (1 + mean turnover)`` (strictly
        between 0 and 0.5, decreasing in turnover) is added to the integer
        count. This only reorders firms with the same count. A zero day is
        ``volume == 0``; all 21 rows need a volume.

    Required cached columns:
        ``ticker``, ``date``, ``volume``, and ``shares_outstanding``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``zero_trades_21d`` factor column.
    """
    return _zero_trades(data, 21, 'zero_trades_21d')


def zero_trades_6m(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical six-month zero trades factor - Liu (2006).

    Construction:
        ``Zero trades = number of zero-volume days in the last 126 trading days``,
        with ties broken by turnover (see Implementation notes).
        JKP: ``zero_trades_126d``, Table 8 p. 30.

    Implementation notes:
        See ``zero_trades_1m``: ``0.5 / (1 + mean turnover)`` over the same
        window breaks ties toward lower turnover. All 126 rows need a volume.

    Required cached columns:
        ``ticker``, ``date``, ``volume``, and ``shares_outstanding``.

    Point-in-time handling:
        Uses only the current and preceding 125 trading rows of each ticker. The
        first valid signal needs 126 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``zero_trades_126d`` factor column.
    """
    return _zero_trades(data, 126, 'zero_trades_126d')


def zero_trades_12m(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical twelve-month zero trades factor - Liu (2006).

    Construction:
        ``Zero trades = number of zero-volume days in the last 252 trading days``,
        with ties broken by turnover (see Implementation notes).
        JKP: ``zero_trades_252d``, Table 8 p. 30.

    Implementation notes:
        See ``zero_trades_1m``: ``0.5 / (1 + mean turnover)`` over the same
        window breaks ties toward lower turnover. All 252 rows need a volume.

    Required cached columns:
        ``ticker``, ``date``, ``volume``, and ``shares_outstanding``.

    Point-in-time handling:
        Uses only the current and preceding 251 trading rows of each ticker. The
        first valid signal needs 252 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``zero_trades_252d`` factor column.
    """
    return _zero_trades(data, 252, 'zero_trades_252d')


def _excess_return(data: pd.DataFrame) -> pd.Series:
    """Calculate daily excess returns, ``ret - rf``.

    Args:
        data (pd.DataFrame): Daily panel with ``ret`` and ``rf``.

    Returns:
        pd.Series: Excess returns aligned to ``data``.
    """
    return numeric_column(data, 'ret') - numeric_column(data, 'rf')


def _window_sum(data: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    """Sum the last ``window`` rows of each ticker.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        values (pd.Series): Finite values aligned to ``data`` (no ``NaN``).
        window (int): Number of trailing rows, including the current one.

    Returns:
        pd.Series: Window sums, ``NaN`` until a ticker has ``window`` rows.
    """
    ticker = data['ticker']
    cumulative = values.groupby(ticker, sort=False).cumsum()
    earlier = cumulative.groupby(ticker, sort=False).shift(window).fillna(0.0)
    position = data.groupby('ticker', sort=False).cumcount()
    return (cumulative - earlier).where(position >= window - 1)


def _window_moments(
    data: pd.DataFrame,
    y: pd.Series,
    xs: list[pd.Series],
    window: int,
    subset: pd.Series | None = None,
) -> dict:
    """Compute trailing-window raw moments of ``y`` and regressors ``xs``.

    Rows with a missing ``y`` or regressor are excluded from every sum.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        y (pd.Series): Dependent variable aligned to ``data``.
        xs (list[pd.Series]): Regressors aligned to ``data``.
        window (int): Number of trailing rows, including the current one.
        subset (pd.Series | None): Optional boolean mask restricting the rows
            that enter the moments; ``observed`` still counts every valid row.

    Returns:
        dict: ``observed`` (valid rows in the window), ``n`` (rows used),
            ``sy``, ``syy``, ``sx`` (list), ``sxx`` (dict keyed by index pair)
            and ``sxy`` (list), all as window sums.
    """
    valid = y.notna()
    for x in xs:
        valid &= x.notna()
    used = valid if subset is None else valid & subset.fillna(False)

    def total(values: pd.Series) -> pd.Series:
        return _window_sum(data, values.where(used, 0.0).fillna(0.0), window)

    return {
        'observed': _window_sum(data, valid.astype(float), window),
        'n': _window_sum(data, used.astype(float), window),
        'sy': total(y),
        'syy': total(y * y),
        'sx': [total(x) for x in xs],
        'sxx': {
            (i, j): total(xs[i] * xs[j])
            for i in range(len(xs))
            for j in range(i, len(xs))
        },
        'sxy': [total(x * y) for x in xs],
    }


def _covariances(moments: dict) -> tuple[pd.Series, list[list[pd.Series]], list[pd.Series]]:
    """Convert window moments to ``n - 1`` variances and covariances.

    Args:
        moments (dict): Output of ``_window_moments``.

    Returns:
        tuple: ``var(y)``, the regressor covariance matrix as nested lists of
            series, and ``cov(x_i, y)`` as a list of series.
    """
    n = moments['n'].where(moments['n'] > 1)
    var_y = (moments['syy'] - moments['sy'] ** 2 / n) / (n - 1)
    count = len(moments['sx'])
    matrix = [[None] * count for _ in range(count)]
    for (i, j), total in moments['sxx'].items():
        value = (total - moments['sx'][i] * moments['sx'][j] / n) / (n - 1)
        matrix[i][j] = matrix[j][i] = value
    cross = [
        (moments['sxy'][i] - moments['sx'][i] * moments['sy'] / n) / (n - 1)
        for i in range(count)
    ]
    return var_y, matrix, cross


def _explained_variance(matrix: list[list[pd.Series]], cross: list[pd.Series]) -> pd.Series:
    """Compute ``c' S^-1 c``, the variance of ``y`` explained by the regressors.

    Args:
        matrix (list[list[pd.Series]]): Regressor covariance matrix.
        cross (list[pd.Series]): Covariances of each regressor with ``y``.

    Returns:
        pd.Series: Explained variance, ``NaN`` where the matrix is singular or
            any input is missing.
    """
    index = cross[0].index
    sigma = np.stack(
        [np.stack([matrix[i][j].to_numpy() for j in range(len(cross))], axis=1)
         for i in range(len(cross))],
        axis=1,
    )
    vector = np.stack([c.to_numpy() for c in cross], axis=1)
    explained = np.full(len(index), np.nan)
    usable = np.isfinite(sigma).all(axis=(1, 2)) & np.isfinite(vector).all(axis=1)
    rows = np.flatnonzero(usable)
    for start in range(0, len(rows), _BATCH_ROWS):
        batch = rows[start:start + _BATCH_ROWS]
        try:
            solved = np.linalg.solve(sigma[batch], vector[batch][:, :, None])[:, :, 0]
            explained[batch] = (solved * vector[batch]).sum(axis=1)
        except np.linalg.LinAlgError:
            for row in batch:
                try:
                    solved = np.linalg.solve(sigma[row], vector[row])
                    explained[row] = solved @ vector[row]
                except np.linalg.LinAlgError:
                    continue
    return pd.Series(explained, index=index)


def _idiosyncratic_volatility(
    data: pd.DataFrame,
    factor_columns: list[str],
    window: int,
    minimum: int,
    column: str,
) -> pd.DataFrame:
    """Compute the rolling residual standard deviation of an excess-return regression.

    Args:
        data (pd.DataFrame): Daily panel with ``ret``, ``rf`` and the factor columns.
        factor_columns (list[str]): Factor-return regressors.
        window (int): Trailing rows in each regression.
        minimum (int): Minimum valid observations within the window.
        column (str): Name of the signal column.

    Returns:
        pd.DataFrame: Copy of the data with the non-null signal column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'rf', *factor_columns})
    result = prepare_daily(data)
    regressors = [numeric_column(result, name) for name in factor_columns]
    moments = _window_moments(result, _excess_return(result), regressors, window)
    var_y, matrix, cross = _covariances(moments)
    residual = (var_y - _explained_variance(matrix, cross)).where(
        moments['n'] >= max(minimum, len(regressors) + 2)
    )
    result[column] = np.sqrt(residual.clip(lower=0.0))
    return drop_invalid_factor(result, column)


def _rolling_volatility(data: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    """Calculate the trailing ``n - 1`` standard deviation requiring a full valid window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        values (pd.Series): Daily observations aligned to ``data``.
        window (int): Number of trailing rows.

    Returns:
        pd.Series: Standard deviation, ``NaN`` unless all ``window`` rows are valid.
    """
    moments = _window_moments(data, values, [], window)
    variance, _, _ = _covariances(moments)
    return np.sqrt(variance.clip(lower=0.0)).where(moments['observed'].eq(window))


def _rolling_correlation(
    data: pd.DataFrame,
    first: pd.Series,
    second: pd.Series,
    window: int,
) -> pd.Series:
    """Calculate the trailing correlation requiring a full valid window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        first (pd.Series): First variable aligned to ``data``.
        second (pd.Series): Second variable aligned to ``data``.
        window (int): Number of trailing rows.

    Returns:
        pd.Series: Correlation, ``NaN`` unless all ``window`` rows are valid.
    """
    moments = _window_moments(data, first, [second], window)
    var_first, matrix, cross = _covariances(moments)
    correlation = cross[0] / np.sqrt(var_first * matrix[0][0])
    return correlation.where(moments['observed'].eq(window))


def _rolling_top_mean(
    data: pd.DataFrame,
    values: pd.Series,
    window: int,
    count: int,
) -> pd.Series:
    """Average the ``count`` largest values in each trailing window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        values (pd.Series): Daily observations aligned to ``data``.
        window (int): Number of trailing rows.
        count (int): Number of largest values to average.

    Returns:
        pd.Series: Top-``count`` mean, ``NaN`` unless all ``window`` rows are valid.
    """
    array = values.to_numpy(dtype='float64')
    output = np.full(len(array), np.nan)
    for positions in data.groupby('ticker', sort=False).indices.values():
        series = array[positions]
        if len(series) < window:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(series, window)
        # NaN sorts last, so any missing value reaches the top slots and
        # makes the mean missing.
        top = np.sort(windows, axis=1)[:, -count:]
        output[positions[window - 1:]] = top.mean(axis=1)
    return pd.Series(output, index=data.index)


def _turnover(data: pd.DataFrame) -> pd.Series:
    """Calculate daily turnover, ``volume / shares_outstanding``.

    Args:
        data (pd.DataFrame): Panel with ``volume`` and ``shares_outstanding``.

    Returns:
        pd.Series: Daily turnover, ``NaN`` where shares are not positive.
    """
    shares = numeric_column(data, 'shares_outstanding')
    return numeric_column(data, 'volume') / shares.where(shares.gt(0))


def _mean_turnover(data: pd.DataFrame, window: int) -> pd.Series:
    """Calculate trailing mean turnover requiring a full valid window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        window (int): Number of trailing rows.

    Returns:
        pd.Series: Mean daily turnover, ``NaN`` unless all rows are valid.
    """
    turnover = _turnover(data)
    valid = turnover.notna()
    total = _window_sum(data, turnover.fillna(0.0), window)
    observed = _window_sum(data, valid.astype(float), window)
    return (total / window).where(observed.eq(window))


def _zero_trades(data: pd.DataFrame, window: int, column: str) -> pd.DataFrame:
    """Count zero-volume days over a window, breaking ties by turnover.

    Args:
        data (pd.DataFrame): Daily panel with ``volume`` and ``shares_outstanding``.
        window (int): Number of trailing rows.
        column (str): Name of the signal column.

    Returns:
        pd.DataFrame: Copy of the data with the non-null signal column.
    """
    require_columns(data, {'ticker', 'date', 'volume', 'shares_outstanding'})
    result = prepare_daily(data)
    volume = numeric_column(result, 'volume')
    zero_days = _window_sum(result, volume.eq(0).astype(float), window)
    observed = _window_sum(result, volume.notna().astype(float), window)
    tie_break = 0.5 / (1.0 + _mean_turnover(result, window))
    result[column] = (zero_days + tie_break).where(observed.eq(window))
    return drop_invalid_factor(result, column)


__all__ = [
    'betting_against_beta',
    'downside_beta',
    'highest_five_day_return',
    'idiosyncratic_volatility_capm_21d',
    'idiosyncratic_volatility_capm_252d',
    'idiosyncratic_volatility_ff3_21d',
    'market_beta_60m',
    'maximum_daily_return',
    'operating_cash_flow_volatility',
    'return_volatility',
    'share_turnover',
    'zero_trades_12m',
    'zero_trades_1m',
    'zero_trades_6m',
]
