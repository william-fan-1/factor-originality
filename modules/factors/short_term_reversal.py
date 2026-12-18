"""Implement short-term reversal factors."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from modules.factors.low_risk import (
    _excess_return,
    _rolling_top_mean,
    _rolling_volatility,
)
from modules.factors.utils import (
    drop_invalid_factor,
    numeric_column,
    prepare_daily,
    require_columns,
)

_WINDOW = 21
_FF3_MINIMUM = 15
_BATCH_WINDOWS = 200_000


def return_skewness(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 21-day total skewness factor - Bali, Engle, and Murray (2016).

    Construction:
        ``SKEW_21D(RET_EXC) = sum((X - mean)^3) / (21 * sigma^3)`` over the last
        21 days, with ``sigma`` the ``n - 1`` standard deviation (Table 4).
        JKP: ``rskew_21d``, Table 7 p. 29.

    Implementation notes:
        ``RET_EXC = ret - rf`` with CRSP's daily holding-period return. The PDF
        states no minimum number of observations, so a full window of 21 valid
        returns is required.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rskew_21d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'rf'})
    result = prepare_daily(data)
    excess = _excess_return(result).to_numpy(dtype='float64')
    signal = np.full(len(result), np.nan)
    for rows in result.groupby('ticker', sort=False).indices.values():
        if len(rows) < _WINDOW:
            continue
        windows = sliding_window_view(excess[rows], _WINDOW)
        deviation = windows - windows.mean(axis=1, keepdims=True)
        scale = np.sqrt((deviation**2).sum(axis=1) / (_WINDOW - 1))
        with np.errstate(divide='ignore', invalid='ignore'):
            signal[rows[_WINDOW - 1:]] = (deviation**3).sum(axis=1) / (_WINDOW * scale**3)
    result['rskew_21d'] = signal
    return drop_invalid_factor(result, 'rskew_21d')


def idiosyncratic_skewness_capm_21d(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 21-day CAPM idiosyncratic skewness factor.

    No original citation listed in JKP Table 9.

    Construction:
        ``SKEW_21D(eps)``, the skewness of the residuals of ``RET_EXC = b0 + b1 *
        MKTRF + eps`` estimated over the last 21 days.
        JKP: ``iskew_capm_21d``, Section 8 p. 36.

    Implementation notes:
        Skewness uses the Table 4 definition (``n - 1`` standard deviation, ``n``
        divisor on the cubed deviations). The PDF states no minimum for the CAPM
        version, so a full 21-row window is required, as in
        ``idiosyncratic_volatility_capm_21d``.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``iskew_capm_21d`` factor column.
    """
    return _idiosyncratic_skewness(data, ['mktrf'], _WINDOW, 'iskew_capm_21d')


def idiosyncratic_skewness_ff3_21d(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical 21-day Fama-French idiosyncratic skewness factor - Bali, Engle, and Murray (2016).

    Construction:
        ``SKEW_21D(e)``, the skewness of the residuals of ``RET_EXC = b0 + b1 *
        MKTRF + b2 * HML + b3 * SMB + e`` estimated over the last 21 days.
        JKP: ``iskew_ff3_21d``, Section 8 p. 36.

    Implementation notes:
        Skewness uses the Table 4 definition. Following the PDF changelog
        (01-25-2021), at least 15 valid observations in the 21-row window are
        required, as for ``idiosyncratic_volatility_ff3_21d``.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, ``mktrf``, ``smb``, ``hml``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding 20 trading rows of each ticker. The
        first valid signal needs 21 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``iskew_ff3_21d`` factor column.
    """
    return _idiosyncratic_skewness(
        data, ['mktrf', 'hml', 'smb'], _FF3_MINIMUM, 'iskew_ff3_21d'
    )


def highest_five_day_return_to_volatility(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical highest five days of return scaled by volatility factor - Asness, Frazzini, Gormsen, and Pedersen (2020).

    Construction:
        ``RMAX5_21d / RVOL_252d``: the mean of the five largest daily returns
        over 21 days divided by the 252-day standard deviation of daily
        ``RET_EXC``. JKP: ``rmax5_rvol_21d``, Table 8 p. 30.

    Implementation notes:
        ``RET`` is CRSP's daily holding-period return and ``RET_EXC = ret - rf``.
        Full valid windows are required for both parts (21 and 252 rows), using
        the same helpers as ``highest_five_day_return`` and ``return_volatility``.

    Required cached columns:
        ``ticker``, ``date``, ``ret``, and ``rf``.

    Point-in-time handling:
        Uses only the current and preceding trading rows of each ticker. The
        first valid signal needs 252 trading days of history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``rmax5_rvol_21d`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'rf'})
    result = prepare_daily(data)
    top = _rolling_top_mean(result, numeric_column(result, 'ret'), 21, 5)
    volatility = _rolling_volatility(result, _excess_return(result), 252)
    result['rmax5_rvol_21d'] = top / volatility.where(volatility.gt(0))
    return drop_invalid_factor(result, 'rmax5_rvol_21d')


def _idiosyncratic_skewness(
    data: pd.DataFrame,
    factor_columns: list[str],
    minimum: int,
    column: str,
) -> pd.DataFrame:
    """Compute the rolling skewness of residuals from a factor regression.

    Args:
        data (pd.DataFrame): Daily panel with ``ret``, ``rf`` and the factor columns.
        factor_columns (list[str]): Factor-return regressors.
        minimum (int): Minimum valid observations within the 21-row window.
        column (str): Name of the signal column.

    Returns:
        pd.DataFrame: Copy of the data with the non-null signal column.
    """
    require_columns(data, {'ticker', 'date', 'ret', 'rf', *factor_columns})
    result = prepare_daily(data)
    excess = _excess_return(result).to_numpy(dtype='float64')
    factors = np.column_stack(
        [numeric_column(result, name).to_numpy(dtype='float64') for name in factor_columns]
    )
    signal = np.full(len(result), np.nan)
    for rows in result.groupby('ticker', sort=False).indices.values():
        if len(rows) < _WINDOW:
            continue
        signal[rows[_WINDOW - 1:]] = _rolling_residual_skewness(
            excess[rows], factors[rows], minimum
        )
    result[column] = signal
    return drop_invalid_factor(result, column)


def _rolling_residual_skewness(
    excess: np.ndarray,
    factors: np.ndarray,
    minimum: int,
) -> np.ndarray:
    """Compute the skewness of rolling 21-row regression residuals for one ticker.

    Args:
        excess (np.ndarray): Daily excess returns, shape ``(rows,)``.
        factors (np.ndarray): Daily factor returns, shape ``(rows, k)``.
        minimum (int): Minimum valid rows in a window.

    Returns:
        np.ndarray: Residual skewness for each row from the 21st onward, ``NaN``
            where too few rows are valid or the fit is singular.
    """
    y = sliding_window_view(excess, _WINDOW)
    x = sliding_window_view(factors, _WINDOW, axis=0).transpose(0, 2, 1)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=2)
    count = valid.sum(axis=1)
    out = np.full(len(y), np.nan)
    for start in range(0, len(y), _BATCH_WINDOWS):
        block = slice(start, start + _BATCH_WINDOWS)
        weight = valid[block]
        y_block = np.where(weight, y[block], 0.0)
        x_block = np.where(weight[:, :, None], x[block], 0.0)
        design = np.concatenate([weight[:, :, None].astype('float64'), x_block], axis=2)
        n = count[block].astype('float64')
        enough = count[block] >= max(minimum, design.shape[2] + 1)
        gram = np.einsum('wij,wik->wjk', design, design)
        moment = np.einsum('wij,wi->wj', design, y_block)
        gram[~enough] = np.eye(design.shape[2])
        beta = np.full_like(moment, np.nan)
        fitted = np.zeros(len(beta), dtype=bool)
        try:
            beta = np.linalg.solve(gram, moment[:, :, None])[:, :, 0]
            fitted[:] = True
        except np.linalg.LinAlgError:
            for row in np.flatnonzero(enough):
                try:
                    beta[row] = np.linalg.solve(gram[row], moment[row])
                    fitted[row] = True
                except np.linalg.LinAlgError:
                    continue
        residual = np.where(weight, y_block - np.einsum('wij,wj->wi', design, beta), 0.0)
        safe_n = np.where(enough, n, np.nan)
        deviation = np.where(
            weight, residual - (residual.sum(axis=1) / safe_n)[:, None], 0.0
        )
        scale = np.sqrt((deviation**2).sum(axis=1) / (safe_n - 1))
        with np.errstate(divide='ignore', invalid='ignore'):
            value = (deviation**3).sum(axis=1) / (safe_n * scale**3)
        value[~(enough & fitted)] = np.nan
        out[block] = value
    return out


__all__ = [
    'highest_five_day_return_to_volatility',
    'idiosyncratic_skewness_capm_21d',
    'idiosyncratic_skewness_ff3_21d',
    'return_skewness',
]
