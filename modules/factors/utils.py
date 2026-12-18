"""Load and transform cached data for factor construction."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / 'data' / 'raw_data'
_BATCH_ROWS = 500_000


def load_fundamental_data(
    tickers: Sequence[str],
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Load fundamentals.

    Args:
        tickers (Sequence[str]): Tickers whose cached fundamentals should be loaded.
        start_year (int): First year of the cache period.
        end_year (int): Last year of the cache period.

    Returns:
        pd.DataFrame: Long-form quarterly fundamentals sorted by ticker and period end.
    """
    data = _load_cached_frames(tickers, start_year, end_year, 'fundamentals')
    if data.empty:
        return data

    data['period_end'] = pd.to_datetime(
        data['period_end'], errors='raise'
    ).astype('datetime64[ns]')
    data['filing_date'] = pd.to_datetime(
        data['filing_date'], errors='raise'
    ).astype('datetime64[ns]')
    if 'filing_timestamp' in data:
        data['filing_timestamp'] = pd.to_datetime(
            data['filing_timestamp'], errors='coerce', utc=True
        )
    return data.sort_values(['ticker', 'period_end', 'filing_date']).reset_index(drop=True)

def load_price_data(
    tickers: Sequence[str],
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Load prices.

    Args:
        tickers (Sequence[str]): Tickers whose cached prices should be loaded.
        start_year (int): First year of the cache period.
        end_year (int): Last year of the cache period.

    Returns:
        pd.DataFrame: Long-form daily prices with market caps and stock returns.
    """
    data = _load_cached_frames(tickers, start_year, end_year, 'prices')
    if data.empty:
        return data

    data['date'] = pd.to_datetime(
        data['date'], errors='raise'
    ).astype('datetime64[ns]')
    data = data.sort_values(['ticker', 'date']).reset_index(drop=True)
    return _process_data(data)

def align_data(
    fundamental_data: pd.DataFrame,
    price_data: pd.DataFrame,
) -> pd.DataFrame:
    """Align fundamentals.

    Args:
        fundamental_data (pd.DataFrame): Quarterly data containing ``ticker``,
            ``period_end``, ``filing_date``, and the exact SEC acceptance time in
            ``filing_timestamp`` when available.
        price_data (pd.DataFrame): Daily data containing ``ticker`` and ``date``.

    Returns:
        pd.DataFrame: Daily price data matched to the latest available filing for
            each ticker, including its effective ``available_date`` and leaving
            pre-filing fundamental values as ``NaN``.
    """
    require_columns(
        fundamental_data,
        {'ticker', 'period_end', 'filing_date', 'filing_timestamp'},
    )
    require_columns(price_data, {'ticker', 'date'})
    if price_data.empty or fundamental_data.empty:
        return price_data.copy()

    fundamentals = fundamental_data.copy()
    prices = price_data.copy()
    if 'permno' in prices:
        # Both cached datasets carry permno; keep the price-side column only.
        fundamentals = fundamentals.drop(columns='permno', errors='ignore')
    fundamentals['period_end'] = pd.to_datetime(
        fundamentals['period_end'], errors='raise'
    ).astype('datetime64[ns]')
    fundamentals['filing_date'] = pd.to_datetime(
        fundamentals['filing_date'], errors='raise'
    ).astype('datetime64[ns]')
    fundamentals['filing_timestamp'] = pd.to_datetime(
        fundamentals['filing_timestamp'], errors='coerce', utc=True
    )
    prices['date'] = pd.to_datetime(
        prices['date'], errors='raise'
    ).astype('datetime64[ns]')
    fundamentals['available_date'] = _effective_filing_dates(
        fundamentals=fundamentals,
        prices=prices,
    )
    fundamentals = fundamentals.dropna(subset=['available_date'])

    # If a later comparative filing supplies an older missing quarter, prefer
    # the most recent fiscal period that became available on that filing date.
    fundamentals = (
        fundamentals
        .sort_values(
            ['ticker', 'available_date', 'filing_timestamp', 'period_end'],
            na_position='first',
        )
        .drop_duplicates(['ticker', 'available_date'], keep='last')
        .sort_values(['available_date', 'ticker'])
    )
    prices = prices.sort_values(['date', 'ticker'])

    aligned_data = pd.merge_asof(
        prices,
        fundamentals,
        by='ticker',
        left_on='date',
        right_on='available_date',
        direction='backward',
        allow_exact_matches=True,
    )
    return aligned_data.sort_values(['ticker', 'date']).reset_index(drop=True)

def add_index_membership(
    data: pd.DataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """Flag the dates on which each security was a member of the index.

    The flag is added rather than used to drop rows so signals that need
    history from before a security joined (for example 12-month momentum) can
    still be computed; ``Factor`` ranks only rows where ``in_index`` is true.

    Args:
        data (pd.DataFrame): Daily panel containing ``permno`` and ``date``.
        universe (pd.DataFrame): Membership containing ``permno``, ``start``,
            and ``end`` (inclusive), one row per security.

    Returns:
        pd.DataFrame: Copy of the data with a boolean ``in_index`` column.
    """
    require_columns(data, {'permno', 'date'})
    require_columns(universe, {'permno', 'start', 'end'})
    bounds = universe[['permno', 'start', 'end']].copy()
    bounds['permno'] = bounds['permno'].astype('int64')
    if bounds['permno'].duplicated().any():
        raise ValueError('universe must have one row per permno')
    bounds = bounds.set_index('permno')
    # Map bounds onto rows instead of merging, which would copy the whole panel.
    permno = data['permno'].astype('int64')
    start = permno.map(bounds['start'])
    end = permno.map(bounds['end'])
    in_index = data['date'].ge(start) & data['date'].le(end)
    return data.assign(permno=permno, in_index=in_index)

def _effective_filing_dates(
    fundamentals: pd.DataFrame,
    prices: pd.DataFrame,
) -> pd.Series:
    """Assign filing availability dates.

    Args:
        fundamentals (pd.DataFrame): Accounting observations with filing dates and
            optional UTC acceptance timestamps.
        prices (pd.DataFrame): Daily security observations defining trading dates.

    Returns:
        pd.Series: First eligible trading date for every accounting observation.
    """
    timestamps = fundamentals['filing_timestamp'].dt.tz_convert(
        'America/New_York'
    )
    after_close = timestamps.notna() & (
        timestamps.dt.hour.mul(60).add(timestamps.dt.minute) > 16 * 60
    )
    candidate_dates = fundamentals['filing_date'].dt.normalize().where(
        timestamps.isna(),
        timestamps.dt.tz_localize(None).dt.normalize(),
    )
    candidate_dates = candidate_dates + pd.to_timedelta(
        after_close.astype('int64'), unit='D'
    )

    available = pd.Series(pd.NaT, index=fundamentals.index, dtype='datetime64[ns]')
    trading_dates = {
        ticker: pd.DatetimeIndex(group['date'].dropna().unique()).sort_values()
        for ticker, group in prices.groupby('ticker', sort=False)
    }
    for ticker, group in fundamentals.groupby('ticker', sort=False):
        dates = trading_dates.get(ticker, pd.DatetimeIndex([]))
        if dates.empty:
            continue
        targets = pd.DatetimeIndex(candidate_dates.loc[group.index])
        positions = dates.searchsorted(targets, side='left')
        valid = positions < len(dates)
        values = np.full(len(group), np.datetime64('NaT', 'ns'), dtype='datetime64[ns]')
        values[valid] = dates.to_numpy()[positions[valid]]
        available.loc[group.index] = values
    return available

def calculate_market_cap(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate capitalization.

    Args:
        data (pd.DataFrame): Price data containing ``close`` and
            ``shares_outstanding`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a ``market_cap`` column.
    """
    require_columns(data, {'close', 'shares_outstanding'})
    result = data.copy()
    close = pd.to_numeric(result['close'], errors='coerce')
    shares = pd.to_numeric(result['shares_outstanding'], errors='coerce')
    result['market_cap'] = close * shares
    return result

def winsorize(
    data: pd.DataFrame,
    percentile: int | float = 80,
) -> pd.DataFrame:
    """Winsorize capitalization.

    Args:
        data (pd.DataFrame): Data containing ``date`` and ``market_cap`` columns.
        percentile (int | float): Cross-sectional percentile from 0 through 100
            at which market capitalization is capped.

    Returns:
        pd.DataFrame: Copy of the data with a ``winsorized_market_cap`` column.
    """
    require_columns(data, {'date', 'market_cap'})
    if not 0 <= percentile <= 100:
        raise ValueError('percentile must be between 0 and 100')

    result = data.copy()
    caps = pd.to_numeric(result['market_cap'], errors='coerce')
    upper_bounds = caps.groupby(result['date']).transform(
        lambda values: values.quantile(percentile / 100)
    )
    result['winsorized_market_cap'] = caps.clip(upper=upper_bounds)
    return result

def calculate_returns(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate returns.

    Args:
        data (pd.DataFrame): Price data containing ``ticker``, ``date``, and
            ``adjusted_close`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a ticker-level daily ``return`` column.
    """
    require_columns(data, {'ticker', 'date', 'adjusted_close'})
    result = data.sort_values(['ticker', 'date']).copy()
    prices = pd.to_numeric(result['adjusted_close'], errors='coerce')
    result['return'] = prices.groupby(result['ticker'], sort=False).pct_change(
        fill_method=None
    )
    return result

def calculate_trailing_sum(
    data: pd.DataFrame,
    column: str,
    quarters: int = 4,
) -> pd.Series:
    """Calculate a trailing sum over unique quarterly observations.

    Args:
        data (pd.DataFrame): Point-in-time panel containing ``ticker``,
            ``period_end``, and the quarterly value column.
        column (str): Quarterly flow column to sum.
        quarters (int): Number of consecutive reported observations to include.

    Returns:
        pd.Series: Trailing sums aligned to the original DataFrame index, with
            ``NaN`` until every required quarterly value is available.
    """
    require_columns(data, {'ticker', 'period_end', column})
    if quarters < 1:
        raise ValueError('quarters must be at least 1')

    observations = data[['ticker', 'period_end', column]].copy()
    observations['period_end'] = pd.to_datetime(
        observations['period_end'], errors='coerce'
    )
    observations[column] = pd.to_numeric(observations[column], errors='coerce')
    observations = (
        observations
        .dropna(subset=['ticker', 'period_end'])
        .sort_values(['ticker', 'period_end'])
        .drop_duplicates(['ticker', 'period_end'], keep='last')
    )
    observations['_trailing_sum'] = (
        observations
        .groupby('ticker', sort=False)[column]
        .rolling(window=quarters, min_periods=quarters)
        .sum()
        .reset_index(level=0, drop=True)
    )
    trailing = observations.set_index(
        ['ticker', 'period_end']
    )['_trailing_sum']
    original_period_end = pd.to_datetime(data['period_end'], errors='coerce')
    original_keys = pd.MultiIndex.from_arrays(
        [data['ticker'], original_period_end], names=['ticker', 'period_end']
    )
    return pd.Series(trailing.reindex(original_keys).to_numpy(), index=data.index)

def lag_quarterly_values(
    data: pd.DataFrame,
    values: pd.Series,
    quarters: int = 1,
) -> pd.Series:
    """Lag values across unique fiscal-quarter observations for each ticker.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker`` and
            ``period_end`` columns.
        values (pd.Series): Values aligned to the rows of ``data``.
        quarters (int): Number of unique fiscal quarters by which to lag values.

    Returns:
        pd.Series: Lagged quarterly values aligned to the original DataFrame index.
    """
    require_columns(data, {'ticker', 'period_end'})
    if quarters < 1:
        raise ValueError('quarters must be at least 1')
    if not values.index.equals(data.index):
        raise ValueError('values must have the same index as data')

    observations = data[['ticker', 'period_end']].copy()
    observations['period_end'] = pd.to_datetime(
        observations['period_end'], errors='coerce'
    )
    observations['_value'] = pd.to_numeric(values, errors='coerce')
    observations = (
        observations
        .dropna(subset=['ticker', 'period_end'])
        .sort_values(['ticker', 'period_end'])
        .drop_duplicates(['ticker', 'period_end'], keep='last')
    )
    observations['_lagged'] = observations.groupby(
        'ticker', sort=False
    )['_value'].shift(quarters)
    lagged = observations.set_index(['ticker', 'period_end'])['_lagged']
    original_period_end = pd.to_datetime(data['period_end'], errors='coerce')
    original_keys = pd.MultiIndex.from_arrays(
        [data['ticker'], original_period_end], names=['ticker', 'period_end']
    )
    return pd.Series(lagged.reindex(original_keys).to_numpy(), index=data.index)

def calculate_quarterly_rolling_stats(
    data: pd.DataFrame,
    values: pd.Series,
    quarters: int,
    lag: int = 0,
) -> pd.DataFrame:
    """Calculate rolling mean and standard deviation over unique fiscal quarters.

    Args:
        data (pd.DataFrame): Point-in-time panel containing ``ticker`` and
            ``period_end`` columns.
        values (pd.Series): Quarterly values aligned to the rows of ``data``.
        quarters (int): Number of consecutive reported quarters in the window.
        lag (int): Number of quarters by which to shift the window back, so
            ``lag=1`` summarizes the ``quarters`` quarters before the current one.

    Returns:
        pd.DataFrame: ``mean`` and ``std`` columns (sample standard deviation,
            ``n - 1`` divisor) aligned to the original index, ``NaN`` until the
            full window of non-missing quarterly values is available.
    """
    require_columns(data, {'ticker', 'period_end'})
    if quarters < 2:
        raise ValueError('quarters must be at least 2')
    if lag < 0:
        raise ValueError('lag must be non-negative')
    if not values.index.equals(data.index):
        raise ValueError('values must have the same index as data')

    observations = data[['ticker', 'period_end']].copy()
    observations['period_end'] = pd.to_datetime(
        observations['period_end'], errors='coerce'
    )
    observations['_value'] = pd.to_numeric(values, errors='coerce')
    observations = (
        observations
        .dropna(subset=['ticker', 'period_end'])
        .sort_values(['ticker', 'period_end'])
        .drop_duplicates(['ticker', 'period_end'], keep='last')
    )
    grouped = observations.groupby('ticker', sort=False)['_value']
    rolling = grouped.rolling(window=quarters, min_periods=quarters)
    stats = pd.DataFrame({
        'mean': rolling.mean().reset_index(level=0, drop=True),
        'std': rolling.std().reset_index(level=0, drop=True),
    })
    stats['ticker'] = observations['ticker']
    if lag:
        stats[['mean', 'std']] = stats.groupby('ticker', sort=False)[
            ['mean', 'std']
        ].shift(lag)
    stats['period_end'] = observations['period_end']
    stats = stats.set_index(['ticker', 'period_end'])[['mean', 'std']]
    original_period_end = pd.to_datetime(data['period_end'], errors='coerce')
    original_keys = pd.MultiIndex.from_arrays(
        [data['ticker'], original_period_end], names=['ticker', 'period_end']
    )
    return pd.DataFrame(
        stats.reindex(original_keys).to_numpy(),
        index=data.index,
        columns=['mean', 'std'],
    )

def _process_data(data: pd.DataFrame) -> pd.DataFrame:
    """Process prices.

    Args:
        data (pd.DataFrame): Concatenated long-form daily price data.

    Returns:
        pd.DataFrame: Price data with market caps, winsorized market caps, and returns.
    """
    data = calculate_market_cap(data)
    data = winsorize(data)
    return calculate_returns(data)

def _load_cached_frames(
    tickers: Sequence[str],
    start_year: int,
    end_year: int,
    dataset: str,
) -> pd.DataFrame:
    """Concatenate caches.

    Args:
        tickers (Sequence[str]): Tickers whose cache files should be loaded.
        start_year (int): First year of the cache period.
        end_year (int): Last year of the cache period.
        dataset (str): Cache suffix, either ``'prices'`` or ``'fundamentals'``.

    Returns:
        pd.DataFrame: Vertically concatenated cache contents.
    """
    if dataset not in {'prices', 'fundamentals'}:
        raise ValueError("dataset must be either 'prices' or 'fundamentals'")

    cache_dir = RAW_DATA_DIR / f'{start_year}_{end_year}'
    paths = [cache_dir / f'{ticker}_{dataset}.parquet' for ticker in tickers]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        names = ', '.join(path.name for path in missing[:10])
        remainder = len(missing) - 10
        suffix = f' (and {remainder} more)' if remainder > 0 else ''
        raise FileNotFoundError(f'Missing {dataset} caches: {names}{suffix}')
    if not paths:
        return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=min(8, len(paths))) as executor:
        frames = executor.map(pd.read_parquet, paths)
        return pd.concat(frames, ignore_index=True)

def drop_invalid_factor(data: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Drop invalid observations.

    Args:
        data (pd.DataFrame): Data containing the calculated factor column.
        factor (str): Factor column whose invalid observations should be removed.

    Returns:
        pd.DataFrame: Data containing only finite, non-null factor observations.
    """
    require_columns(data, {factor})
    result = data.copy()
    result[factor] = result[factor].replace([np.inf, -np.inf], np.nan)
    return result.dropna(subset=[factor]).reset_index(drop=True)

def require_columns(data: pd.DataFrame, columns: set[str]) -> None:
    """Validate columns.

    Args:
        data (pd.DataFrame): DataFrame whose schema should be checked.
        columns (set[str]): Required column names.

    Returns:
        None.
    """
    missing = columns.difference(data.columns)
    if missing:
        raise ValueError(f'Missing required columns: {", ".join(sorted(missing))}')

def numeric_column(data: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a column to numeric values.

    Args:
        data (pd.DataFrame): Data containing ``column``.
        column (str): Column to convert.

    Returns:
        pd.Series: Numeric column with unparseable entries set to ``NaN``.
    """
    return pd.to_numeric(data[column], errors='coerce')


def book_equity(data: pd.DataFrame) -> pd.Series:
    """Calculate book equity as shareholders' equity less preferred stock.

    Args:
        data (pd.DataFrame): Data containing ``shareholders_equity`` and
            ``preferred_stock``.

    Returns:
        pd.Series: Book equity, treating missing preferred stock as zero.
    """
    return numeric_column(data, 'shareholders_equity') - numeric_column(
        data, 'preferred_stock'
    ).fillna(0.0)


def total_debt(data: pd.DataFrame) -> pd.Series:
    """Calculate JKP ``DEBT* = DLTT + DLC``, allowing one item to be missing.

    Args:
        data (pd.DataFrame): Data containing ``long_term_debt`` and
            ``short_term_debt``.

    Returns:
        pd.Series: Total debt, ``NaN`` only where both items are missing.
    """
    return numeric_column(data, 'long_term_debt').add(
        numeric_column(data, 'short_term_debt'), fill_value=0.0
    )


def prepare_daily(data: pd.DataFrame) -> pd.DataFrame:
    """Sort a daily panel by ticker and date with normalized dates.

    Args:
        data (pd.DataFrame): Daily data containing ``ticker`` and ``date``.

    Returns:
        pd.DataFrame: Sorted copy with a fresh index.
    """
    result = data.copy()
    result['date'] = pd.to_datetime(result['date'], errors='raise')
    return result.sort_values(['ticker', 'date']).reset_index(drop=True)


def lag_by_months(
    data: pd.DataFrame,
    values: pd.Series,
    months: int,
) -> pd.Series:
    """Look up values at a calendar-month lag without using future observations.

    Args:
        data (pd.DataFrame): Ticker-date-sorted data with a fresh index.
        values (pd.Series): Values aligned to the rows of ``data``.
        months (int): Non-negative number of calendar months by which
            observations are lagged.

    Returns:
        pd.Series: Values from the latest trading date on or before each lagged
            date, ``NaN`` where history does not reach back far enough.
    """
    if months < 0:
        raise ValueError('months must be non-negative')
    lagged = pd.Series(np.nan, index=data.index, dtype='float64')
    offset = pd.DateOffset(months=months)
    for _, group in data.groupby('ticker', sort=False):
        dates = pd.DatetimeIndex(group['date'])
        positions = dates.searchsorted(dates - offset, side='right') - 1
        valid = positions >= 0
        group_values = values.loc[group.index].to_numpy(dtype='float64')
        out = np.full(len(group), np.nan, dtype='float64')
        out[valid] = group_values[positions[valid]]
        lagged.loc[group.index] = out
    return lagged


def prepare_prices(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize and sort the price columns used by momentum calculations.

    Args:
        data (pd.DataFrame): Daily data containing ticker, date, and adjusted price.

    Returns:
        pd.DataFrame: Ticker-date-sorted copy with normalized price fields.
    """
    require_columns(data, {'ticker', 'date', 'adjusted_close'})
    result = data.copy()
    result['date'] = pd.to_datetime(result['date'], errors='raise')
    result['adjusted_close'] = pd.to_numeric(
        result['adjusted_close'], errors='coerce'
    )
    return result.sort_values(['ticker', 'date']).reset_index(drop=True)


def calculate_momentum(
    data: pd.DataFrame,
    numerator_months: int,
    denominator_months: int,
    factor: str,
) -> pd.DataFrame:
    """Calculate a calendar-month price-momentum signal.

    Args:
        data (pd.DataFrame): Daily price data containing ticker, date, and price.
        numerator_months (int): Calendar months by which to lag the numerator.
        denominator_months (int): Calendar months by which to lag the denominator.
        factor (str): Name of the resulting factor column.

    Returns:
        pd.DataFrame: Data with finite, non-null values for the requested factor.
    """
    if numerator_months < 0 or denominator_months <= numerator_months:
        raise ValueError(
            'denominator_months must be greater than non-negative numerator_months'
        )
    result = prepare_prices(data)
    prices = result['adjusted_close']
    numerator = lag_by_months(result, prices, numerator_months)
    denominator = lag_by_months(result, prices, denominator_months)
    result[factor] = numerator / denominator - 1
    return drop_invalid_factor(result, factor)

def calculate_excess_return(data: pd.DataFrame) -> pd.Series:
    """Calculate daily excess returns, ``ret - rf``.

    Args:
        data (pd.DataFrame): Daily panel with ``ret`` and ``rf``.

    Returns:
        pd.Series: Excess returns aligned to ``data``.
    """
    return numeric_column(data, 'ret') - numeric_column(data, 'rf')

def rolling_window_sum(data: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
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

def rolling_window_moments(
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
        return rolling_window_sum(data, values.where(used, 0.0).fillna(0.0), window)

    return {
        'observed': rolling_window_sum(data, valid.astype(float), window),
        'n': rolling_window_sum(data, used.astype(float), window),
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

def window_covariances(moments: dict) -> tuple[pd.Series, list[list[pd.Series]], list[pd.Series]]:
    """Convert window moments to ``n - 1`` variances and covariances.

    Args:
        moments (dict): Output of ``rolling_window_moments``.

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

def explained_variance(matrix: list[list[pd.Series]], cross: list[pd.Series]) -> pd.Series:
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

def rolling_volatility(data: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    """Calculate the trailing ``n - 1`` standard deviation requiring a full valid window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        values (pd.Series): Daily observations aligned to ``data``.
        window (int): Number of trailing rows.

    Returns:
        pd.Series: Standard deviation, ``NaN`` unless all ``window`` rows are valid.
    """
    moments = rolling_window_moments(data, values, [], window)
    variance, _, _ = window_covariances(moments)
    return np.sqrt(variance.clip(lower=0.0)).where(moments['observed'].eq(window))

def rolling_correlation(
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
    moments = rolling_window_moments(data, first, [second], window)
    var_first, matrix, cross = window_covariances(moments)
    correlation = cross[0] / np.sqrt(var_first * matrix[0][0])
    return correlation.where(moments['observed'].eq(window))

def rolling_top_mean(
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

def rolling_regression_residuals(
    excess: np.ndarray,
    factors: np.ndarray,
    window: int,
    minimum: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a rolling least-squares regression with an intercept for one security.

    Each window of ``window`` rows is regressed separately on the factor
    columns; rows with a missing return or factor are excluded from that window.

    Args:
        excess (np.ndarray): Daily excess returns of one security, shape ``(rows,)``.
        factors (np.ndarray): Daily factor returns, shape ``(rows, k)``.
        window (int): Number of trailing rows in each regression.
        minimum (int): Minimum valid rows in a window (at least ``k + 2`` are
            always required).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: ``residual`` and ``valid``,
            both of shape ``(rows - window + 1, window)`` (residuals are zero
            where a row is invalid), and ``usable``, a boolean vector marking
            windows with enough valid rows and a non-singular fit. Entries of
            ``residual`` for windows that are not ``usable`` must be ignored.
    """
    y = np.lib.stride_tricks.sliding_window_view(excess, window)
    x = np.lib.stride_tricks.sliding_window_view(factors, window, axis=0).transpose(0, 2, 1)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=2)
    usable = valid.sum(axis=1) >= max(minimum, factors.shape[1] + 2)
    y_valid = np.where(valid, y, 0.0)
    design = np.concatenate(
        [valid[:, :, None].astype('float64'), np.where(valid[:, :, None], x, 0.0)],
        axis=2,
    )
    gram = np.einsum('wij,wik->wjk', design, design)
    moment = np.einsum('wij,wi->wj', design, y_valid)
    gram[~usable] = np.eye(design.shape[2])
    beta = np.full_like(moment, np.nan)
    try:
        beta = np.linalg.solve(gram, moment[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        for row in np.flatnonzero(usable):
            try:
                beta[row] = np.linalg.solve(gram[row], moment[row])
            except np.linalg.LinAlgError:
                usable[row] = False
    residual = np.where(valid, y_valid - np.einsum('wij,wj->wi', design, beta), 0.0)
    return residual, valid, usable

def calculate_turnover(data: pd.DataFrame) -> pd.Series:
    """Calculate daily share turnover, ``volume / shares_outstanding``.

    Args:
        data (pd.DataFrame): Panel with ``volume`` and ``shares_outstanding``.

    Returns:
        pd.Series: Daily turnover aligned to ``data``, ``NaN`` where shares are
            not positive.
    """
    shares = numeric_column(data, 'shares_outstanding')
    return numeric_column(data, 'volume') / shares.where(shares.gt(0))

def calculate_dollar_volume(data: pd.DataFrame) -> pd.Series:
    """Calculate daily dollar volume, ``|close| * volume``.

    Args:
        data (pd.DataFrame): Panel with ``close`` and ``volume``.

    Returns:
        pd.Series: Dollar volume aligned to ``data``.
    """
    return numeric_column(data, 'close').abs() * numeric_column(data, 'volume')

def rolling_window_mean(data: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    """Calculate the trailing mean of each ticker, requiring a full valid window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        values (pd.Series): Daily observations aligned to ``data``.
        window (int): Number of trailing rows, including the current one.

    Returns:
        pd.Series: Mean over the last ``window`` rows, ``NaN`` unless every row
            is finite.
    """
    mean = values.replace([np.inf, -np.inf], np.nan).groupby(
        data['ticker'], sort=False
    ).rolling(window, min_periods=window).mean()
    return mean.reset_index(level=0, drop=True).reindex(data.index)

def rolling_coefficient_of_variation(
    data: pd.DataFrame,
    values: pd.Series,
    window: int,
) -> pd.Series:
    """Calculate the trailing ``std / mean`` of each ticker over a full window.

    Args:
        data (pd.DataFrame): Ticker-date-sorted panel with a fresh index.
        values (pd.Series): Daily observations aligned to ``data``.
        window (int): Number of trailing rows, including the current one.

    Returns:
        pd.Series: Sample (``n - 1``) standard deviation over mean, ``NaN`` until
            the window is full or when the mean is zero.
    """
    rolling = values.groupby(data['ticker'], sort=False).rolling(
        window, min_periods=window
    )
    variation = (rolling.std() / rolling.mean()).reset_index(level=0, drop=True)
    return variation.replace([np.inf, -np.inf], np.nan).reindex(data.index)

def calculate_trailing_ebitda(data: pd.DataFrame) -> pd.Series:
    """Calculate trailing four-quarter EBITDA, ``operating_income + depreciation_amortization``.

    Args:
        data (pd.DataFrame): Quarterly panel with ``ticker``, ``period_end``,
            ``operating_income`` and ``depreciation_amortization``.

    Returns:
        pd.Series: Trailing-four-quarter EBITDA aligned to ``data``.
    """
    return (
        calculate_trailing_sum(data, 'operating_income', quarters=4)
        + calculate_trailing_sum(data, 'depreciation_amortization', quarters=4)
    )

def calculate_trailing_operating_accruals(
    data: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Calculate trailing four-quarter operating accruals and net income.

    Args:
        data (pd.DataFrame): Quarterly panel with ``ticker``, ``period_end``,
            ``net_income`` and ``operating_cash_flow``.

    Returns:
        tuple[pd.Series, pd.Series]: Operating accruals (net income less
            operating cash flow) and net income, both aligned to ``data``.
    """
    net_income = calculate_trailing_sum(data, 'net_income', quarters=4)
    operating_cash_flow = calculate_trailing_sum(
        data, 'operating_cash_flow', quarters=4
    )
    return net_income - operating_cash_flow, net_income

def calculate_lagged_monthly_return(
    data: pd.DataFrame,
    prices: pd.Series,
    months: int,
) -> pd.Series:
    """Calculate the return of the calendar month that ended ``months`` months ago.

    Args:
        data (pd.DataFrame): Ticker-date-sorted data with a fresh index.
        prices (pd.Series): Adjusted prices aligned to ``data``.
        months (int): Calendar-month lag of the month's end price; the start
            price is one month further back.

    Returns:
        pd.Series: ``P(t - months) / P(t - months - 1) - 1``, looked up with
            ``lag_by_months`` so no later observation is used.
    """
    return lag_by_months(data, prices, months) / lag_by_months(data, prices, months + 1) - 1

def calculate_noncurrent_operating_assets(data: pd.DataFrame) -> pd.Series:
    """Calculate JKP ``NCOA* = AT* - CA* - IVAO``, treating missing IVAO as zero.

    Args:
        data (pd.DataFrame): Data containing ``total_assets``, ``current_assets``
            and ``investment_and_advances``.

    Returns:
        pd.Series: Noncurrent operating assets aligned to ``data``.
    """
    return (
        numeric_column(data, 'total_assets')
        - numeric_column(data, 'current_assets')
        - numeric_column(data, 'investment_and_advances').fillna(0.0)
    )

def calculate_noncurrent_operating_liabilities(data: pd.DataFrame) -> pd.Series:
    """Calculate JKP ``NCOL* = LT - CL* - DLTT``.

    Args:
        data (pd.DataFrame): Data containing ``total_liabilities``,
            ``current_liabilities`` and ``long_term_debt``.

    Returns:
        pd.Series: Noncurrent operating liabilities aligned to ``data``.
    """
    return (
        numeric_column(data, 'total_liabilities')
        - numeric_column(data, 'current_liabilities')
        - numeric_column(data, 'long_term_debt')
    )

def calculate_change_scaled_by_total_assets(
    data: pd.DataFrame,
    values: pd.Series,
    quarters: int = 4,
) -> pd.Series:
    """Calculate a change in ``values`` scaled by the **current total assets**.

    The denominator is ``total_assets`` of the latest available quarter (the
    same row as ``values``), not an average or a lagged value. Following the
    JKP rule that variables are missing when ``AT* <= 0``, the result is
    ``NaN`` where total assets are not positive.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end`` and ``total_assets``.
        values (pd.Series): Quarterly values (stocks or trailing sums) aligned
            to ``data``.
        quarters (int): Number of unique fiscal quarters of the change.

    Returns:
        pd.Series: ``(values - values lagged by quarters) / total_assets``
            aligned to ``data``.
    """
    assets = numeric_column(data, 'total_assets')
    change = values - lag_quarterly_values(data, values, quarters=quarters)
    return change / assets.where(assets.gt(0))

def calculate_book_enterprise_value(data: pd.DataFrame) -> pd.Series:
    """Calculate JKP ``BEV*``, the book value of equity plus net debt.

    ``BEV* = ICAPT + DLC - CHE`` where missing ``DLC`` and ``CHE`` count as zero;
    where invested capital is unavailable, ``BEV* = SEQ* + NETDEBT* + MIB`` with
    ``NETDEBT* = DEBT* - CHE`` (Table 5 p. 13).

    Args:
        data (pd.DataFrame): Data containing ``invested_capital``,
            ``shareholders_equity``, ``long_term_debt``, ``short_term_debt``,
            ``cash_and_equivalents`` and ``minority_interest``.

    Returns:
        pd.Series: Book enterprise value aligned to ``data``. Missing cash and
            minority interest count as zero and either debt item may be missing.
    """
    cash = numeric_column(data, 'cash_and_equivalents').fillna(0.0)
    preferred = (
        numeric_column(data, 'invested_capital')
        + numeric_column(data, 'short_term_debt').fillna(0.0)
        - cash
    )
    fallback = (
        numeric_column(data, 'shareholders_equity')
        + (total_debt(data) - cash)
        + numeric_column(data, 'minority_interest').fillna(0.0)
    )
    return preferred.fillna(fallback)


__all__ = [
    'add_index_membership',
    'align_data',
    'book_equity',
    'calculate_book_enterprise_value',
    'calculate_change_scaled_by_total_assets',
    'calculate_dollar_volume',
    'calculate_excess_return',
    'calculate_lagged_monthly_return',
    'calculate_market_cap',
    'calculate_momentum',
    'calculate_noncurrent_operating_assets',
    'calculate_noncurrent_operating_liabilities',
    'calculate_quarterly_rolling_stats',
    'calculate_returns',
    'calculate_trailing_ebitda',
    'calculate_trailing_operating_accruals',
    'calculate_trailing_sum',
    'calculate_turnover',
    'drop_invalid_factor',
    'explained_variance',
    'lag_by_months',
    'lag_quarterly_values',
    'load_fundamental_data',
    'load_price_data',
    'numeric_column',
    'prepare_daily',
    'prepare_prices',
    'require_columns',
    'rolling_coefficient_of_variation',
    'rolling_correlation',
    'rolling_regression_residuals',
    'rolling_top_mean',
    'rolling_volatility',
    'rolling_window_mean',
    'rolling_window_moments',
    'rolling_window_sum',
    'total_debt',
    'window_covariances',
    'winsorize',
]
