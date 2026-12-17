"""Load and transform cached data for factor construction."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / 'data' / 'raw_data'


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
        values = np.full(len(group), np.datetime64('NaT'), dtype='datetime64[ns]')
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


__all__ = [
    'add_index_membership',
    'align_data',
    'book_equity',
    'calculate_market_cap',
    'calculate_momentum',
    'calculate_quarterly_rolling_stats',
    'calculate_returns',
    'calculate_trailing_sum',
    'drop_invalid_factor',
    'lag_by_months',
    'lag_quarterly_values',
    'load_fundamental_data',
    'load_price_data',
    'numeric_column',
    'prepare_daily',
    'prepare_prices',
    'require_columns',
    'total_debt',
    'winsorize',
]
