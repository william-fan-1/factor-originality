"""Implement profit growth factors."""

import pandas as pd

from modules.factors.utils import (
    book_equity,
    calculate_momentum,
    calculate_quarterly_rolling_stats,
    calculate_trailing_sum,
    drop_invalid_factor,
    lag_by_months,
    lag_quarterly_values,
    numeric_column,
    prepare_prices,
    require_columns,
)


def sales_less_inventory_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in sales minus change in inventory factor - Abarbanell and Bushee (1998).

    Construction:
        ``CHG_TO_EXP(SALE*) - CHG_TO_EXP(INV)``, where
        ``CHG_TO_EXP(X) = X(t) / ((X(t-12) + X(t-24)) / 2)`` and ``SALE*`` is
        trailing four-quarter sales.
        JKP: ``dsale_dinv``, Table 6 p. 24.

    Implementation notes:
        A ``CHG_TO_EXP`` term is missing unless its denominator is positive
        (Table 5 footnote 5). The PDF's ``INV`` is the balance-sheet inventory
        (``invtq``).

    Required cached columns:
        ``ticker``, ``period_end``, ``revenue``, and ``inventories``.

    Point-in-time handling:
        Trailing sales are summed over four unique fiscal quarters; the
        ``t-12`` and ``t-24`` month lags are 4 and 8 unique fiscal quarters
        back. The first valid signal needs 12 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``dsale_dinv`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'revenue', 'inventories'})
    result = data.copy()
    sales = calculate_trailing_sum(result, 'revenue', quarters=4)
    result['dsale_dinv'] = _change_to_expectation(result, sales) - _change_to_expectation(
        result, numeric_column(result, 'inventories')
    )
    return drop_invalid_factor(result, 'dsale_dinv')


def sales_less_receivables_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in sales minus change in receivables factor - Abarbanell and Bushee (1998).

    Construction:
        ``CHG_TO_EXP(SALE*) - CHG_TO_EXP(REC)``, where
        ``CHG_TO_EXP(X) = X(t) / ((X(t-12) + X(t-24)) / 2)`` and ``SALE*`` is
        trailing four-quarter sales.
        JKP: ``dsale_drec``, Table 6 p. 24.

    Implementation notes:
        A ``CHG_TO_EXP`` term is missing unless its denominator is positive
        (Table 5 footnote 5). ``REC`` is the balance-sheet receivables
        (``rectq``).

    Required cached columns:
        ``ticker``, ``period_end``, ``revenue``, and ``receivables``.

    Point-in-time handling:
        Trailing sales are summed over four unique fiscal quarters; the
        ``t-12`` and ``t-24`` month lags are 4 and 8 unique fiscal quarters
        back. The first valid signal needs 12 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``dsale_drec`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'revenue', 'receivables'})
    result = data.copy()
    sales = calculate_trailing_sum(result, 'revenue', quarters=4)
    result['dsale_drec'] = _change_to_expectation(result, sales) - _change_to_expectation(
        result, numeric_column(result, 'receivables')
    )
    return drop_invalid_factor(result, 'dsale_drec')


def sales_less_sga_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in sales minus change in SG&A factor - Abarbanell and Bushee (1998).

    Construction:
        ``CHG_TO_EXP(SALE*) - CHG_TO_EXP(XSGA)``, where
        ``CHG_TO_EXP(X) = X(t) / ((X(t-12) + X(t-24)) / 2)`` and both items are
        trailing four-quarter sums.
        JKP: ``dsale_dsga``, Table 6 p. 24.

    Implementation notes:
        A ``CHG_TO_EXP`` term is missing unless its denominator is positive
        (Table 5 footnote 5). ``XSGA`` is Compustat ``xsgaq``.

    Required cached columns:
        ``ticker``, ``period_end``, ``revenue``, and ``selling_general_admin``.

    Point-in-time handling:
        Both flows are summed over four unique fiscal quarters; the ``t-12`` and
        ``t-24`` month lags are 4 and 8 unique fiscal quarters back. The first
        valid signal needs 12 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``dsale_dsga`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'revenue', 'selling_general_admin'}
    )
    result = data.copy()
    sales = calculate_trailing_sum(result, 'revenue', quarters=4)
    expenses = calculate_trailing_sum(result, 'selling_general_admin', quarters=4)
    result['dsale_dsga'] = _change_to_expectation(result, sales) - _change_to_expectation(
        result, expenses
    )
    return drop_invalid_factor(result, 'dsale_dsga')


def quarterly_return_on_assets_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the change in quarterly return on assets factor.

    Construction:
        ``NIQ_AT(t) - NIQ_AT(t-12)``, ``NIQ_AT = NI_QTR / AT(t-3)``, where ``t-3``
        is three months (one fiscal quarter) earlier.
        JKP: ``niq_at_chg1``, Table 6 p. 23.

    Implementation notes:
        No original citation listed in JKP Table 9. ``NIQ_AT`` is built as in
        ``quarterly_return_on_assets`` (``net_income`` is Compustat NIQ).

    Required cached columns:
        ``ticker``, ``period_end``, ``net_income``, and ``total_assets``.

    Point-in-time handling:
        The ratio uses the single latest quarter of net income and assets from
        the previous unique fiscal quarter; the year-earlier ratio is four
        unique fiscal quarters back. The first valid signal needs 6 quarters of
        history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``niq_at_chg1`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'net_income', 'total_assets'})
    result = data.copy()
    lagged_assets = lag_quarterly_values(
        result, numeric_column(result, 'total_assets'), quarters=1
    )
    ratio = numeric_column(result, 'net_income') / lagged_assets
    result['niq_at_chg1'] = ratio - lag_quarterly_values(result, ratio, quarters=4)
    return drop_invalid_factor(result, 'niq_at_chg1')


def quarterly_return_on_equity_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the change in quarterly return on equity factor.

    Construction:
        ``NIQ_BE(t) - NIQ_BE(t-12)``, ``NIQ_BE = NI_QTR / BE(t-3)``, where ``t-3``
        is three months (one fiscal quarter) earlier and ``BE = SEQ - PSTK``.
        JKP: ``niq_be_chg1``, Table 6 p. 23.

    Implementation notes:
        No original citation listed in JKP Table 9. ``NIQ_BE`` is built as in
        ``quarterly_return_on_equity``: deferred taxes (``TXDITC*``) are not
        cached and ``net_income`` is Compustat NIQ.

    Required cached columns:
        ``ticker``, ``period_end``, ``net_income``, ``shareholders_equity``, and
        ``preferred_stock``.

    Point-in-time handling:
        The ratio uses the single latest quarter of net income and book equity
        from the previous unique fiscal quarter; the year-earlier ratio is four
        unique fiscal quarters back. The first valid signal needs 6 quarters of
        history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``niq_be_chg1`` factor column.
    """
    require_columns(
        data,
        {'ticker', 'period_end', 'net_income', 'shareholders_equity', 'preferred_stock'},
    )
    result = data.copy()
    lagged_equity = lag_quarterly_values(result, book_equity(result), quarters=1)
    ratio = numeric_column(result, 'net_income') / lagged_equity
    result['niq_be_chg1'] = ratio - lag_quarterly_values(result, ratio, quarters=4)
    return drop_invalid_factor(result, 'niq_be_chg1')


def standardized_earnings_surprise(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical standardized earnings surprise factor - Foster, Olsen, and Shevlin (1984).

    Construction:
        ``SUR(NI_QTR) = (X(t) - E[X(t)]) / sigma``, where ``X`` is quarterly net
        income, ``E[X(t)] = X(t-4Q) + mean(d)``, ``d(s) = X(s) - X(s-4Q)`` and
        ``sigma`` is the standard deviation of ``d`` over the last 8 quarters.
        JKP: ``niq_su``, Table 6 p. 24 (labeled "Revenue Surprise" in the PDF).

    Implementation notes:
        The Table 6 labels of ``niq_su`` and ``saleq_su`` are swapped; the
        variable name and formula (``SUR(NI_QTR*)``) are followed. The expected
        value uses the quarterly value four quarters earlier plus the mean
        yearly change over the previous eight quarters (PDF changelog,
        01-25-2021, consistent with Jegadeesh and Livnat, 2006). The window
        ``z = 8`` comes from that changelog; all eight changes are required and
        the standard deviation uses the ``n - 1`` divisor. Net income is
        Compustat NIQ.

    Required cached columns:
        ``ticker``, ``period_end``, and ``net_income``.

    Point-in-time handling:
        The window ends with the previous unique fiscal quarter, so the
        current quarter's change is not part of its own forecast. The first
        valid signal needs 13 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``niq_su`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'net_income'})
    result = data.copy()
    result['niq_su'] = _standardized_surprise(result, 'net_income')
    return drop_invalid_factor(result, 'niq_su')


def operating_cash_flow_to_assets_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in operating cash flow to assets factor - Bouchaud, Krueger, Landier, and Thesmar (2019).

    Construction:
        ``OCF_AT(t) - OCF_AT(t-12)``, ``OCF_AT = TTM OCF / AT``.
        JKP: ``ocf_at_chg1``, Table 6 p. 23.

    Required cached columns:
        ``ticker``, ``period_end``, ``operating_cash_flow``, and ``total_assets``.

    Point-in-time handling:
        Operating cash flow (discrete quarters derived from Compustat's
        year-to-date values) is summed over four unique fiscal quarters and
        divided by the latest total assets; the year-earlier ratio is four
        unique fiscal quarters back. The first valid signal needs 8 quarters of
        history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ocf_at_chg1`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'operating_cash_flow', 'total_assets'}
    )
    result = data.copy()
    cash_flow = calculate_trailing_sum(result, 'operating_cash_flow', quarters=4)
    ratio = cash_flow / numeric_column(result, 'total_assets')
    result['ocf_at_chg1'] = ratio - lag_quarterly_values(result, ratio, quarters=4)
    return drop_invalid_factor(result, 'ocf_at_chg1')


def twelve_seven_momentum(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical price momentum from t-12 to t-7 factor - Novy-Marx (2012).

    Construction:
        ``MOM = RI(t-7) / RI(t-12) - 1``
        JKP: ``ret_12_7``, Table 7 p. 28.

    Required cached columns:
        ``ticker``, ``date``, and ``adjusted_close``.

    Point-in-time handling:
        Prices are selected from the latest trading date on or before each
        calendar-month lag. The first valid signal needs 12 months of price
        history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ret_12_7`` factor column.
    """
    return calculate_momentum(data, 7, 12, 'ret_12_7')


def annual_seasonality_year_one(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical year 1-lagged annual seasonality factor - Heston and Sadka (2008).

    Construction:
        ``Return in month t-12 = RI(t-12) / RI(t-13) - 1``
        JKP: ``seas_1_1an``, Table 7 p. 28.

    Implementation notes:
        Month ``t-k`` return is the price change from ``t-k-1`` to ``t-k``,
        the convention used by ``eleven_one_seasonality_nonannual``.

    Required cached columns:
        ``ticker``, ``date``, and ``adjusted_close``.

    Point-in-time handling:
        Each price uses the latest trading date on or before its calendar-month
        lag. The first valid signal needs 13 months of price history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``seas_1_1an`` factor column.
    """
    require_columns(data, {'ticker', 'date', 'adjusted_close'})
    result = prepare_prices(data)
    price = result['adjusted_close']
    result['seas_1_1an'] = (
        lag_by_months(result, price, 12) / lag_by_months(result, price, 13) - 1
    )
    return drop_invalid_factor(result, 'seas_1_1an')


def standardized_revenue_surprise(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical standardized revenue surprise factor - Jegadeesh and Livnat (2006).

    Construction:
        ``SUR(SALE_QTR) = (X(t) - E[X(t)]) / sigma``, where ``X`` is quarterly
        sales, ``E[X(t)] = X(t-4Q) + mean(d)``, ``d(s) = X(s) - X(s-4Q)`` and
        ``sigma`` is the standard deviation of ``d`` over the last 8 quarters.
        JKP: ``saleq_su``, Table 6 p. 24 (labeled "Earnings Surprise" in the PDF).

    Implementation notes:
        The Table 6 labels of ``niq_su`` and ``saleq_su`` are swapped; the
        variable name and formula (``SUR(SALE_QTR*)``) are followed. See
        ``standardized_earnings_surprise`` for the expected-value construction
        and the eight-quarter window.

    Required cached columns:
        ``ticker``, ``period_end``, and ``revenue``.

    Point-in-time handling:
        The window ends with the previous unique fiscal quarter, so the
        current quarter's change is not part of its own forecast. The first
        valid signal needs 13 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``saleq_su`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'revenue'})
    result = data.copy()
    result['saleq_su'] = _standardized_surprise(result, 'revenue')
    return drop_invalid_factor(result, 'saleq_su')


def tax_expense_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical tax expense surprise factor - J. Thomas and Zhang (2011).

    Construction:
        ``(TAX(t) - TAX(t-12)) / AT(t)``, with ``TAX`` the trailing four-quarter
        income tax expense (Compustat ``TXT``).
        JKP: ``tax_gr1a``, Table 6 p. 16.

    Required cached columns:
        ``ticker``, ``period_end``, ``income_taxes``, and ``total_assets``.

    Point-in-time handling:
        Tax expense is summed over four unique fiscal quarters and compared with
        the sum four unique fiscal quarters earlier, scaled by the latest total
        assets. The first valid signal needs 8 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``tax_gr1a`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'income_taxes', 'total_assets'}
    )
    result = data.copy()
    tax = calculate_trailing_sum(result, 'income_taxes', quarters=4)
    change = tax - lag_quarterly_values(result, tax, quarters=4)
    result['tax_gr1a'] = change / numeric_column(result, 'total_assets')
    return drop_invalid_factor(result, 'tax_gr1a')


def _change_to_expectation(data: pd.DataFrame, values: pd.Series) -> pd.Series:
    """Calculate JKP ``CHG_TO_EXP(X) = X(t) / ((X(t-12) + X(t-24)) / 2)``.

    Args:
        data (pd.DataFrame): Data containing ``ticker`` and ``period_end``.
        values (pd.Series): Quarterly values (TTM flows or stocks) aligned to ``data``.

    Returns:
        pd.Series: Ratio of the latest value to the average of its one- and
            two-year-earlier values, missing unless that average is positive.
    """
    expected = (
        lag_quarterly_values(data, values, quarters=4)
        + lag_quarterly_values(data, values, quarters=8)
    ) / 2
    return values / expected.where(expected.gt(0))


def _standardized_surprise(data: pd.DataFrame, column: str) -> pd.Series:
    """Calculate the 8-quarter standardized unexpected realization of a quarterly item.

    Args:
        data (pd.DataFrame): Data containing ``ticker``, ``period_end`` and ``column``.
        column (str): Discrete quarterly column.

    Returns:
        pd.Series: ``(X - (X_4Q_ago + mean(d))) / std(d)``, with ``d`` the
            year-over-year changes of the previous eight quarters; missing when
            the standard deviation is zero.
    """
    values = numeric_column(data, column)
    year_ago = lag_quarterly_values(data, values, quarters=4)
    stats = calculate_quarterly_rolling_stats(
        data, values - year_ago, quarters=8, lag=1
    )
    deviation = stats['std']
    return (values - year_ago - stats['mean']) / deviation.where(deviation.gt(0))


__all__ = [
    'annual_seasonality_year_one',
    'operating_cash_flow_to_assets_change',
    'quarterly_return_on_assets_change',
    'quarterly_return_on_equity_change',
    'sales_less_inventory_change',
    'sales_less_receivables_change',
    'sales_less_sga_change',
    'standardized_earnings_surprise',
    'standardized_revenue_surprise',
    'tax_expense_change',
    'twelve_seven_momentum',
]
