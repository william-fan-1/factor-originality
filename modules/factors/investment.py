"""Implement investment factors."""

import pandas as pd

from modules.factors.momentum import _calculate_momentum
from modules.factors.utils import (
    calculate_trailing_sum,
    drop_invalid_factor,
    lag_quarterly_values,
    require_columns,
)


def asset_growth(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical annual asset-growth factor.

    Construction:
        ``Asset growth = A(t) / A(t-4) - 1``

    Required cached columns:
        ``ticker``, ``period_end``, and ``total_assets``.

    Point-in-time handling:
        Total assets are point-in-time balance-sheet values, and ``t-4`` refers
        to four unique fiscal-quarter observations earlier.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, and ``total_assets`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``asst_grwth`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'total_assets'})
    result = data.copy()
    assets = pd.to_numeric(result['total_assets'], errors='coerce')
    prior_assets = lag_quarterly_values(result, assets, quarters=4)
    result['asst_grwth'] = assets / prior_assets - 1
    return drop_invalid_factor(result, 'asst_grwth')


def capex_growth(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical annual capital-expenditure growth factor.

    Construction:
        ``CapEx growth = TTM CapEx(t) / TTM CapEx(t-4) - 1``

    Required cached columns:
        ``ticker``, ``period_end``, and ``capital_expenditures``.

    Point-in-time handling:
        Quarterly CapEx magnitudes are summed over four unique fiscal quarters,
        and the comparison value is lagged four fiscal quarters.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, and ``capital_expenditures`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``capex_gr1`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'capital_expenditures'})
    result = data.copy()
    result['_capex_magnitude'] = pd.to_numeric(
        result['capital_expenditures'], errors='coerce'
    ).abs()
    trailing_capex = calculate_trailing_sum(
        result, '_capex_magnitude', quarters=4
    )
    prior_capex = lag_quarterly_values(result, trailing_capex, quarters=4)
    result['capex_gr1'] = trailing_capex / prior_capex - 1
    result = result.drop(columns='_capex_magnitude')
    return drop_invalid_factor(result, 'capex_gr1')


def capex_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical asset-scaled capital-expenditure change factor.

    Construction:
        ``CapEx change = (TTM CapEx(t) - TTM CapEx(t-4)) / A(t)``

    Required cached columns:
        ``ticker``, ``period_end``, ``capital_expenditures``, and
        ``total_assets``.

    Point-in-time handling:
        Quarterly CapEx magnitudes are summed over four unique fiscal quarters,
        compared with the TTM value four fiscal quarters earlier, and scaled by
        current point-in-time assets.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``capital_expenditures``, and ``total_assets`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``capex_gr1_a`` factor column.
    """
    require_columns(
        data,
        {'ticker', 'period_end', 'capital_expenditures', 'total_assets'},
    )
    result = data.copy()
    result['_capex_magnitude'] = pd.to_numeric(
        result['capital_expenditures'], errors='coerce'
    ).abs()
    trailing_capex = calculate_trailing_sum(
        result, '_capex_magnitude', quarters=4
    )
    prior_capex = lag_quarterly_values(result, trailing_capex, quarters=4)
    assets = pd.to_numeric(result['total_assets'], errors='coerce')
    result['capex_gr1_a'] = (trailing_capex - prior_capex) / assets
    result = result.drop(columns='_capex_magnitude')
    return drop_invalid_factor(result, 'capex_gr1_a')


def noa_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical asset-scaled net-operating-assets change factor.

    Construction:
        ``NOA change = (NOA(t) - NOA(t-4)) / A(t)``

    Required cached columns:
        ``ticker``, ``period_end``, ``total_assets``, ``total_liabilities``,
        ``cash_and_equivalents``, ``short_term_debt``, and ``long_term_debt``.

    Point-in-time handling:
        All inputs are point-in-time balance-sheet values, and the comparison
        value is lagged four unique fiscal-quarter observations.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``total_assets``, ``total_liabilities``,
            ``cash_and_equivalents``, ``short_term_debt``, and
            ``long_term_debt`` columns.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``noa_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker',
            'period_end',
            'total_assets',
            'total_liabilities',
            'cash_and_equivalents',
            'short_term_debt',
            'long_term_debt',
        },
    )
    result = data.copy()
    assets = pd.to_numeric(result['total_assets'], errors='coerce')
    liabilities = pd.to_numeric(result['total_liabilities'], errors='coerce')
    cash = pd.to_numeric(result['cash_and_equivalents'], errors='coerce')
    short_debt = pd.to_numeric(result['short_term_debt'], errors='coerce')
    long_debt = pd.to_numeric(result['long_term_debt'], errors='coerce')
    net_operating_assets = (
        (assets - cash) - (liabilities - short_debt - long_debt)
    )
    prior_noa = lag_quarterly_values(
        result, net_operating_assets, quarters=4
    )
    result['noa_gr1_a'] = (net_operating_assets - prior_noa) / assets
    return drop_invalid_factor(result, 'noa_gr1_a')

def common_equity_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate change in common equity scaled by assets.

    Construction:
        ``(shareholders_equity_t - shareholders_equity_t-4q) / total_assets_t``

    Required cached columns:
        ticker, period_end, shareholders_equity, total_assets

    Point-in-time handling:
        Use only financial statements whose ``filing_timestamp`` is available by the
        measurement date. Quarterly accounting lags refer to unique fiscal quarters;
        flow variables are TTM sums when the JKP characteristic is annual. Market
        equity is ``close * shares_outstanding`` (or the PIT-equivalent market-cap
        field after the price/fundamental merge).

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``shareholders_equity``, and ``total_assets``.

    Returns:
        pd.DataFrame: Input data with a non-null ``be_gr1_a`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'shareholders_equity', 'total_assets'}
    )
    result = data.copy()
    equity = pd.to_numeric(result['shareholders_equity'], errors='coerce')
    assets = pd.to_numeric(result['total_assets'], errors='coerce')
    lagged_equity = lag_quarterly_values(result, equity, quarters=4)
    result['be_gr1_a'] = (equity - lagged_equity) / assets
    return drop_invalid_factor(result, 'be_gr1_a')


def coa_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate change in current operating assets.

    Construction:
        ``(COA_t - COA_t-4q) / total_assets_t, where COA = current_assets - cash_and_equivalents``

    Required cached columns:
        ticker, period_end, current_assets, cash_and_equivalents, total_assets

    Point-in-time handling:
        Use only financial statements whose ``filing_timestamp`` is available by the
        measurement date. Quarterly accounting lags refer to unique fiscal quarters;
        flow variables are TTM sums when the JKP characteristic is annual. Market
        equity is ``close * shares_outstanding`` (or the PIT-equivalent market-cap
        field after the price/fundamental merge).

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``current_assets``, ``cash_and_equivalents``, and
            ``total_assets``.

    Returns:
        pd.DataFrame: Input data with a non-null ``coa_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'current_assets',
            'cash_and_equivalents', 'total_assets',
        },
    )
    result = data.copy()
    current_assets = pd.to_numeric(result['current_assets'], errors='coerce')
    cash = pd.to_numeric(result['cash_and_equivalents'], errors='coerce')
    assets = pd.to_numeric(result['total_assets'], errors='coerce')
    current_operating_assets = current_assets - cash
    lagged_coa = lag_quarterly_values(
        result, current_operating_assets, quarters=4
    )
    result['coa_gr1_a'] = (current_operating_assets - lagged_coa) / assets
    return drop_invalid_factor(result, 'coa_gr1_a')


def col_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate change in current operating liabilities.

    Construction:
        ``(COL_t - COL_t-4q) / total_assets_t, where COL = current_liabilities - short_term_debt``

    Required cached columns:
        ticker, period_end, current_liabilities, short_term_debt, total_assets

    Point-in-time handling:
        Use only financial statements whose ``filing_timestamp`` is available by the
        measurement date. Quarterly accounting lags refer to unique fiscal quarters;
        flow variables are TTM sums when the JKP characteristic is annual. Market
        equity is ``close * shares_outstanding`` (or the PIT-equivalent market-cap
        field after the price/fundamental merge).

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, ``current_liabilities``, ``short_term_debt``, and
            ``total_assets``.

    Returns:
        pd.DataFrame: Input data with a non-null ``col_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'current_liabilities',
            'short_term_debt', 'total_assets',
        },
    )
    result = data.copy()
    current_liabilities = pd.to_numeric(
        result['current_liabilities'], errors='coerce'
    )
    short_term_debt = pd.to_numeric(
        result['short_term_debt'], errors='coerce'
    )
    assets = pd.to_numeric(result['total_assets'], errors='coerce')
    current_operating_liabilities = current_liabilities - short_term_debt
    lagged_col = lag_quarterly_values(
        result, current_operating_liabilities, quarters=4
    )
    result['col_gr1_a'] = (current_operating_liabilities - lagged_col) / assets
    return drop_invalid_factor(result, 'col_gr1_a')


def sales_growth(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate one-year sales growth.

    Construction:
        ``TTM revenue_t / TTM revenue_t-4q - 1``

    Required cached columns:
        ticker, period_end, revenue

    Point-in-time handling:
        Use only financial statements whose ``filing_timestamp`` is available by the
        measurement date. Quarterly accounting lags refer to unique fiscal quarters;
        flow variables are TTM sums when the JKP characteristic is annual. Market
        equity is ``close * shares_outstanding`` (or the PIT-equivalent market-cap
        field after the price/fundamental merge).

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, and ``revenue``.

    Returns:
        pd.DataFrame: Input data with a non-null ``sale_grwth`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'revenue'})
    result = data.copy()
    revenue = calculate_trailing_sum(result, 'revenue', quarters=4)
    lagged_revenue = lag_quarterly_values(result, revenue, quarters=4)
    result['sale_grwth'] = revenue / lagged_revenue - 1
    return drop_invalid_factor(result, 'sale_grwth')


def quarterly_sales_growth(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate one-quarter sales growth.

    Construction:
        ``revenue_q,t / revenue_q,t-1q - 1``

    Required cached columns:
        ticker, period_end, revenue

    Point-in-time handling:
        Use only financial statements whose ``filing_timestamp`` is available by the
        measurement date. Quarterly accounting lags refer to unique fiscal quarters;
        flow variables are TTM sums when the JKP characteristic is annual. Market
        equity is ``close * shares_outstanding`` (or the PIT-equivalent market-cap
        field after the price/fundamental merge).

    Implementation notes:
        Use raw quarterly revenue rather than a TTM sum.

    Args:
        data (pd.DataFrame): Point-in-time data containing ``ticker``,
            ``period_end``, and quarterly ``revenue``.

    Returns:
        pd.DataFrame: Input data with a non-null ``sale_grwth_q`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'revenue'})
    result = data.copy()
    revenue = pd.to_numeric(result['revenue'], errors='coerce')
    lagged_revenue = lag_quarterly_values(result, revenue, quarters=1)
    result['sale_grwth_q'] = revenue / lagged_revenue - 1
    return drop_invalid_factor(result, 'sale_grwth_q')


def capex_growth_2y(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical two-year CAPEX growth factor - Anderson and Garcia-Feijoo (2006).

    Construction:
        ``TTM CapEx(t) / TTM CapEx(t-24) - 1``
        JKP: ``capx_gr2``, Table 6 p. 23.

    Required cached columns:
        ``ticker``, ``period_end``, and ``capital_expenditures``.

    Point-in-time handling:
        Quarterly CapEx magnitudes (cached as positive values) are summed over
        four unique fiscal quarters and compared with the TTM value eight
        fiscal quarters earlier. Growth is missing unless the lagged value is
        positive (Table 5 footnote 5). The first valid signal needs 12 quarters
        of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``capex_gr2`` factor column.
    """
    return _capex_growth(data, quarters=8, column='capex_gr2')


def capex_growth_3y(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical three-year CAPEX growth factor - Anderson and Garcia-Feijoo (2006).

    Construction:
        ``TTM CapEx(t) / TTM CapEx(t-36) - 1``
        JKP: ``capx_gr3``, Table 6 p. 23.

    Required cached columns:
        ``ticker``, ``period_end``, and ``capital_expenditures``.

    Point-in-time handling:
        Quarterly CapEx magnitudes (cached as positive values) are summed over
        four unique fiscal quarters and compared with the TTM value twelve
        fiscal quarters earlier. Growth is missing unless the lagged value is
        positive (Table 5 footnote 5). The first valid signal needs 16 quarters
        of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``capex_gr3`` factor column.
    """
    return _capex_growth(data, quarters=12, column='capex_gr3')


def sales_growth_3y(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical three-year sales growth factor - Lakonishok, Shleifer, and Vishny (1994).

    Construction:
        ``TTM Sales(t) / TTM Sales(t-36) - 1``
        JKP: ``sale_gr3``, Table 6 p. 15.

    Required cached columns:
        ``ticker``, ``period_end``, and ``revenue``.

    Point-in-time handling:
        Quarterly revenue is summed over four unique fiscal quarters and
        compared with the TTM value twelve fiscal quarters earlier. Growth is
        missing unless the lagged value is positive (Table 5 footnote 5). The
        first valid signal needs 16 quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``sale_gr3`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'revenue'})
    result = data.copy()
    result['_revenue'] = _numeric(result, 'revenue')
    revenue = calculate_trailing_sum(result, '_revenue', quarters=4)
    prior_revenue = lag_quarterly_values(result, revenue, quarters=12)
    result['sale_gr3'] = revenue / prior_revenue.where(prior_revenue > 0) - 1
    result = result.drop(columns='_revenue')
    return drop_invalid_factor(result, 'sale_gr3')


def noncurrent_operating_assets_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in noncurrent operating assets - Richardson et al. (2005).

    Construction:
        ``(NCOA(t) - NCOA(t-12)) / total_assets(t), NCOA = AT - CA - IVAO``
        JKP: ``ncoa_gr1a``, Table 6 p. 15.

    Required cached columns:
        ``ticker``, ``period_end``, ``total_assets``, ``current_assets``,
        and ``investment_and_advances``.

    Point-in-time handling:
        Missing investment and advances are treated as zero. NCOA uses the
        latest available balance sheet and is compared with the one four
        unique fiscal quarters earlier, then scaled by the latest total
        assets. The first valid signal needs five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ncoa_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'total_assets', 'current_assets',
            'investment_and_advances',
        },
    )
    result = data.copy()
    ncoa = _noncurrent_operating_assets(result)
    change = ncoa - lag_quarterly_values(result, ncoa, quarters=4)
    result['ncoa_gr1_a'] = change / _numeric(result, 'total_assets')
    return drop_invalid_factor(result, 'ncoa_gr1_a')


def net_noncurrent_operating_assets_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in net noncurrent operating assets - Richardson et al. (2005).

    Construction:
        ``(NNCOA(t) - NNCOA(t-12)) / total_assets(t), NNCOA = NCOA - NCOL``,
        ``NCOA = AT - CA - IVAO``, ``NCOL = LT - CL - DLTT``
        JKP: ``nncoa_gr1a``, Table 6 pp. 15-16.

    Implementation notes:
        ``CL*`` is the cached ``current_liabilities`` (Compustat LCTQ), JKP's
        first preference; its AP + DLC + TXP + LCO fallback is not followed.

    Required cached columns:
        ``ticker``, ``period_end``, ``total_assets``, ``current_assets``,
        ``investment_and_advances``, ``total_liabilities``,
        ``current_liabilities``, and ``long_term_debt``.

    Point-in-time handling:
        Missing investment and advances are treated as zero; other missing
        inputs make the signal missing. NNCOA uses the latest available
        balance sheet and is compared with the one four unique fiscal quarters
        earlier, then scaled by the latest total assets. The first valid
        signal needs five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``nncoa_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'total_assets', 'current_assets',
            'investment_and_advances', 'total_liabilities',
            'current_liabilities', 'long_term_debt',
        },
    )
    result = data.copy()
    noncurrent_liabilities = (
        _numeric(result, 'total_liabilities')
        - _numeric(result, 'current_liabilities')
        - _numeric(result, 'long_term_debt')
    )
    nncoa = _noncurrent_operating_assets(result) - noncurrent_liabilities
    change = nncoa - lag_quarterly_values(result, nncoa, quarters=4)
    result['nncoa_gr1_a'] = change / _numeric(result, 'total_assets')
    return drop_invalid_factor(result, 'nncoa_gr1_a')


def long_term_reversal(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical long-term reversal factor - De Bondt and Thaler (1985).

    Construction:
        ``RI(t-12) / RI(t-60) - 1``
        JKP: ``ret_60_12``, Table 7 p. 28.

    Required cached columns:
        ``ticker``, ``date``, and ``adjusted_close``.

    Point-in-time handling:
        Prices are selected from the latest trading date on or before each
        calendar-month lag (12 and 60 months back). The first valid signal
        needs five years of price history.

    Args:
        data (pd.DataFrame): Daily point-in-time security panel.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ret_60_12`` factor column.
    """
    return _calculate_momentum(data, 12, 60, 'ret_60_12')


def inventory_growth(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical one-year inventory growth factor - Belo and Lin (2012).

    Construction:
        ``INVT(t) / INVT(t-12) - 1``
        JKP: ``inv_gr1``, Table 6 p. 24.

    Required cached columns:
        ``ticker``, ``period_end``, and ``inventories``.

    Point-in-time handling:
        Inventories are balance-sheet values compared with the value four
        unique fiscal quarters earlier. Growth is missing unless the lagged
        value is positive (Table 5 footnote 5). The first valid signal needs
        five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``inv_gr1`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'inventories'})
    result = data.copy()
    inventories = _numeric(result, 'inventories')
    prior = lag_quarterly_values(result, inventories, quarters=4)
    result['inv_gr1'] = inventories / prior.where(prior > 0) - 1
    return drop_invalid_factor(result, 'inv_gr1')


def inventory_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical asset-scaled inventory change factor - Thomas and Zhang (2002).

    Construction:
        ``(INVT(t) - INVT(t-12)) / total_assets(t)``
        JKP: ``inv_gr1a``, Table 6 p. 14.

    Required cached columns:
        ``ticker``, ``period_end``, ``inventories``, and ``total_assets``.

    Point-in-time handling:
        Inventories use the latest balance sheet and are compared with the one
        four unique fiscal quarters earlier, then scaled by latest total
        assets. The first valid signal needs five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``inv_gr1_a`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'inventories', 'total_assets'}
    )
    result = data.copy()
    inventories = _numeric(result, 'inventories')
    change = inventories - lag_quarterly_values(result, inventories, quarters=4)
    result['inv_gr1_a'] = change / _numeric(result, 'total_assets')
    return drop_invalid_factor(result, 'inv_gr1_a')


def ppe_inventory_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change in PP&E plus inventories - Lyandres et al. (2008).

    Construction:
        ``(PPEINV(t) - PPEINV(t-12)) / AT(t-12), PPEINV = PPEGT + INVT``
        JKP: ``ppeinv_gr1a``, Table 6 p. 23.

    Required cached columns:
        ``ticker``, ``period_end``, ``gross_property_plant_equipment``,
        ``inventories``, and ``total_assets``.

    Point-in-time handling:
        Both PPEGT and INVT must be reported. PPEINV uses the latest balance
        sheet and is compared with the one four unique fiscal quarters
        earlier, scaled by assets four quarters earlier (must be positive).
        The first valid signal needs five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ppeinv_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'gross_property_plant_equipment',
            'inventories', 'total_assets',
        },
    )
    result = data.copy()
    ppeinv = (
        _numeric(result, 'gross_property_plant_equipment')
        + _numeric(result, 'inventories')
    )
    prior_ppeinv = lag_quarterly_values(result, ppeinv, quarters=4)
    prior_assets = lag_quarterly_values(
        result, _numeric(result, 'total_assets'), quarters=4
    )
    result['ppeinv_gr1_a'] = (ppeinv - prior_ppeinv) / prior_assets.where(
        prior_assets > 0
    )
    return drop_invalid_factor(result, 'ppeinv_gr1_a')


def liquidity_of_book_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical liquidity of book assets factor - Ortiz-Molina and Phillips (2014).

    Construction:
        ``ALIQ(t) / AT(t-12)``, where
        ``ALIQ = CHE + 0.75 * COA + 0.5 * (AT - CA - INTAN)`` and
        ``COA = CA - CHE``
        JKP: ``aliq_at``, Table 5 p. 13 and Table 6 p. 24.

    Required cached columns:
        ``ticker``, ``period_end``, ``cash_and_equivalents``,
        ``current_assets``, ``total_assets``, and ``intangible_assets``.

    Point-in-time handling:
        Missing intangibles are treated as zero (Table 5). ALIQ uses the
        latest balance sheet and is scaled by total assets four unique fiscal
        quarters earlier (must be positive). The first valid signal needs five
        quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``aliq_assts`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'cash_and_equivalents',
            'current_assets', 'total_assets', 'intangible_assets',
        },
    )
    result = data.copy()
    cash = _numeric(result, 'cash_and_equivalents')
    current_assets = _numeric(result, 'current_assets')
    assets = _numeric(result, 'total_assets')
    intangibles = _numeric(result, 'intangible_assets').fillna(0.0)
    liquidity = (
        cash
        + 0.75 * (current_assets - cash)
        + 0.5 * (assets - current_assets - intangibles)
    )
    prior_assets = lag_quarterly_values(result, assets, quarters=4)
    result['aliq_assts'] = liquidity / prior_assets.where(prior_assets > 0)
    return drop_invalid_factor(result, 'aliq_assts')


def _capex_growth(
    data: pd.DataFrame, quarters: int, column: str
) -> pd.DataFrame:
    """Calculate TTM CapEx growth over a multi-quarter horizon.

    Args:
        data (pd.DataFrame): Point-in-time data with ``capital_expenditures``.
        quarters (int): Unique fiscal quarters between the compared TTM sums.
        column (str): Name of the resulting factor column.

    Returns:
        pd.DataFrame: Data with a non-null ``column`` factor column.
    """
    require_columns(data, {'ticker', 'period_end', 'capital_expenditures'})
    result = data.copy()
    result['_capex_magnitude'] = _numeric(result, 'capital_expenditures').abs()
    trailing_capex = calculate_trailing_sum(
        result, '_capex_magnitude', quarters=4
    )
    prior_capex = lag_quarterly_values(
        result, trailing_capex, quarters=quarters
    )
    result[column] = trailing_capex / prior_capex.where(prior_capex > 0) - 1
    result = result.drop(columns='_capex_magnitude')
    return drop_invalid_factor(result, column)


def _noncurrent_operating_assets(data: pd.DataFrame) -> pd.Series:
    """Calculate JKP ``NCOA* = AT* - CA* - IVAO``, treating missing IVAO as zero.

    Args:
        data (pd.DataFrame): Data containing ``total_assets``,
            ``current_assets``, and ``investment_and_advances``.

    Returns:
        pd.Series: Noncurrent operating assets.
    """
    return (
        _numeric(data, 'total_assets')
        - _numeric(data, 'current_assets')
        - _numeric(data, 'investment_and_advances').fillna(0.0)
    )


def _numeric(data: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a column to numeric values.

    Args:
        data (pd.DataFrame): Data containing ``column``.
        column (str): Column to convert.

    Returns:
        pd.Series: Numeric column with unparseable entries set to ``NaN``.
    """
    return pd.to_numeric(data[column], errors='coerce')


__all__ = [
    'asset_growth',
    'capex_change',
    'capex_growth',
    'capex_growth_2y',
    'capex_growth_3y',
    'coa_change',
    'col_change',
    'common_equity_change',
    'inventory_change',
    'inventory_growth',
    'liquidity_of_book_assets',
    'long_term_reversal',
    'net_noncurrent_operating_assets_change',
    'noa_change',
    'noncurrent_operating_assets_change',
    'ppe_inventory_change',
    'quarterly_sales_growth',
    'sales_growth',
    'sales_growth_3y',
]
