"""Implement debt issuance factors."""

import pandas as pd

from modules.factors.utils import (
    calculate_trailing_sum,
    drop_invalid_factor,
    lag_quarterly_values,
    require_columns,
)

def abnormal_capex(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical abnormal corporate investment factor - Titman, Wei, and Xie (2004).

    Construction:
        ``CAPEX_SALE(t) / ((CAPEX_SALE(t-12) + CAPEX_SALE(t-24) + CAPEX_SALE(t-36)) / 3) - 1``,
        where ``CAPEX_SALE = TTM CapEx / TTM Sales``.
        JKP: ``capex_abn``, Table 6 p. 24.

    Required cached columns:
        ``ticker``, ``period_end``, ``capital_expenditures``, and ``revenue``.

    Point-in-time handling:
        CapEx (cached as a positive magnitude) and sales are summed over four
        unique fiscal quarters, and the ``t-12``, ``t-24`` and ``t-36`` month lags
        are 4, 8 and 12 unique fiscal quarters. All three lagged ratios are
        required. The first valid signal needs 16 quarters of history, which
        pushes the first valid 2004 observations into 2005.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``capex_abn`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'capital_expenditures', 'revenue'}
    )
    result = data.copy()
    result['_capex_magnitude'] = _numeric(result, 'capital_expenditures').abs()
    capex = calculate_trailing_sum(result, '_capex_magnitude', quarters=4)
    sales = calculate_trailing_sum(result, 'revenue', quarters=4)
    result = result.drop(columns='_capex_magnitude')
    capex_to_sales = capex / sales
    lagged = pd.concat(
        [
            lag_quarterly_values(result, capex_to_sales, quarters=quarters)
            for quarters in (4, 8, 12)
        ],
        axis=1,
    )
    average = lagged.mean(axis=1, skipna=False)
    result['capex_abn'] = capex_to_sales / average - 1
    return drop_invalid_factor(result, 'capex_abn')

def book_debt_growth(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical three-year book debt growth factor - Lyandres, Sun, and Zhang (2008).

    Construction:
        ``Debt growth = DEBT(t) / DEBT(t-36) - 1, DEBT = DLTT + DLC``
        JKP: ``debt_gr3``, Table 6 p. 14.

    Required cached columns:
        ``ticker``, ``period_end``, ``long_term_debt``, and ``short_term_debt``.

    Point-in-time handling:
        Total debt uses the latest available balance sheet and is compared with
        the balance sheet twelve unique fiscal quarters earlier. Either debt item
        may be missing, but not both. The first valid signal needs 13 quarters of
        history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``debt_gr3`` factor column.
    """
    require_columns(
        data, {'ticker', 'period_end', 'long_term_debt', 'short_term_debt'}
    )
    result = data.copy()
    debt = _total_debt(result)
    result['debt_gr3'] = debt / lag_quarterly_values(result, debt, quarters=12) - 1
    return drop_invalid_factor(result, 'debt_gr3')

def financial_liabilities_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change-in-financial-liabilities factor - Richardson et al. (2005).

    Construction:
        ``(FNL(t) - FNL(t-12)) / total_assets(t), FNL = DEBT + PSTK``
        JKP: ``fnl_gr1a``, Table 6 p. 15.

    Required cached columns:
        ``ticker``, ``period_end``, ``long_term_debt``, ``short_term_debt``,
        ``preferred_stock``, and ``total_assets``.

    Point-in-time handling:
        Financial liabilities use the latest available balance sheet and are
        compared with the one four unique fiscal quarters earlier, then scaled by
        the latest total assets. Either debt item may be missing (but not both);
        missing preferred stock is zero. The first valid signal needs five
        quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``fnl_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'long_term_debt', 'short_term_debt',
            'preferred_stock', 'total_assets',
        },
    )
    result = data.copy()
    liabilities = _financial_liabilities(result)
    change = liabilities - lag_quarterly_values(result, liabilities, quarters=4)
    result['fnl_gr1_a'] = change / _numeric(result, 'total_assets')
    return drop_invalid_factor(result, 'fnl_gr1_a')

def net_financial_assets_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change-in-net-financial-assets factor - Richardson et al. (2005).

    Construction:
        ``(NFNA(t) - NFNA(t-12)) / total_assets(t), NFNA = FNA - FNL``,
        ``FNA = IVST + IVAO``, ``FNL = DEBT + PSTK``
        JKP: ``nfna_gr1a``, Table 6 p. 15.

    Required cached columns:
        ``ticker``, ``period_end``, ``short_term_investments``,
        ``investment_and_advances``, ``long_term_debt``, ``short_term_debt``,
        ``preferred_stock``, and ``total_assets``.

    Point-in-time handling:
        Net financial assets use the latest available balance sheet and are
        compared with the one four unique fiscal quarters earlier, then scaled by
        the latest total assets. Missing short-term investments, investment and
        advances, and preferred stock are zero, and either debt item may be
        missing (but not both), as in JKP Table 5. The first valid signal needs
        five quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``nfna_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'short_term_investments',
            'investment_and_advances', 'long_term_debt', 'short_term_debt',
            'preferred_stock', 'total_assets',
        },
    )
    result = data.copy()
    financial_assets = (
        _numeric(result, 'short_term_investments').fillna(0.0)
        + _numeric(result, 'investment_and_advances').fillna(0.0)
    )
    net_assets = financial_assets - _financial_liabilities(result)
    change = net_assets - lag_quarterly_values(result, net_assets, quarters=4)
    result['nfna_gr1_a'] = change / _numeric(result, 'total_assets')
    return drop_invalid_factor(result, 'nfna_gr1_a')

def net_operating_assets_to_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical net-operating-assets-to-assets factor - Hirshleifer, Hou, Teoh, and Zhang (2004).

    Construction:
        ``NOA / A = NOA(t) / total_assets(t), NOA = OA - OL``,
        ``OA = COA + NCOA = (CA - CHE) + (AT - CA - IVAO)``,
        ``OL = COL + NCOL = (CL - DLC) + (LT - CL - DLTT)``
        JKP: ``noa_at``, Table 6 p. 19.

    Required cached columns:
        ``total_assets``, ``current_assets``, ``cash_and_equivalents``,
        ``investment_and_advances``, ``total_liabilities``,
        ``current_liabilities``, ``short_term_debt``, and ``long_term_debt``.

    Point-in-time handling:
        All inputs come from the latest available balance sheet. Missing
        investment and advances and short-term debt are zero (JKP Table 5);
        other missing inputs make the signal missing. No history is needed
        beyond the current filing.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``noa_assts`` factor column.
    """
    require_columns(
        data,
        {
            'total_assets', 'current_assets', 'cash_and_equivalents',
            'investment_and_advances', 'total_liabilities',
            'current_liabilities', 'short_term_debt', 'long_term_debt',
        },
    )
    result = data.copy()
    assets = _numeric(result, 'total_assets')
    current_assets = _numeric(result, 'current_assets')
    current_liabilities = _numeric(result, 'current_liabilities')
    operating_assets = (
        (current_assets - _numeric(result, 'cash_and_equivalents'))
        + (
            assets - current_assets
            - _numeric(result, 'investment_and_advances').fillna(0.0)
        )
    )
    operating_liabilities = (
        (current_liabilities - _numeric(result, 'short_term_debt').fillna(0.0))
        + (
            _numeric(result, 'total_liabilities') - current_liabilities
            - _numeric(result, 'long_term_debt')
        )
    )
    result['noa_assts'] = (operating_assets - operating_liabilities) / assets
    return drop_invalid_factor(result, 'noa_assts')

def noncurrent_operating_liabilities_change(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the canonical change-in-noncurrent-operating-liabilities factor - Richardson et al. (2005).

    Construction:
        ``(NCOL(t) - NCOL(t-12)) / total_assets(t), NCOL = LT - CL - DLTT``
        JKP: ``ncol_gr1a``, Table 6 p. 15.

    Implementation notes:
        ``CL*`` is the cached ``current_liabilities`` (Compustat LCTQ), JKP's
        first preference; its AP + DLC + TXP + LCO fallback is not followed.

    Required cached columns:
        ``ticker``, ``period_end``, ``total_liabilities``,
        ``current_liabilities``, ``long_term_debt``, and ``total_assets``.

    Point-in-time handling:
        Noncurrent operating liabilities use the latest available balance sheet
        and are compared with the one four unique fiscal quarters earlier, then
        scaled by the latest total assets. The first valid signal needs five
        quarters of history.

    Args:
        data (pd.DataFrame): Point-in-time data containing the columns above.

    Returns:
        pd.DataFrame: Copy of the data with a non-null ``ncol_gr1_a`` factor column.
    """
    require_columns(
        data,
        {
            'ticker', 'period_end', 'total_liabilities',
            'current_liabilities', 'long_term_debt', 'total_assets',
        },
    )
    result = data.copy()
    liabilities = (
        _numeric(result, 'total_liabilities')
        - _numeric(result, 'current_liabilities')
        - _numeric(result, 'long_term_debt')
    )
    change = liabilities - lag_quarterly_values(result, liabilities, quarters=4)
    result['ncol_gr1_a'] = change / _numeric(result, 'total_assets')
    return drop_invalid_factor(result, 'ncol_gr1_a')

def _numeric(data: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a column to numeric values.

    Args:
        data (pd.DataFrame): Data containing ``column``.
        column (str): Column to convert.

    Returns:
        pd.Series: Numeric column with unparseable entries set to ``NaN``.
    """
    return pd.to_numeric(data[column], errors='coerce')

def _total_debt(data: pd.DataFrame) -> pd.Series:
    """Calculate JKP ``DEBT* = DLTT + DLC``, allowing one item to be missing.

    Args:
        data (pd.DataFrame): Data containing ``long_term_debt`` and
            ``short_term_debt``.

    Returns:
        pd.Series: Total debt, ``NaN`` only where both items are missing.
    """
    return _numeric(data, 'long_term_debt').add(
        _numeric(data, 'short_term_debt'), fill_value=0.0
    )

def _financial_liabilities(data: pd.DataFrame) -> pd.Series:
    """Calculate JKP ``FNL* = DEBT* + PSTK*``, treating missing preferred stock as zero.

    Args:
        data (pd.DataFrame): Data containing ``long_term_debt``,
            ``short_term_debt``, and ``preferred_stock``.

    Returns:
        pd.Series: Financial liabilities, ``NaN`` where both debt items are missing.
    """
    return _total_debt(data) + _numeric(data, 'preferred_stock').fillna(0.0)

__all__ = [
    'abnormal_capex',
    'book_debt_growth',
    'financial_liabilities_change',
    'net_financial_assets_change',
    'net_operating_assets_to_assets',
    'noncurrent_operating_liabilities_change',
]
