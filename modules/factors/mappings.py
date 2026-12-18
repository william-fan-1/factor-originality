"""Map factor names to their signal functions and portfolio metadata."""

from collections.abc import Callable
from typing import Literal, TypeAlias, TypedDict

import pandas as pd

from modules.factors.accruals import *
from modules.factors.debt_issuance import *
from modules.factors.investment import *
from modules.factors.low_leverage import *
from modules.factors.low_risk import *
from modules.factors.momentum import *
from modules.factors.profit_growth import *
from modules.factors.profitability import *
from modules.factors.quality import *
from modules.factors.seasonality import *
from modules.factors.short_term_reversal import *
from modules.factors.size import *
from modules.factors.value import *

FactorFunction = Callable[[pd.DataFrame], pd.DataFrame]
FactorDirection: TypeAlias = Literal['high', 'low']


class FactorDefinition(TypedDict):
    """Describe the callable, signal column, and portfolio direction of a factor."""

    column: str
    func: FactorFunction
    direction: FactorDirection


FACTOR_MAPPINGS: dict[str, FactorDefinition] = {
    'cowc_growth': {
        'column': 'cowc_grwth',
        'func': cowc_growth,
        'direction': 'low',
    },
    'operating_accruals_to_assets': {
        'column': 'op_accrl_assts',
        'func': operating_accruals_to_assets,
        'direction': 'low',
    },
    'operating_accruals_percent': {
        'column': 'op_accrls_pct',
        'func': operating_accruals_percent,
        'direction': 'low',
    },
    'total_accruals_assets': {
        'column': 'taccrls_assts',
        'func': total_accruals_assets,
        'direction': 'low',
    },
    'total_accruals_percent': {
        'column': 'taccrls_pct',
        'func': total_accruals_percent,
        'direction': 'low',
    },
    'asset_growth': {
        'column': 'asst_grwth',
        'func': asset_growth,
        'direction': 'low',
    },
    'capex_growth': {
        'column': 'capex_gr1',
        'func': capex_growth,
        'direction': 'low',
    },
    'capex_change': {
        'column': 'capex_gr1_a',
        'func': capex_change,
        'direction': 'low',
    },
    'noa_change': {
        'column': 'noa_gr1_a',
        'func': noa_change,
        'direction': 'low',
    },
    'common_equity_change': {
        'column': 'be_gr1_a',
        'func': common_equity_change,
        'direction': 'low',
    },
    'coa_change': {
        'column': 'coa_gr1_a',
        'func': coa_change,
        'direction': 'low',
    },
    'col_change': {
        'column': 'col_gr1_a',
        'func': col_change,
        'direction': 'high',
    },
    'sales_growth': {
        'column': 'sale_grwth',
        'func': sales_growth,
        'direction': 'low',
    },
    'quarterly_sales_growth': {
        'column': 'sale_grwth_q',
        'func': quarterly_sales_growth,
        'direction': 'high',
    },
    'book_to_market': {
        'column': 'be_me',
        'func': book_to_market,
        'direction': 'high',
    },
    'earnings_to_price': {
        'column': 'e_pe',
        'func': earnings_to_price,
        'direction': 'high',
    },
    'fcf_to_price': {
        'column': 'fcf_me',
        'func': fcf_to_price,
        'direction': 'high',
    },
    'assets_to_market': {
        'column': 'asst_me',
        'func': assets_to_market,
        'direction': 'high',
    },
    'book_to_mev': {
        'column': 'be_mev',
        'func': book_to_mev,
        'direction': 'high',
    },
    'net_stock_issues': {
        'column': 'nsi_12m',
        'func': net_stock_issues,
        'direction': 'low',
    },
    'debt_to_market': {
        'column': 'debt_me',
        'func': debt_to_market,
        'direction': 'high',
    },
    'dividend_yield': {
        'column': 'div12m_me',
        'func': dividend_yield,
        'direction': 'high',
    },
    'ebitda_to_mev': {
        'column': 'ebitda_mev',
        'func': ebitda_to_mev,
        'direction': 'high',
    },
    'net_equity_issuance': {
        'column': 'nei_assts',
        'func': net_equity_issuance,
        'direction': 'low',
    },
    'equity_net_payout': {
        'column': 'ne_payout',
        'func': equity_net_payout,
        'direction': 'high',
    },
    'net_payout_yield': {
        'column': 'npayout_yld',
        'func': net_payout_yield,
        'direction': 'high',
    },
    'net_total_issuance': {
        'column': 'nti_assts',
        'func': net_total_issuance,
        'direction': 'low',
    },
    'op_cash_flow_to_market': {
        'column': 'ocf_me',
        'func': op_cash_flow_to_market,
        'direction': 'high',
    },
    'sales_to_market': {
        'column': 'sale_me',
        'func': sales_to_market,
        'direction': 'high',
    },
    'gross_profit_margin': {
        'column': 'gp_sales',
        'func': gross_profit_margin,
        'direction': 'high',
    },
    'gross_profitability': {
        'column': 'gp_assts',
        'func': gross_profitability,
        'direction': 'high',
    },
    'operating_profitability': {
        'column': 'op_be',
        'func': operating_profitability,
        'direction': 'high',
    },
    'return_on_equity': {
        'column': 'roe',
        'func': return_on_equity,
        'direction': 'high',
    },
    'capital_turnover': {
        'column': 'cap_to',
        'func': capital_turnover,
        'direction': 'high',
    },
    'cbop_to_assets': {
        'column': 'cbop_assts',
        'func': cbop_to_assets,
        'direction': 'high',
    },
    'cbop_to_lagged_assets': {
        'column': 'cbop_assts_l1',
        'func': cbop_to_lagged_assets,
        'direction': 'high',
    },
    'd_gross_margin_minus_d_sales': {
        'column': 'dgp_dsale',
        'func': d_gross_margin_minus_d_sales,
        'direction': 'high',
    },
    'gross_profitability_lagged': {
        'column': 'gp_assts_l1',
        'func': gross_profitability_lagged,
        'direction': 'high',
    },
    'consecutive_earnings_increases': {
        'column': 'ni_inc',
        'func': consecutive_earnings_increases,
        'direction': 'high',
    },
    'quarterly_return_on_assets': {
        'column': 'ni_assts_q',
        'func': quarterly_return_on_assets,
        'direction': 'high',
    },
    'operating_profit_to_assets': {
        'column': 'op_assts',
        'func': operating_profit_to_assets,
        'direction': 'high',
    },
    'operating_profit_to_lagged_assets': {
        'column': 'op_assts_l1',
        'func': operating_profit_to_lagged_assets,
        'direction': 'high',
    },
    'operating_leverage': {
        'column': 'opex_assts',
        'func': operating_leverage,
        'direction': 'high',
    },
    'qmj_profitability': {
        'column': 'qmj_prof',
        'func': qmj_profitability,
        'direction': 'high',
    },
    'assets_turnover': {
        'column': 'assts_to',
        'func': assets_turnover,
        'direction': 'high',
    },
    'twelve_one_momentum': {
        'column': 'mom_12_1',
        'func': twelve_one_momentum,
        'direction': 'high',
    },
    'six_zero_momentum': {
        'column': 'mom_6_0',
        'func': six_zero_momentum,
        'direction': 'high',
    },
    'short_term_reversal': {
        'column': 'st_rev',
        'func': short_term_reversal,
        'direction': 'low',
    },
    'price_to_high_252d': {
        'column': 'prc_high_252',
        'func': price_to_high_252d,
        'direction': 'high',
    },
    'three_one_momentum': {
        'column': 'mom_3_1',
        'func': three_one_momentum,
        'direction': 'high',
    },
    'six_one_momentum': {
        'column': 'mom_6_1',
        'func': six_one_momentum,
        'direction': 'high',
    },
    'nine_one_momentum': {
        'column': 'mom_9_1',
        'func': nine_one_momentum,
        'direction': 'high',
    },
    'eleven_one_seasonality_nonannual': {
        'column': 'seas_11_1na',
        'func': eleven_one_seasonality_nonannual,
        'direction': 'high',
    },
    'dollar_volume_variation': {
        'column': 'dolvol_var_126d',
        'func': dollar_volume_variation,
        'direction': 'low',
    },
    'return_net_operating_assets': {
        'column': 'ebit_bev',
        'func': return_net_operating_assets,
        'direction': 'high',
    },
    'profit_margin': {
        'column': 'ebit_sales',
        'func': profit_margin,
        'direction': 'high',
    },
    'piotroski_f_score': {
        'column': 'f_score',
        'func': piotroski_f_score,
        'direction': 'high',
    },
    'quarterly_return_on_equity': {
        'column': 'niq_be',
        'func': quarterly_return_on_equity,
        'direction': 'high',
    },
    'operating_cash_flow_to_assets': {
        'column': 'ocf_assts',
        'func': operating_cash_flow_to_assets,
        'direction': 'high',
    },
    'turnover_variation': {
        'column': 'turnover_var_126d',
        'func': turnover_variation,
        'direction': 'low',
    },
    'operating_profit_to_book_equity': {
        'column': 'ope_be',
        'func': operating_profit_to_book_equity,
        'direction': 'high',
    },
    'operating_profit_to_lagged_book_equity': {
        'column': 'ope_bel1',
        'func': operating_profit_to_lagged_book_equity,
        'direction': 'high',
    },
    'abnormal_capex': {
        'column': 'capex_abn',
        'func': abnormal_capex,
        'direction': 'low',
    },
    'book_debt_growth': {
        'column': 'debt_gr3',
        'func': book_debt_growth,
        'direction': 'low',
    },
    'financial_liabilities_change': {
        'column': 'fnl_gr1_a',
        'func': financial_liabilities_change,
        'direction': 'low',
    },
    'noncurrent_operating_liabilities_change': {
        'column': 'ncol_gr1_a',
        'func': noncurrent_operating_liabilities_change,
        'direction': 'low',
    },
    'net_financial_assets_change': {
        'column': 'nfna_gr1_a',
        'func': net_financial_assets_change,
        'direction': 'high',
    },
    'net_operating_assets_to_assets': {
        'column': 'noa_assts',
        'func': net_operating_assets_to_assets,
        'direction': 'low',
    },
    'capex_growth_2y': {
        'column': 'capex_gr2',
        'func': capex_growth_2y,
        'direction': 'low',
    },
    'capex_growth_3y': {
        'column': 'capex_gr3',
        'func': capex_growth_3y,
        'direction': 'low',
    },
    'noncurrent_operating_assets_change': {
        'column': 'ncoa_gr1_a',
        'func': noncurrent_operating_assets_change,
        'direction': 'low',
    },
    'net_noncurrent_operating_assets_change': {
        'column': 'nncoa_gr1_a',
        'func': net_noncurrent_operating_assets_change,
        'direction': 'low',
    },
    'long_term_reversal': {
        'column': 'ret_60_12',
        'func': long_term_reversal,
        'direction': 'low',
    },
    'sales_growth_3y': {
        'column': 'sale_gr3',
        'func': sales_growth_3y,
        'direction': 'low',
    },
    'liquidity_of_book_assets': {
        'column': 'aliq_assts',
        'func': liquidity_of_book_assets,
        'direction': 'low',
    },
    'inventory_growth': {
        'column': 'inv_gr1',
        'func': inventory_growth,
        'direction': 'low',
    },
    'inventory_change': {
        'column': 'inv_gr1_a',
        'func': inventory_change,
        'direction': 'low',
    },
    'ppe_inventory_change': {
        'column': 'ppeinv_gr1_a',
        'func': ppe_inventory_change,
        'direction': 'low',
    },
    'liquidity_of_market_assets': {
        'column': 'aliq_mat',
        'func': liquidity_of_market_assets,
        'direction': 'low',
    },
    'book_leverage': {
        'column': 'at_be',
        'func': book_leverage,
        'direction': 'low',
    },
    'cash_to_assets': {
        'column': 'cash_at',
        'func': cash_to_assets,
        'direction': 'high',
    },
    'net_debt_to_price': {
        'column': 'netdebt_me',
        'func': net_debt_to_price,
        'direction': 'low',
    },
    'altman_z_score': {
        'column': 'z_score',
        'func': altman_z_score,
        'direction': 'high',
    },
    'high_low_bid_ask_spread': {
        'column': 'bidaskhl_21d',
        'func': high_low_bid_ask_spread,
        'direction': 'high',
    },
    'rd_to_sales': {
        'column': 'rd_sale',
        'func': rd_to_sales,
        'direction': 'high',
    },
    'rd_capital_to_assets': {
        'column': 'rd5_at',
        'func': rd_capital_to_assets,
        'direction': 'high',
    },
    'tangibility': {
        'column': 'tangibility',
        'func': tangibility,
        'direction': 'high',
    },
    'market_beta_60m': {
        'column': 'beta_60m',
        'func': market_beta_60m,
        'direction': 'low',
    },
    'betting_against_beta': {
        'column': 'betabab_1260d',
        'func': betting_against_beta,
        'direction': 'low',
    },
    'downside_beta': {
        'column': 'betadown_252d',
        'func': downside_beta,
        'direction': 'low',
    },
    'idiosyncratic_volatility_capm_21d': {
        'column': 'ivol_capm_21d',
        'func': idiosyncratic_volatility_capm_21d,
        'direction': 'low',
    },
    'idiosyncratic_volatility_capm_252d': {
        'column': 'ivol_capm_252d',
        'func': idiosyncratic_volatility_capm_252d,
        'direction': 'low',
    },
    'idiosyncratic_volatility_ff3_21d': {
        'column': 'ivol_ff3_21d',
        'func': idiosyncratic_volatility_ff3_21d,
        'direction': 'low',
    },
    'operating_cash_flow_volatility': {
        'column': 'ocfq_saleq_std',
        'func': operating_cash_flow_volatility,
        'direction': 'low',
    },
    'maximum_daily_return': {
        'column': 'rmax1_21d',
        'func': maximum_daily_return,
        'direction': 'low',
    },
    'highest_five_day_return': {
        'column': 'rmax5_21d',
        'func': highest_five_day_return,
        'direction': 'low',
    },
    'return_volatility': {
        'column': 'rvol_21d',
        'func': return_volatility,
        'direction': 'low',
    },
    'share_turnover': {
        'column': 'turnover_126d',
        'func': share_turnover,
        'direction': 'low',
    },
    'zero_trades_1m': {
        'column': 'zero_trades_21d',
        'func': zero_trades_1m,
        'direction': 'high',
    },
    'zero_trades_6m': {
        'column': 'zero_trades_126d',
        'func': zero_trades_6m,
        'direction': 'high',
    },
    'zero_trades_12m': {
        'column': 'zero_trades_252d',
        'func': zero_trades_12m,
        'direction': 'high',
    },
    'sales_less_inventory_change': {
        'column': 'dsale_dinv',
        'func': sales_less_inventory_change,
        'direction': 'high',
    },
    'sales_less_receivables_change': {
        'column': 'dsale_drec',
        'func': sales_less_receivables_change,
        'direction': 'low',
    },
    'sales_less_sga_change': {
        'column': 'dsale_dsga',
        'func': sales_less_sga_change,
        'direction': 'high',
    },
    'quarterly_return_on_assets_change': {
        'column': 'niq_at_chg1',
        'func': quarterly_return_on_assets_change,
        'direction': 'high',
    },
    'quarterly_return_on_equity_change': {
        'column': 'niq_be_chg1',
        'func': quarterly_return_on_equity_change,
        'direction': 'high',
    },
    'standardized_earnings_surprise': {
        'column': 'niq_su',
        'func': standardized_earnings_surprise,
        'direction': 'high',
    },
    'operating_cash_flow_to_assets_change': {
        'column': 'ocf_at_chg1',
        'func': operating_cash_flow_to_assets_change,
        'direction': 'high',
    },
    'twelve_seven_momentum': {
        'column': 'ret_12_7',
        'func': twelve_seven_momentum,
        'direction': 'high',
    },
    'standardized_revenue_surprise': {
        'column': 'saleq_su',
        'func': standardized_revenue_surprise,
        'direction': 'high',
    },
    'annual_seasonality_year_one': {
        'column': 'seas_1_1an',
        'func': annual_seasonality_year_one,
        'direction': 'high',
    },
    'tax_expense_change': {
        'column': 'tax_gr1a',
        'func': tax_expense_change,
        'direction': 'high',
    },
    'qmj_growth': {
        'column': 'qmj_growth',
        'func': qmj_growth,
        'direction': 'high',
    },
    'market_correlation': {
        'column': 'corr_1260d',
        'func': market_correlation,
        'direction': 'low',
    },
    'coskewness': {
        'column': 'coskew_21d',
        'func': coskewness,
        'direction': 'low',
    },
    'net_debt_issuance_to_assets': {
        'column': 'dbnetis_at',
        'func': net_debt_issuance_to_assets,
        'direction': 'low',
    },
    'taxable_income_to_book_income': {
        'column': 'pi_nix',
        'func': taxable_income_to_book_income,
        'direction': 'high',
    },
    'annual_seasonality_years_two_to_five': {
        'column': 'seas_2_5an',
        'func': annual_seasonality_years_two_to_five,
        'direction': 'high',
    },
    'annual_seasonality_years_six_to_ten': {
        'column': 'seas_6_10an',
        'func': annual_seasonality_years_six_to_ten,
        'direction': 'high',
    },
    'short_term_investments_change': {
        'column': 'sti_gr1a',
        'func': short_term_investments_change,
        'direction': 'high',
    },
    'amihud_illiquidity': {
        'column': 'ami_126d',
        'func': amihud_illiquidity,
        'direction': 'high',
    },
    'dollar_trading_volume': {
        'column': 'dolvol_126d',
        'func': dollar_trading_volume,
        'direction': 'low',
    },
    'market_equity': {
        'column': 'market_equity',
        'func': market_equity,
        'direction': 'low',
    },
    'price_per_share': {
        'column': 'prc',
        'func': price_per_share,
        'direction': 'low',
    },
    'research_to_market': {
        'column': 'rd_me',
        'func': research_to_market,
        'direction': 'high',
    },
    'idiosyncratic_skewness_capm_21d': {
        'column': 'iskew_capm_21d',
        'func': idiosyncratic_skewness_capm_21d,
        'direction': 'low',
    },
    'idiosyncratic_skewness_ff3_21d': {
        'column': 'iskew_ff3_21d',
        'func': idiosyncratic_skewness_ff3_21d,
        'direction': 'low',
    },
    'highest_five_day_return_to_volatility': {
        'column': 'rmax5_rvol_21d',
        'func': highest_five_day_return_to_volatility,
        'direction': 'low',
    },
    'return_skewness': {
        'column': 'rskew_21d',
        'func': return_skewness,
        'direction': 'low',
    },
    'book_enterprise_value_to_mev': {
        'column': 'bev_mev',
        'func': book_enterprise_value_to_mev,
        'direction': 'high',
    },
    'equity_payout_yield': {
        'column': 'eqpo_me',
        'func': equity_payout_yield,
        'direction': 'high',
    },
}


def get_factor_mapping(name: str) -> FactorDefinition:
    """Retrieve factor metadata.

    Args:
        name (str): Registered factor name, such as ``'book_to_market'``.

    Returns:
        FactorDefinition: Copy of the factor's callable, column, and direction.
    """
    try:
        return FACTOR_MAPPINGS[name].copy()
    except KeyError as exc:
        available = ', '.join(sorted(FACTOR_MAPPINGS))
        raise KeyError(
            f"Unknown factor '{name}'; available factors: {available}"
        ) from exc


__all__ = [
    'FACTOR_MAPPINGS',
    'FactorDefinition',
    'FactorDirection',
    'FactorFunction',
    'get_factor_mapping',
]
