"""Module for identifying principal components."""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SEED = 42

def parallel_analysis(
    returns: np.ndarray, 
    n_iter: int = 1000,
    percentile: int = 95
) -> int:
    """Perform parallel analysis to determine number of principal components to analyze 
    in the data:
    1. Generate eigenvalues from correlation structure in the data
    2. Simulate `n_iter` random variations of the data
    3. Keep the eigenvalues that beat the 95th percentile of their corresponding random eigenvalue    

    Args:
        returns (np.ndarray): Scaled monthly factor returns across a period.
        n_iter (int): The number of iterations to run.
        percentile (int): The percentile to beat. 

    Returns:
        int: The number of components to use for PCA analysis.
    """
    np.random.seed(SEED)
    returns = np.asarray(returns, dtype=float)
    T, K = returns.shape

    # Get eigenvalues from correlation matrix
    real_eigenvalues = np.linalg.eigvalsh(np.corrcoef(returns.T))[::-1]
    
    null_eigenvalues = np.zeros((n_iter, K))
    for i in range(n_iter):
        # Randomly generate a permutation of factor returns
        permuted = np.apply_along_axis(np.random.permutation, 0, returns)
        null_eigenvalues[i] = np.linalg.eigvalsh(np.corrcoef(permuted.T))[::-1]
    
    # Keep the real eigenvalue beat the 95th percentile of what the 
    # k-th eigenvalue looks like under no correlation
    thresholds = np.percentile(null_eigenvalues, percentile, axis=0)
    return int(np.sum(real_eigenvalues > thresholds))

def view_principal_components(
    returns: pd.DataFrame,
    n_components: int | None = None,
) -> pd.DataFrame:
    """Perform PCA to see how factors contribute principal component loadings.
    Conceptually, PCA determines which underlying "axes" drive the most variation
    in the data. By performing PCA on monthly factor returns, I am hoping to see 
    how factors group together.

    Args:
        returns: Chronologically sorted monthly factor returns across a period.
        n_components: Number of components to keep, or ``None`` to choose it
            with parallel analysis.

    Returns:
        pd.DataFrame: A DataFrame holding principal component loadings.
    """
    factor_names = returns.columns

    # Scale data before parallel analysis + PCA
    scaler = StandardScaler()
    returns = scaler.fit_transform(returns)

    if n_components is None:
        n_components = parallel_analysis(returns, n_iter=1000, percentile=95)
    pca = PCA(n_components=n_components)
    pca.fit(returns)

    # Extract loadings
    loadings = pd.DataFrame(
        pca.components_.T,          
        index=factor_names,         
        columns=[f'PC{i+1}' for i in range(n_components)],
    )

    order = loadings['PC1'].abs().sort_values(ascending=False).index
    return loadings.loc[order]


def leave_one_out_r_squared(
    returns: pd.DataFrame,
    n_components: int,
    alpha: float = 0.05,
    shift_test: bool = False,
) -> pd.DataFrame:
    """Measure how much of each factor the other factors' components explain.

    The components of a full-sample PCA contain the factor being tested, so its
    loading on them is partly mechanical. Here each factor is left out: PCA is fit
    on the remaining factors only, and the left-out factor's monthly return is
    regressed on those components' scores. The F-test of the joint null that all
    slopes are zero is corrected across factors with Benjamini-Hochberg.

    ``n_components`` is fixed across factors (typically from parallel analysis on
    the full panel) because re-running parallel analysis for every factor is slow
    and would let the component count vary from factor to factor.

    Args:
        returns (pd.DataFrame): Monthly factor returns, one column per factor.
        n_components (int): Number of components to keep in every fit.
        alpha (float): False discovery rate for the adjusted p-values.
        shift_test (bool): If true, also compute a circular-shift p-value that does
            not assume normal errors or fixed regressors. The left-out factor's
            return series is rotated by every shift from 1 to T-1 months, which
            breaks its alignment with the components but keeps its own serial
            dependence and volatility clustering (except at one seam), and its
            R-squared is recomputed against the same scores. There are only T-1
            shifts, so the smallest possible p-value is 1/T.

    Returns:
        pd.DataFrame: One row per factor with ``r_squared``, ``f_stat``, ``p_value``,
            ``p_adjusted``, ``explained`` (the null of no explanation is rejected
            at ``alpha`` after adjustment), plus the intercept ``alpha`` and its
            ``alpha_t``. With ``shift_test``, also ``p_shift``, ``p_shift_adjusted``
            and ``explained_shift``.
    """
    T, K = returns.shape
    dof = T - n_components - 1
    shifts = (np.arange(T)[:, None] - np.arange(1, T)[None, :]) % T
    rows = {}
    for name in returns.columns:
        others = returns.drop(columns=name)
        scaled = StandardScaler().fit_transform(others)
        scores = PCA(n_components=n_components).fit_transform(scaled)
        X = np.column_stack([np.ones(T), scores])
        y = returns[name].to_numpy(dtype=float)
        coefficients = np.linalg.lstsq(X, y, rcond=None)[0]
        residuals = y - X @ coefficients
        r_squared = 1 - (residuals ** 2).sum() / ((y - y.mean()) ** 2).sum()
        f_stat = (r_squared / n_components) / ((1 - r_squared) / dof)
        standard_error = np.sqrt(
            (residuals ** 2).sum() / dof * np.linalg.inv(X.T @ X)[0, 0]
        )
        rows[name] = {
            'r_squared': r_squared,
            'f_stat': f_stat,
            'p_value': stats.f.sf(f_stat, n_components, dof),
            'alpha': coefficients[0],
            'alpha_t': coefficients[0] / standard_error,
        }
        if shift_test:
            # Orthonormal basis of the centered scores: R-squared of any series is
            # the share of its centered sum of squares inside that span.
            basis, _ = np.linalg.qr(scores - scores.mean(axis=0))
            centered = y - y.mean()
            rotated = centered[shifts]
            null_r_squared = ((basis.T @ rotated) ** 2).sum(axis=0) / (centered ** 2).sum()
            rows[name]['p_shift'] = (1 + np.sum(null_r_squared >= r_squared)) / T
    result = pd.DataFrame.from_dict(rows, orient='index')
    result['p_adjusted'] = stats.false_discovery_control(result['p_value'], method='bh')
    result['explained'] = result['p_adjusted'] < alpha
    columns = ['r_squared', 'f_stat', 'p_value', 'p_adjusted', 'explained', 'alpha', 'alpha_t']
    if shift_test:
        result['p_shift_adjusted'] = stats.false_discovery_control(
            result['p_shift'], method='bh'
        )
        result['explained_shift'] = result['p_shift_adjusted'] < alpha
        columns += ['p_shift', 'p_shift_adjusted', 'explained_shift']
    return result[columns]
