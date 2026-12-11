import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

TRADING_DAYS_PER_YEAR = 252.0


class InfeasibleRiskError(ValueError):
    """Raised when the requested risk_level is below the minimum achievable volatility."""


def optimize_markowitz(
    returns_matrix: np.ndarray,
    tickers: list[str],
    risk_level: float,
    max_weight: float,
) -> dict[str, float]:
    """Compute optimal long-only portfolio weights using Markowitz Mean-Variance with Ledoit-Wolf covariance."""
    n_assets = len(tickers)

    mu = np.mean(returns_matrix, axis=0) * TRADING_DAYS_PER_YEAR
    cov = LedoitWolf().fit(returns_matrix).covariance_ * TRADING_DAYS_PER_YEAR

    def portfolio_volatility(weights: np.ndarray) -> float:
        return float(np.sqrt(np.dot(weights.T, np.dot(cov, weights))))

    # Build a feasible starting point respecting max_weight and sum(w) == 1
    init_weights = np.zeros(n_assets, dtype=np.float64)
    remaining = 1.0
    for i in range(n_assets):
        alloc = min(max_weight, remaining)
        init_weights[i] = alloc
        remaining -= alloc

    bounds = [(0.0, max_weight) for _ in range(n_assets)]
    budget_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    # 1. Solve Global Minimum Variance Portfolio (GMVP) to check feasibility of risk_level
    gmvp_res = minimize(
        portfolio_volatility,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=[budget_constraint],
        options={"ftol": 1e-10, "maxiter": 1000},
    )
    if not gmvp_res.success:
        raise RuntimeError(f"Failed to compute minimum variance portfolio: {gmvp_res.message}")

    min_achievable_vol = portfolio_volatility(gmvp_res.x)
    if risk_level < min_achievable_vol - 1e-6:
        raise InfeasibleRiskError(
            f"risk_level={risk_level} is infeasible for max_weight={max_weight}. "
            f"Minimum achievable annualized volatility is {min_achievable_vol:.4f}."
        )

    # 2. Maximize expected return subject to annualized volatility <= risk_level
    risk_constraint = {"type": "ineq", "fun": lambda w: risk_level - portfolio_volatility(w)}
    opt_res = minimize(
        lambda w: -np.dot(mu, w),
        gmvp_res.x,
        method="SLSQP",
        bounds=bounds,
        constraints=[budget_constraint, risk_constraint],
        options={"ftol": 1e-10, "maxiter": 1000},
    )
    if not opt_res.success:
        raise RuntimeError(f"Optimizer failed to converge: {opt_res.message}")

    weights = np.clip(opt_res.x, 0.0, max_weight)
    weights[weights < 1e-6] = 0.0

    diff = 1.0 - np.sum(weights)
    if abs(diff) > 0:
        adjustable = np.where((weights > 0) & (weights + diff <= max_weight))[0]
        if len(adjustable) > 0:
            weights[adjustable[0]] += diff

    return {ticker: round(float(w), 6) for ticker, w in zip(tickers, weights)}
