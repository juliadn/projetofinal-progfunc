import numpy as np


def annualized_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    return float(np.dot(weights, mean_returns) * 252)


def annualized_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    variance = float(weights @ cov_matrix @ weights)
    return float(np.sqrt(max(variance, 0.0)) * np.sqrt(252))


def sharpe_ratio(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray) -> float:
    mu = annualized_return(weights, mean_returns)
    sigma = annualized_volatility(weights, cov_matrix)
    return mu / sigma if sigma > 0.0 else float("-inf")


def best_in_batch(
    weights_batch: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
) -> tuple[int, float]:
    """Pure function: returns (index, sharpe) of the best portfolio in a weight matrix."""
    mu = (weights_batch @ mean_returns) * 252
    var = np.einsum("ij,jk,ik->i", weights_batch, cov_matrix, weights_batch)
    sigma = np.sqrt(np.maximum(var, 0.0)) * np.sqrt(252)
    sr = np.where(sigma > 0.0, mu / sigma, -np.inf)
    idx = int(sr.argmax())
    return idx, float(sr[idx])
