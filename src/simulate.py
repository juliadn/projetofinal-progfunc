"""
Parallel portfolio simulation.

simulate_combination() is a pure function:
  - same (combo, n_simulations, seed) → same output
  - no shared mutable state; worker processes receive data via initializer (read-only)
  - no I/O side effects

Pipeline (functional):
  combinations |> map(simulate_combination) |> reduce(max by sharpe)
"""

import multiprocessing as mp
from itertools import combinations
from typing import Any

import numpy as np

from portfolio import best_in_batch

# ---------------------------------------------------------------------------
# Process-local read-only state (set once per worker via pool initializer)
# ---------------------------------------------------------------------------
_returns: np.ndarray | None = None
_tickers: list[str] | None = None

MAX_WEIGHT = 0.20
BATCH_SIZE = 100_000


def _init_worker(returns_array: np.ndarray, tickers: list[str]) -> None:
    global _returns, _tickers
    _returns = returns_array
    _tickers = tickers


# ---------------------------------------------------------------------------
# Pure simulation function
# ---------------------------------------------------------------------------
def simulate_combination(args: tuple) -> dict[str, Any] | None:
    """
    Pure function — evaluates 1M random portfolios for one asset combination.

    Args:
        args: (combo_indices, n_simulations, seed)

    Returns:
        dict with best portfolio metrics, or None if no valid portfolio found.
    """
    combo_indices, n_simulations, seed = args

    returns_subset = _returns[:, list(combo_indices)]
    mean_returns = returns_subset.mean(axis=0)
    cov_matrix = np.cov(returns_subset.T)
    n_assets = len(combo_indices)

    rng = np.random.default_rng(seed)

    best_sr = float("-inf")
    best_weights: np.ndarray | None = None

    remaining = n_simulations
    while remaining > 0:
        size = min(BATCH_SIZE, remaining)
        remaining -= size

        # Dirichlet guarantees sum=1 and w_i >= 0
        w = rng.dirichlet(np.ones(n_assets), size=size)

        # Apply concentration constraint (w_i <= 20%)
        valid = (w <= MAX_WEIGHT).all(axis=1)
        w = w[valid]
        if len(w) == 0:
            continue

        idx, sr = best_in_batch(w, mean_returns, cov_matrix)
        if sr > best_sr:
            best_sr = sr
            best_weights = w[idx].copy()

    if best_weights is None:
        return None

    w = best_weights
    mu = float(np.dot(w, mean_returns) * 252)
    sigma = float(np.sqrt(max(w @ cov_matrix @ w, 0.0)) * np.sqrt(252))

    return {
        "seed": seed,
        "combo": list(combo_indices),
        "tickers": [_tickers[i] for i in combo_indices],
        "weights": w.tolist(),
        "sharpe": best_sr,
        "annual_return": mu,
        "annual_vol": sigma,
    }


# ---------------------------------------------------------------------------
# Orchestration helpers
# ---------------------------------------------------------------------------
def _build_args(n_assets: int, min_size: int, n_simulations: int) -> list[tuple]:
    all_combos = [
        combo
        for k in range(min_size, n_assets + 1)
        for combo in combinations(range(n_assets), k)
    ]
    return [(combo, n_simulations, seed) for seed, combo in enumerate(all_combos)]


def run_parallel(
    returns_array: np.ndarray,
    tickers: list[str],
    n_simulations: int = 1_000_000,
    min_assets: int = 25,
    n_workers: int | None = None,
    progress_every: int = 50,
    save_partial_fn=None,
    checkpoint_fn=None,
    completed_seeds: set | None = None,
    checkpoint_every: int = 500,
) -> dict[str, Any] | None:
    """Run optimization in parallel using multiprocessing.Pool."""
    all_args = _build_args(len(tickers), min_assets, n_simulations)
    total = len(all_args)

    # Pula combinações já processadas (retomada de checkpoint)
    done = completed_seeds or set()
    args_list = [a for a in all_args if a[2] not in done]
    skipped = total - len(args_list)
    if skipped:
        print(f"Retomando checkpoint: {skipped:,} combinações já feitas, {len(args_list):,} restantes")

    if n_workers is None:
        n_workers = mp.cpu_count()

    print(f"Parallel run: {total:,} combinations, {n_workers} workers, {n_simulations:,} sims each")

    best: dict | None = None
    processed = skipped  # conta o total incluindo as já feitas antes
    with mp.Pool(
        n_workers,
        initializer=_init_worker,
        initargs=(returns_array, tickers),
    ) as pool:
        for result in pool.imap_unordered(simulate_combination, args_list, chunksize=20):
            processed += 1
            if result is None:
                continue

            done.add(result["seed"])

            if best is None or result["sharpe"] > best["sharpe"]:
                best = result
                if save_partial_fn:
                    save_partial_fn(best)

            if checkpoint_fn and processed % checkpoint_every == 0:
                checkpoint_fn(done, best)

            if processed % progress_every == 0 or processed == total:
                pct = processed / total * 100
                sr = best["sharpe"] if best else float("nan")
                print(f"  [{processed:>{len(str(total))},}/{total:,}] {pct:5.1f}% | best SR: {sr:.4f}")

    # Checkpoint final
    if checkpoint_fn and best is not None:
        checkpoint_fn(done, best)

    return best


def run_serial(
    returns_array: np.ndarray,
    tickers: list[str],
    n_simulations: int = 1_000_000,
    min_assets: int = 25,
    progress_every: int = 1_000,
    save_partial_fn=None,
) -> dict[str, Any] | None:
    """Run optimization serially (single process). Used for benchmarking."""
    _init_worker(returns_array, tickers)
    args_list = _build_args(len(tickers), min_assets, n_simulations)
    total = len(args_list)

    print(f"Serial run: {total:,} combinations, {n_simulations:,} sims each")

    best: dict | None = None
    for i, args in enumerate(args_list):
        result = simulate_combination(args)
        if result is None:
            continue
        if best is None or result["sharpe"] > best["sharpe"]:
            best = result
            if save_partial_fn:
                save_partial_fn(best)

        if (i + 1) % progress_every == 0 or (i + 1) == total:
            pct = (i + 1) / total * 100
            sr = best["sharpe"] if best else float("nan")
            print(f"  [{i + 1:>{len(str(total))},}/{total:,}] {pct:5.1f}% | best SR: {sr:.4f}")

    return best
