"""
Portfolio Optimizer — Dow Jones 30
Entrypoint: orquestra coleta de dados, otimização, backtest e benchmark.

Usage:
    python src/main.py                        # usa yfinance + full run
    python src/main.py --use-local-data       # usa dow30_returns.csv
    python src/main.py --benchmark            # compara serial vs paralelo
    python src/main.py --workers 4            # força número de workers
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Garante que src/ está no path ao rodar como módulo
sys.path.insert(0, str(Path(__file__).parent))

from data import DOW30, load_training_data, load_validation_data
from portfolio import sharpe_ratio
from simulate import run_parallel, run_serial

RESULTS_DIR = Path(__file__).parent.parent / "results"
CSV_PATH = Path(__file__).parent.parent / "dow30_returns.csv"
CHECKPOINT_FILE = RESULTS_DIR / "checkpoint.json"


def save_partial(result: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "best_partial.json", "w") as f:
        json.dump(result, f, indent=2)


def save_checkpoint(completed_seeds: set, best: dict | None) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump({"completed": list(completed_seeds), "best": best}, f)


def load_checkpoint() -> tuple[set, dict | None]:
    if not CHECKPOINT_FILE.exists():
        return set(), None
    with open(CHECKPOINT_FILE) as f:
        data = json.load(f)
    completed = set(data.get("completed", []))
    best = data.get("best")
    print(f"Checkpoint encontrado: {len(completed):,} combinações já processadas.")
    return completed, best


def save_final(result: dict, filename: str = "best_portfolio.json") -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / filename, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved → {RESULTS_DIR / filename}")


def print_portfolio(result: dict, label: str = "Best portfolio") -> None:
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Sharpe Ratio    : {result['sharpe']:.4f}")
    print(f"  Annual Return   : {result['annual_return'] * 100:.2f}%")
    print(f"  Annual Volatility: {result['annual_vol'] * 100:.2f}%")
    print(f"  Assets ({len(result['tickers'])}): {', '.join(result['tickers'])}")
    print(f"\n  Weights:")
    for ticker, w in sorted(zip(result["tickers"], result["weights"]), key=lambda x: -x[1]):
        print(f"    {ticker:5s}: {w * 100:5.2f}%")
    print(f"{'=' * 60}\n")


def run_backtest(best: dict, val_returns: np.ndarray, val_tickers: list[str]) -> dict:
    """Evaluate the best (H2 2025) portfolio on Q1 2025 returns."""
    ticker_to_idx = {t: i for i, t in enumerate(val_tickers)}
    combo_tickers = best["tickers"]

    # Map weights to Q1 data columns (same tickers, different period)
    weights = np.array(best["weights"])
    indices = [ticker_to_idx[t] for t in combo_tickers]
    val_subset = val_returns[:, indices]

    mean_ret = val_subset.mean(axis=0)
    cov = np.cov(val_subset.T)

    sr = sharpe_ratio(weights, mean_ret, cov)
    mu = float(np.dot(weights, mean_ret) * 252)
    sigma = float(np.sqrt(max(weights @ cov @ weights, 0.0)) * np.sqrt(252))

    return {"sharpe": sr, "annual_return": mu, "annual_vol": sigma}


def run_benchmark(
    returns_array: np.ndarray,
    tickers: list[str],
    n_repeats: int = 5,
    n_combos: int = 100,
    n_simulations: int = 1_000_000,
) -> None:
    """Compare serial vs parallel on a small subset of combinations."""
    from itertools import combinations as itercombs
    import multiprocessing as mp
    from simulate import _init_worker, simulate_combination

    # Use only first n_combos combinations of size 25
    subset = list(itercombs(range(len(tickers)), 25))[:n_combos]
    args_list = [(combo, n_simulations, seed) for seed, combo in enumerate(subset)]
    n_workers = mp.cpu_count()

    print(f"\nBenchmark: {n_combos} combinations × {n_simulations:,} sims × {n_repeats} runs")
    print(f"Workers available: {n_workers}\n")

    serial_times = []
    parallel_times = []

    for run in range(n_repeats):
        # Serial
        _init_worker(returns_array, tickers)
        t0 = time.perf_counter()
        for args in args_list:
            simulate_combination(args)
        serial_times.append(time.perf_counter() - t0)
        print(f"  Serial  run {run + 1}/{n_repeats}: {serial_times[-1]:.2f}s")

        # Parallel
        t0 = time.perf_counter()
        from simulate import _init_worker as iw
        with mp.Pool(n_workers, initializer=iw, initargs=(returns_array, tickers)) as pool:
            list(pool.imap_unordered(simulate_combination, args_list, chunksize=10))
        parallel_times.append(time.perf_counter() - t0)
        print(f"  Parallel run {run + 1}/{n_repeats}: {parallel_times[-1]:.2f}s")

    s_mean = np.mean(serial_times)
    p_mean = np.mean(parallel_times)
    speedup = s_mean / p_mean

    print(f"\n{'=' * 50}")
    print(f"  Serial   — mean: {s_mean:.2f}s  std: {np.std(serial_times):.2f}s")
    print(f"  Parallel — mean: {p_mean:.2f}s  std: {np.std(parallel_times):.2f}s")
    print(f"  Speedup  : {speedup:.2f}x  ({n_workers} workers)")
    print(f"{'=' * 50}\n")

    benchmark_result = {
        "n_combos": n_combos,
        "n_simulations": n_simulations,
        "n_repeats": n_repeats,
        "n_workers": n_workers,
        "serial_times": serial_times,
        "parallel_times": parallel_times,
        "serial_mean": s_mean,
        "parallel_mean": p_mean,
        "speedup": speedup,
    }
    save_final(benchmark_result, "benchmark.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dow Jones 30 Portfolio Optimizer")
    parser.add_argument("--use-local-data", action="store_true",
                        help="Use dow30_returns.csv instead of yfinance API")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of parallel workers (default: CPU count)")
    parser.add_argument("--simulations", type=int, default=1_000_000,
                        help="Monte Carlo simulations per combination (default: 1,000,000)")
    parser.add_argument("--min-assets", type=int, default=25,
                        help="Minimum assets per portfolio (default: 25)")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run serial vs parallel benchmark (100 combos × 5 runs)")
    parser.add_argument("--benchmark-combos", type=int, default=100,
                        help="Combinations to use in benchmark (default: 100)")
    parser.add_argument("--skip-backtest", action="store_true",
                        help="Skip Q1 2025 backtest")
    args = parser.parse_args()

    # ── Load training data ──────────────────────────────────────────────────
    returns_array, tickers = load_training_data(
        use_local=args.use_local_data,
        csv_path=CSV_PATH,
    )
    print(f"Training data: {returns_array.shape[0]} days × {returns_array.shape[1]} assets\n")

    # ── Benchmark (optional, exits after) ───────────────────────────────────
    if args.benchmark:
        run_benchmark(
            returns_array, tickers,
            n_combos=args.benchmark_combos,
            n_simulations=args.simulations,
        )
        return

    # ── Main optimization ───────────────────────────────────────────────────
    completed_seeds, saved_best = load_checkpoint()

    t_start = time.perf_counter()
    best = run_parallel(
        returns_array,
        tickers,
        n_simulations=args.simulations,
        min_assets=args.min_assets,
        n_workers=args.workers,
        progress_every=50,
        save_partial_fn=save_partial,
        checkpoint_fn=save_checkpoint,
        completed_seeds=completed_seeds,
    )

    # Se o run foi retomado e não achou nada melhor, usa o salvo
    if best is None and saved_best is not None:
        best = saved_best
    elapsed = time.perf_counter() - t_start

    if best is None:
        print("No valid portfolio found. Exiting.")
        return

    best["elapsed_seconds"] = elapsed
    print_portfolio(best, label=f"Best portfolio — H2 2025 (found in {elapsed:.0f}s)")
    save_final(best)

    # ── Backtest Q1 2025 ────────────────────────────────────────────────────
    if not args.skip_backtest:
        try:
            val_returns, val_tickers = load_validation_data()
            bt = run_backtest(best, val_returns, val_tickers)
            print(f"\n{'=' * 60}")
            print("  Backtest — Q1 2025 (out-of-sample)")
            print(f"{'=' * 60}")
            print(f"  Sharpe Ratio    : {bt['sharpe']:.4f}  (training: {best['sharpe']:.4f})")
            print(f"  Annual Return   : {bt['annual_return'] * 100:.2f}%  (training: {best['annual_return'] * 100:.2f}%)")
            print(f"  Annual Volatility: {bt['annual_vol'] * 100:.2f}%  (training: {best['annual_vol'] * 100:.2f}%)")
            print(f"{'=' * 60}\n")
            save_final({**best, "backtest_q1_2025": bt}, "best_portfolio_with_backtest.json")
        except Exception as exc:
            print(f"Backtest failed: {exc}")


if __name__ == "__main__":
    main()
