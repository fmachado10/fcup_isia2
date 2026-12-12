"""Testes da comparação de experiments/compare_algorithms.py, com avaliações sintéticas."""

import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import compare_algorithms  # noqa: E402
from analyse import METRICS  # noqa: E402


def make_data(value: Callable[[str, str, int], float], n_seeds: int = 3,
              timesteps: tuple[int, ...] = (10, 20, 30, 40)) -> pd.DataFrame:
    """Avaliações de todos os algoritmos e variantes, como as devolve `load_algorithms`.

    `value(algo, variant, seed_index)` dá o valor de todas as métricas, igual em todos os passos.
    """
    rows = []
    for algo in compare_algorithms.ALGO_GROUPS:
        for variant in compare_algorithms.VARIANTS:
            for i in range(n_seeds):
                for step in timesteps:
                    row = {metric: value(algo, variant, i) for metric in METRICS}
                    rows.append({"config": algo, "variant": variant, "seed": f"s{i + 1}", "timesteps": step, **row})
    return pd.DataFrame(rows)


def test_retention_divides_by_original_of_the_same_algorithm():
    in_original = {"sac": 10.0, "td3": 20.0, "ppo": 40.0}

    def value(algo, variant, i):
        return (in_original[algo] if variant == "original" else 5.0) + i

    _, _, retention = compare_algorithms.compare(make_data(value))
    assert len(retention) == 3 * 3
    row = retention[(retention["algo"] == "td3") & (retention["variant"] == "weak_knee")].iloc[0]
    assert row["original_return_in_original"] == pytest.approx(21.0)
    assert row["retention"] == pytest.approx(6.0 / 21.0)


def test_welch_is_against_sac_on_original_return_with_bonferroni_for_two():
    # O TD3 fica 2,6 acima do SAC, com p de cerca de 0,032: passaria com 0,05, mas não com 0,05 / 2.
    base = [10.0, 11.0, 12.0, 13.0, 14.0]

    def value(algo, variant, i):
        return base[i] + (2.6 if algo == "td3" else 0.0)

    _, welch, _ = compare_algorithms.compare(make_data(value, n_seeds=5))
    assert set(welch["algo"]) == {"td3", "ppo"}
    assert set(welch["metric"]) == {"original_return"}
    assert len(welch) == 2 * 4
    td3 = welch[welch["algo"] == "td3"]
    assert ((td3["p_value"] > 0.025) & (td3["p_value"] < 0.05)).all()
    assert not td3["significant"].any()


def test_cut_keeps_common_seeds_and_evaluations_until_the_cut():
    data = make_data(lambda algo, variant, i: 1.0)
    five_seeds = make_data(lambda algo, variant, i: 1.0, n_seeds=5)
    sac_only = five_seeds[(five_seeds["config"] == "sac") & five_seeds["seed"].isin(["s4", "s5"])]
    cut = compare_algorithms.cut(pd.concat([data, sac_only]), until=30)
    assert set(cut["seed"]) == {"s1", "s2", "s3"}
    assert cut["timesteps"].max() == 30


def test_cut_fails_if_a_run_stops_before_the_cut():
    data = make_data(lambda algo, variant, i: 1.0)
    run = (data["config"] == "td3") & (data["variant"] == "weak_knee") & (data["seed"] == "s2")
    stopped = run & (data["timesteps"] > 20)
    with pytest.raises(SystemExit, match="20"):
        compare_algorithms.cut(data[~stopped], until=30)


def test_cut_fails_if_an_algorithm_misses_a_variant():
    data = make_data(lambda algo, variant, i: 1.0)
    with pytest.raises(SystemExit):
        compare_algorithms.cut(data[~((data["config"] == "ppo") & (data["variant"] == "no_velocities"))], until=30)


def test_until_label():
    assert compare_algorithms.until_label(1_000_000) == "1m"
    assert compare_algorithms.until_label(300_000) == "300k"
