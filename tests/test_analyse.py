"""Testes do teste de Welch de experiments/analyse.py, com dados sintéticos."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import analyse  # noqa: E402


def make_data(values_by_config: dict[str, list[float]]) -> pd.DataFrame:
    """Uma avaliação por seed, com o mesmo valor em todas as métricas."""
    rows = []
    for config, values in values_by_config.items():
        for i, value in enumerate(values):
            row = {metric: value for metric in analyse.METRICS}
            rows.append({"config": config, "seed": f"s{i + 1}", "timesteps": 1000, **row})
    return pd.DataFrame(rows)


def test_welch_matches_scipy_and_skips_baseline():
    data = make_data({"original": [10.0, 11.0, 12.0], "variant": [1.0, 3.0, 2.0]})
    welch = analyse.welch_tests(analyse.final_per_seed(data), "original")
    assert set(welch["config"]) == {"variant"}
    row = welch[welch["metric"] == "original_return"].iloc[0]
    expected = stats.ttest_ind([1.0, 3.0, 2.0], [10.0, 11.0, 12.0], equal_var=False).pvalue
    assert row["p_value"] == pytest.approx(expected)
    assert row["difference"] == pytest.approx(-9.0)
    assert row["significant"]


def test_welch_bonferroni_uses_number_of_variants():
    # Diferença com p de cerca de 0,032: passaria com 0,05, mas não com 0,05 / 2 (duas variantes).
    base = [10.0, 11.0, 12.0, 13.0, 14.0]
    shifted = [12.6, 13.6, 14.6, 15.6, 16.6]
    per_seed = analyse.final_per_seed(make_data({"original": base, "a": shifted, "b": base}))
    welch = analyse.welch_tests(per_seed, "original")
    row = welch[(welch["config"] == "a") & (welch["metric"] == "distance")].iloc[0]
    assert 0.025 < row["p_value"] < 0.05
    assert not row["significant"]
