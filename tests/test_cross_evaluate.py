"""Testes da comparação de experiments/cross_evaluate.py, com episódios sintéticos."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import cross_evaluate  # noqa: E402
from analyse import METRICS  # noqa: E402


def make_episodes() -> pd.DataFrame:
    """Dois agentes, três seeds, dois episódios por seed em cada ambiente.

    Em cada ambiente, o agente treinado nele vale 10 e o outro vale 1, mais o índice da seed.
    """
    rows = []
    for evaluated_in in ["original", "weak_knee"]:
        for trained_in in ["original", "weak_knee"]:
            for seed in range(3):
                value = (10.0 if trained_in == evaluated_in else 1.0) + seed
                for _ in range(2):
                    row = {metric: value for metric in METRICS}
                    rows.append({"trained_in": trained_in, "evaluated_in": evaluated_in,
                                 "seed": f"s{seed + 1}", "timesteps": 1000, **row})
    return pd.DataFrame(rows)


def test_each_environment_is_compared_with_its_own_agent():
    summary, welch = cross_evaluate.compare(make_episodes())
    assert len(summary) == 4
    pairs = set(zip(welch["evaluated_in"], welch["trained_in"]))
    assert pairs == {("original", "weak_knee"), ("weak_knee", "original")}
    assert list(welch["difference"]) == pytest.approx([-9.0] * len(welch))


def test_summary_averages_episodes_before_seeds():
    summary, _ = cross_evaluate.compare(make_episodes())
    row = summary[(summary["trained_in"] == "original") & (summary["evaluated_in"] == "original")].iloc[0]
    assert row["seeds"] == 3
    assert row["original_return"] == pytest.approx(11.0)
