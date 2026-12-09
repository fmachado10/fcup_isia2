"""Testes de experiments/record_videos.py que não precisam de modelos treinados."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import record_videos  # noqa: E402


def test_median_seed_with_odd_number_of_seeds():
    assert record_videos.median_seed({"s1": 30.0, "s2": 10.0, "s3": 20.0}) == "s3"


def test_median_seed_with_even_number_takes_lower_middle():
    assert record_videos.median_seed({"s1": 40.0, "s2": 10.0, "s3": 30.0, "s4": 20.0}) == "s4"
