"""Teste de ponta a ponta do treino: um SAC muito curto tem de gravar o modelo e as avaliações."""

import pandas as pd
import pytest

from hopper_rl.envs import VARIANTS
from hopper_rl.train import train

TINY_CONFIG = {
    "train": {"total_timesteps": 400, "eval_freq": 200, "n_eval_episodes": 1},
    "model": {"learning_starts": 100, "batch_size": 32, "buffer_size": 1000},
}


@pytest.mark.slow
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_short_training_writes_outputs(tmp_path, variant):
    model_path = train(variant, seed=0, config=TINY_CONFIG, out_dir=tmp_path, progress_bar=False)
    assert model_path.exists()
    evals = pd.read_csv(tmp_path / "eval.csv")
    assert list(evals["timesteps"]) == [200, 400]
    assert {"original_return", "distance", "fell", "energy"} <= set(evals.columns)
