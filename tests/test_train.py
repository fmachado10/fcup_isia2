"""Teste de ponta a ponta do treino: um treino muito curto de cada algoritmo tem de gravar o modelo e as avaliações."""

import json

import pandas as pd
import pytest

from hopper_rl.envs import VARIANTS
from hopper_rl.train import train

TINY_TRAIN = {"total_timesteps": 400, "eval_freq": 200, "n_eval_episodes": 1}
OFF_POLICY_MODEL = {"learning_starts": 100, "batch_size": 32, "buffer_size": 1000}
TINY_CONFIGS = {
    "sac": {"algo": "sac", "train": TINY_TRAIN, "model": OFF_POLICY_MODEL},
    "td3": {"algo": "td3", "train": TINY_TRAIN, "model": OFF_POLICY_MODEL, "noise": {"std": 0.1}},
    # Dois rollouts de 200 passos, para as avaliações dos 200 e dos 400 passos caírem no fim de cada um.
    "ppo": {"algo": "ppo", "train": TINY_TRAIN, "model": {"n_steps": 200, "batch_size": 50}},
}


@pytest.mark.slow
@pytest.mark.parametrize("algo", list(TINY_CONFIGS))
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_short_training_writes_outputs(tmp_path, variant, algo):
    model_path = train(variant, seed=0, config=TINY_CONFIGS[algo], out_dir=tmp_path, progress_bar=False)
    assert model_path.exists()
    evals = pd.read_csv(tmp_path / "eval.csv")
    assert list(evals["timesteps"]) == [200, 400]
    assert {"original_return", "distance", "fell", "energy"} <= set(evals.columns)
    run_info = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert run_info["algo"] == algo
