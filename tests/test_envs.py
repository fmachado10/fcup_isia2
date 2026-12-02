"""Testes da criação das variantes e da avaliação."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from hopper_rl.envs import VARIANTS, make_env
from hopper_rl.evaluate import run_episode


class ZeroPolicy:
    """Política que aplica sempre binário zero, para testar a avaliação sem treinar."""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def predict(self, obs, deterministic: bool = True):
        return np.zeros(self.action_dim, dtype=np.float32), None


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_variant_passes_gymnasium_checker(variant):
    env = make_env(variant)
    check_env(env, skip_render_check=True)
    env.close()


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        make_env("nao_existe")


def test_same_seed_gives_same_episode():
    env = make_env("original")
    policy = ZeroPolicy(env.action_space.shape[0])
    first = run_episode(policy, env, seed=3)
    second = run_episode(policy, env, seed=3)
    env.close()
    assert first == second


def test_episode_metrics_are_consistent():
    env = make_env("original")
    result = run_episode(ZeroPolicy(env.action_space.shape[0]), env, seed=0)
    env.close()
    assert 0 < result["length"] <= 1000
    # Sem aplicar força, o Hopper cai antes do limite de passos.
    assert result["fell"]
