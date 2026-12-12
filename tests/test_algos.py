"""Testes da criação e do carregamento dos modelos dos três algoritmos, sem treinar."""

import json
from pathlib import Path

import pytest
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

from hopper_rl.algos import build_model, load_model
from hopper_rl.envs import make_env
from hopper_rl.train import load_config

CONFIGS_DIR = Path(__file__).parents[1] / "configs"
EXPECTED_CLASS = {"sac": SAC, "td3": TD3, "ppo": PPO}


def config_of(algo: str) -> dict:
    return load_config(CONFIGS_DIR / f"{algo}.toml")


@pytest.mark.parametrize("algo", list(EXPECTED_CLASS))
def test_config_builds_model_of_its_algorithm(algo):
    config = config_of(algo)
    assert config["algo"] == algo
    model = build_model(config, make_env("original"), seed=0)
    assert type(model) is EXPECTED_CLASS[algo]
    # A rede é igual nos três (docs/plano.md, secção 13); no SAC vem do valor por omissão do SB3.
    assert model.policy.net_arch == [256, 256]


def test_td3_explores_with_gaussian_noise():
    model = build_model(config_of("td3"), make_env("original"), seed=0)
    assert isinstance(model.action_noise, NormalActionNoise)
    assert list(model.action_noise._sigma) == pytest.approx([0.1, 0.1, 0.1])


def test_shared_hyperparameters_match_sac():
    sac, td3, ppo = config_of("sac"), config_of("td3"), config_of("ppo")
    for key in ["learning_rate", "buffer_size", "learning_starts", "batch_size", "tau", "gamma",
                "train_freq", "gradient_steps"]:
        assert td3["model"][key] == sac["model"][key], key
    for key in ["learning_rate", "gamma"]:
        assert ppo["model"][key] == sac["model"][key], key
    assert td3["train"] == sac["train"] == ppo["train"]


def save_tiny_model(algo: str, folder: Path) -> Path:
    """Grava um modelo sem treino, com um replay buffer pequeno para o teste ser rápido."""
    model_kwargs = {"buffer_size": 1000} if algo != "ppo" else {}
    model = build_model({"algo": algo, "model": model_kwargs}, make_env("original"), seed=0)
    model_path = folder / "model.zip"
    model.save(model_path)
    return model_path


def test_load_model_without_config_json_is_sac(tmp_path):
    model_path = save_tiny_model("sac", tmp_path)
    assert type(load_model(model_path)) is SAC


def test_load_model_without_algo_key_is_sac(tmp_path):
    # Os config.json dos treinos anteriores ao TD3 e ao PPO não têm a chave algo.
    model_path = save_tiny_model("sac", tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"variant": "original", "seed": 1}), encoding="utf-8")
    assert type(load_model(model_path)) is SAC


@pytest.mark.parametrize("algo", ["td3", "ppo"])
def test_load_model_uses_algo_from_config_json(tmp_path, algo):
    model_path = save_tiny_model(algo, tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"algo": algo}), encoding="utf-8")
    assert type(load_model(model_path)) is EXPECTED_CLASS[algo]
