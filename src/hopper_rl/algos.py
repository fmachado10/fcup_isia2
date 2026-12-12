"""Os três algoritmos do Stable-Baselines3 usados no trabalho: SAC, TD3 e PPO.

O algoritmo de um treino vem da chave `algo` do ficheiro de configuração (configs/<algo>.toml)
e fica gravado no config.json da pasta do treino, de onde `load_model` o lê para carregar o
modelo com a classe certa.
"""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.noise import NormalActionNoise

ALGOS: dict[str, type[BaseAlgorithm]] = {"sac": SAC, "td3": TD3, "ppo": PPO}
# Os treinos feitos antes de haver TD3 e PPO não gravaram o algoritmo; eram todos do SAC.
DEFAULT_ALGO = "sac"


def build_model(config: dict, env: gym.Env, seed: int, tensorboard_log: str | None = None) -> BaseAlgorithm:
    """Cria, sem treinar, um modelo do algoritmo indicado em `config["algo"]`.

    Args:
        config (dict): Hiperparâmetros, com a chave `algo`, a secção `model` e, no TD3,
            a secção `noise` com o desvio padrão do ruído de exploração.
        env (gym.Env): Ambiente de treino.
        seed (int): Seed do modelo.
        tensorboard_log (str | None): Pasta dos logs do TensorBoard, ou `None` para não os gravar.

    Returns:
        BaseAlgorithm: O modelo, pronto para `learn`.
    """
    kwargs = dict(config["model"])
    if "noise" in config:
        n_actions = env.action_space.shape[0]
        kwargs["action_noise"] = NormalActionNoise(mean=np.zeros(n_actions),
                                                   sigma=np.full(n_actions, config["noise"]["std"]))
    return ALGOS[config["algo"]]("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                                 tensorboard_log=tensorboard_log, **kwargs)


def load_model(model_path: Path) -> BaseAlgorithm:
    """Carrega um modelo treinado com a classe do seu algoritmo.

    Args:
        model_path (Path): Caminho do model.zip. O algoritmo é lido do config.json da mesma
            pasta; sem config.json, ou sem a chave `algo`, assume-se o SAC.

    Returns:
        BaseAlgorithm: O modelo carregado, em CPU.
    """
    config_path = Path(model_path).parent / "config.json"
    algo = DEFAULT_ALGO
    if config_path.exists():
        algo = json.loads(config_path.read_text(encoding="utf-8")).get("algo", DEFAULT_ALGO)
    return ALGOS[algo].load(model_path, device="cpu")
