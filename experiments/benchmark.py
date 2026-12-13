"""Mede a velocidade de treino (passos por segundo) do SAC, do TD3 e do PPO no Hopper original.

Cada algoritmo treina sozinho, com 1 thread (como em hopper_rl.train), sem avaliações, com a
seed 1 e os hiperparâmetros de configs/<algo>.toml (a rede é [256, 256] nos três). No SAC e no
TD3, os primeiros `learning_starts` passos são ações aleatórias sem atualizações da rede, que
correm muito mais depressa; por isso o treino passa primeiro por essa fase e só os passos
seguintes são medidos. No PPO não há essa fase, e a medição inclui as atualizações dos rollouts.

Tem de correr com o computador livre: com outros treinos a correr, os números ficam mais baixos.

Escreve results/algos/speed.csv, com uma linha por algoritmo.

Uso (na raiz do repositório):
    python experiments/benchmark.py
    python experiments/benchmark.py --steps 20000
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from hopper_rl.algos import ALGOS, build_model
from hopper_rl.envs import make_env
from hopper_rl.train import load_config

OUT_PATH = Path("results/algos/speed.csv")
SEED = 1


def measure(algo: str, steps: int) -> dict:
    """Treina um algoritmo durante `steps` passos e mede o tempo.

    Args:
        algo (str): Nome do algoritmo, uma das chaves de `hopper_rl.algos.ALGOS`.
        steps (int): Passos de treino a medir, depois da fase de ações aleatórias.

    Returns:
        dict: O algoritmo, os passos medidos, os segundos e os passos por segundo.
    """
    config = load_config(Path("configs") / f"{algo}.toml")
    env = make_env("original")
    model = build_model(config, env, SEED)
    warmup = config["model"].get("learning_starts", 0)
    if warmup:
        model.learn(total_timesteps=warmup)
    first_step, start = model.num_timesteps, time.perf_counter()
    model.learn(total_timesteps=steps, reset_num_timesteps=False)
    seconds = time.perf_counter() - start
    # O PPO só pára no fim de um rollout, por isso pode dar mais passos do que os pedidos.
    measured = model.num_timesteps - first_step
    env.close()
    return {"algo": algo, "steps": measured, "seconds": round(seconds, 1),
            "steps_per_second": round(measured / seconds, 1)}


def main() -> None:
    """Mede a velocidade dos três algoritmos, um de cada vez, e grava-a em results/algos/speed.csv."""
    parser = argparse.ArgumentParser(description="Mede os passos por segundo de cada algoritmo.")
    parser.add_argument("--steps", type=int, default=10_000)
    args = parser.parse_args()

    torch.set_num_threads(1)
    rows = []
    for algo in ALGOS:
        rows.append(measure(algo, args.steps))
        print(rows[-1], flush=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)


if __name__ == "__main__":
    main()
