"""Avaliação de um modelo treinado numa variante do Hopper.

A recompensa de cada variante (`return`) só é comparável dentro da mesma variante,
porque a variante energy_penalty muda a forma como é calculada. Para comparar variantes,
registamos também métricas que não dependem dela: a recompensa original do Hopper-v5
(`original_return`, reconstruída a partir das parcelas que o ambiente devolve em `info`),
a distância percorrida, a velocidade média, a energia gasta e se o Hopper caiu.

Uso:
    python -m hopper_rl.evaluate runs/original/sac_s1/model.zip --variant original --episodes 20
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hopper_rl.algos import load_model
from hopper_rl.envs import VARIANTS, make_env


def run_episode(model, env, seed: int) -> dict:
    """Corre um episódio com a política determinística do modelo.

    Args:
        model: Qualquer objeto com `predict(obs, deterministic=True)`, como um modelo SB3.
        env (gym.Env): Ambiente onde o episódio corre.
        seed (int): Seed do `reset`, para o episódio ser reprodutível.

    Returns:
        dict: Métricas do episódio (`return`, `original_return`, `length`, `distance`,
            `mean_velocity`, `energy`, `fell`).
    """
    obs, info = env.reset(seed=seed)
    start_x = env.unwrapped.data.qpos[0]
    total_reward = 0.0
    original_reward = 0.0
    energy = 0.0
    length = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        # Recompensa do Hopper-v5 sem alterações: avanço + custo de controlo + bónus por estar de pé.
        original_reward += float(info["reward_forward"] + info["reward_ctrl"] + info["reward_survive"])
        # Soma dos binários aplicados ao quadrado, como aproximação da energia gasta.
        energy += float(np.sum(np.square(env.unwrapped.data.ctrl)))
        length += 1
    distance = float(info["x_position"] - start_x)
    return {
        "return": total_reward,
        "original_return": original_reward,
        "length": length,
        "distance": distance,
        "mean_velocity": distance / (length * env.unwrapped.dt),
        "energy": energy,
        # No Hopper, terminated quer dizer que deixou de estar "healthy" (caiu ou inclinou demasiado);
        # truncated quer dizer que chegou ao limite de 1000 passos ainda de pé.
        "fell": bool(terminated),
    }


def evaluate(model, variant: str, episodes: int, first_seed: int = 10_000) -> pd.DataFrame:
    """Avalia um modelo em vários episódios de uma variante.

    As seeds de avaliação começam em 10000 para não coincidirem com as de treino.

    Args:
        model: Modelo com `predict`, como em `run_episode`.
        variant (str): Variante onde avaliar (pode ser diferente da de treino).
        episodes (int): Número de episódios.
        first_seed (int): Seed do primeiro episódio; as seguintes são consecutivas.

    Returns:
        pd.DataFrame: Uma linha por episódio.
    """
    env = make_env(variant)
    rows = [run_episode(model, env, first_seed + i) for i in range(episodes)]
    env.close()
    return pd.DataFrame(rows)


def main() -> None:
    """Avalia um modelo guardado e mostra o resumo das métricas, opcionalmente guardado em CSV."""
    parser = argparse.ArgumentParser(description="Avalia um modelo treinado numa variante do Hopper.")
    parser.add_argument("model", type=Path, help="caminho para o model.zip")
    parser.add_argument("--variant", default="original", choices=list(VARIANTS))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", type=Path, help="CSV onde guardar os resultados por episódio")
    args = parser.parse_args()

    model = load_model(args.model)
    df = evaluate(model, args.variant, args.episodes)
    print(df.describe().loc[["mean", "std", "min", "max"]].round(2).to_string())
    print(f"Quedas: {df['fell'].sum()}/{len(df)}")
    if args.out:
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
