"""Mostra numa janela um modelo treinado a andar numa variante do Hopper.

Serve para ver o comportamento que os números de `hopper_rl.evaluate` descrevem, por
exemplo na apresentação. Usa a mesma política determinística e as mesmas métricas da
avaliação, com a diferença de o ambiente ser desenhado no ecrã a cada passo.

A variante pode ser diferente da do treino, o que permite ver, por exemplo, o agente
treinado no original a andar com o joelho fraco.

Uso:
    python -m hopper_rl.watch runs/tuning/base/s1/model.zip
    python -m hopper_rl.watch runs/tuning/base/s1/model.zip --variant weak_knee --episodes 2
    python -m hopper_rl.watch runs/td3/original/s1/model.zip
"""

import argparse
from pathlib import Path

from hopper_rl.algos import load_model
from hopper_rl.envs import VARIANTS, make_env
from hopper_rl.evaluate import run_episode


def main() -> None:
    """Mostra numa janela alguns episódios de um modelo guardado e as métricas de cada um."""
    parser = argparse.ArgumentParser(description="Mostra um modelo treinado a andar numa variante do Hopper.")
    parser.add_argument("model", type=Path, help="caminho para o model.zip")
    parser.add_argument("--variant", default="original", choices=list(VARIANTS))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=10_000, help="seed do primeiro episódio")
    args = parser.parse_args()

    model = load_model(args.model)
    env = make_env(args.variant, render_mode="human")
    for i in range(args.episodes):
        m = run_episode(model, env, args.seed + i)
        ending = "caiu" if m["fell"] else "chegou aos 1000 passos"
        print(f"Episódio {i + 1}: {m['distance']:.1f} m em {m['length']} passos, "
              f"original_return {m['original_return']:.0f}, {ending}")
    env.close()


if __name__ == "__main__":
    main()
