"""Treino de um agente (SAC, TD3 ou PPO) numa variante do Hopper.

O algoritmo e os hiperparâmetros vêm do ficheiro de configuração (configs/<algo>.toml).
Cada treino fica numa pasta própria (por omissão runs/<variante>/<algo>_s<seed>/) com:
- model.zip: o modelo no fim do treino;
- eval.csv: as métricas de `hopper_rl.evaluate` medidas a cada `eval_freq` passos,
  que dão as curvas de aprendizagem comparáveis entre variantes;
- monitor.csv: recompensa e duração de cada episódio de treino;
- config.json: o algoritmo, a variante, a seed e os hiperparâmetros usados, para o treino ser
  reprodutível e para `hopper_rl.algos.load_model` saber que classe usar;
- tb/: logs do TensorBoard.

Uso:
    python -m hopper_rl.train --variant original --seed 1
    python -m hopper_rl.train --variant original --seed 1 --timesteps 20000   # teste rápido
    python -m hopper_rl.train --variant original --seed 1 --config configs/td3.toml
"""

import argparse
import json
import tomllib
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from hopper_rl.algos import build_model
from hopper_rl.envs import VARIANTS, make_env
from hopper_rl.evaluate import evaluate


class PeriodicEval(BaseCallback):
    """Avalia o modelo a cada `eval_freq` passos e grava as médias em eval.csv.

    Substitui o EvalCallback do SB3 porque este só regista a recompensa da variante,
    que não é comparável entre variantes (ver `hopper_rl.evaluate`).

    Funciona da mesma forma nos três algoritmos, porque há um só ambiente de treino e
    `num_timesteps` sobe de 1 em 1. No PPO, `_on_step` é chamado a cada passo da recolha do
    rollout; a avaliação usa outro ambiente e não mexe no rollout buffer.

    Attributes:
        variant (str): Variante onde avaliar (a mesma do treino).
        eval_freq (int): Passos de treino entre avaliações.
        n_episodes (int): Episódios por avaliação.
        csv_path (Path): Ficheiro onde as linhas são gravadas.
        rows (list[dict]): Uma linha por avaliação já feita.
    """

    def __init__(self, variant: str, eval_freq: int, n_episodes: int, csv_path: Path):
        super().__init__()
        self.variant = variant
        self.eval_freq = eval_freq
        self.n_episodes = n_episodes
        self.csv_path = csv_path
        self.rows = []

    def _on_step(self) -> bool:
        """Avalia o modelo quando o número de passos de treino é múltiplo de `eval_freq`.

        Returns:
            bool: Sempre True, porque a avaliação nunca interrompe o treino.
        """
        if self.num_timesteps % self.eval_freq == 0:
            df = evaluate(self.model, self.variant, self.n_episodes)
            row = {"timesteps": self.num_timesteps, **df.mean().to_dict()}
            self.rows.append(row)
            pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        return True


def load_config(path: Path) -> dict:
    """Lê o ficheiro TOML de hiperparâmetros (ver configs/)."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def train(variant: str, seed: int, config: dict, out_dir: Path,
          timesteps: int | None = None, progress_bar: bool = True) -> Path:
    """Treina um agente na variante pedida e guarda tudo em `out_dir`.

    Args:
        variant (str): Variante do Hopper onde treinar.
        seed (int): Seed do modelo e do ambiente.
        config (dict): Hiperparâmetros, com a chave `algo` e as secções `train` e `model`
            (e `noise` no TD3), como em configs/.
        out_dir (Path): Pasta do treino; é criada se não existir.
        timesteps (int | None): Substitui `train.total_timesteps`, para testes rápidos.
        progress_bar (bool): Mostra a barra de progresso (desligada nos treinos em paralelo).

    Returns:
        Path: Caminho do modelo final guardado.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    total_timesteps = timesteps or config["train"]["total_timesteps"]

    env = Monitor(make_env(variant), str(out_dir / "monitor.csv"))
    env.reset(seed=seed)
    model = build_model(config, env, seed, tensorboard_log=str(out_dir / "tb"))
    callback = PeriodicEval(variant, config["train"]["eval_freq"], config["train"]["n_eval_episodes"],
                            out_dir / "eval.csv")

    run_info = {"algo": config["algo"], "variant": variant, "seed": seed, "total_timesteps": total_timesteps,
                "config": config}
    (out_dir / "config.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=progress_bar)
    model_path = out_dir / "model.zip"
    model.save(model_path)
    env.close()
    return model_path


def main() -> None:
    """Lê os argumentos da linha de comandos e faz um treino em runs/<variante>/<algo>_s<seed>/."""
    parser = argparse.ArgumentParser(description="Treina um agente numa variante do Hopper.")
    parser.add_argument("--variant", default="original", choices=list(VARIANTS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--config", type=Path, default=Path("configs/sac.toml"),
                        help="ficheiro de hiperparâmetros, que também diz o algoritmo")
    parser.add_argument("--timesteps", type=int, help="substitui o total_timesteps do ficheiro de configuração")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    # Com uma só thread o treino é quase tão rápido como com várias (medido: 64 vs 75 passos/s),
    # e assim os treinos em paralelo não competem entre si pelos núcleos.
    torch.set_num_threads(1)
    config = load_config(args.config)
    out_dir = args.runs_dir / args.variant / f"{config['algo']}_s{args.seed}"
    model_path = train(args.variant, args.seed, config, out_dir, args.timesteps)
    print(f"Modelo guardado em {model_path}")


if __name__ == "__main__":
    main()
