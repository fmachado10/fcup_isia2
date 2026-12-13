"""Avaliação cruzada: cada modelo final avaliado no seu ambiente e no das outras variantes.

Mede a robustez dos agentes. O agente treinado no original consegue andar com o joelho
fraco? E o treinado com o joelho fraco, quando o joelho volta ao normal?

Entram como ambiente de avaliação só as variantes com a mesma observação e dinâmicas
diferentes, o original e a weak_knee:
- a energy_penalty só muda a recompensa, e por isso avaliar nela dá exatamente os mesmos
  episódios que no original; entra como agente, mas não como ambiente;
- a no_velocities tem uma observação de 5 valores, que os outros modelos não aceitam.

Cada modelo é o model.zip de runs/final/ (só SAC), avaliado em 20 episódios por ambiente, com as
seeds de avaliação de `hopper_rl.evaluate`. Em cada ambiente, a referência dos testes de
Welch é o agente treinado nesse ambiente, e a correção de Bonferroni conta as duas
comparações feitas em cada um.

Escreve em results/cross/:
- episodes.csv: uma linha por modelo, ambiente de avaliação e episódio;
- summary.csv e summary.md: média e IC a 95 % entre seeds, por agente e ambiente;
- welch.csv e welch.md: em cada ambiente, os outros agentes contra o que foi treinado nele.

Uso (na raiz do repositório):
    python experiments/cross_evaluate.py --workers 6
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from analyse import METRICS, summarise, welch_tests
from hopper_rl.algos import load_model
from hopper_rl.evaluate import evaluate

RUNS_DIR = Path("runs/final")
OUT_DIR = Path("results/cross")
TRAINED_IN = ["original", "energy_penalty", "weak_knee"]
EVALUATED_IN = ["original", "weak_knee"]
EPISODES = 20


def evaluate_model(model_dir: Path) -> pd.DataFrame:
    """Avalia um modelo final em todos os ambientes de `EVALUATED_IN`.

    Args:
        model_dir (Path): Pasta do treino, com model.zip e config.json.

    Returns:
        pd.DataFrame: Uma linha por ambiente e episódio, com as métricas de `hopper_rl.evaluate`.
    """
    torch.set_num_threads(1)
    model = load_model(model_dir / "model.zip")
    run_info = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    frames = []
    for variant in EVALUATED_IN:
        df = evaluate(model, variant, EPISODES)
        df["trained_in"] = run_info["variant"]
        df["evaluated_in"] = variant
        df["seed"] = model_dir.name
        df["timesteps"] = run_info["total_timesteps"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def compare(episodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resume e testa cada ambiente de avaliação à parte.

    Args:
        episodes (pd.DataFrame): Resultado de `evaluate_model` para todos os modelos.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: A tabela de médias com IC e a dos testes de Welch.
    """
    summaries, tests = [], []
    for variant, group in episodes.groupby("evaluated_in"):
        # Um valor por agente e seed: a média dos episódios desse modelo neste ambiente.
        per_seed = group.groupby(["trained_in", "seed"])[METRICS + ["timesteps"]].mean()
        per_seed.index = per_seed.index.set_names(["config", "seed"])
        summary = summarise(per_seed)
        welch = welch_tests(per_seed, baseline=variant)
        summary.insert(1, "evaluated_in", variant)
        welch.insert(1, "evaluated_in", variant)
        summaries.append(summary)
        tests.append(welch)
    columns = {"config": "trained_in"}
    return (pd.concat(summaries, ignore_index=True).rename(columns=columns),
            pd.concat(tests, ignore_index=True).rename(columns=columns))


def main() -> None:
    """Avalia em paralelo os modelos finais e escreve os episódios, o resumo e os testes em results/cross/."""
    parser = argparse.ArgumentParser(description="Avalia os modelos finais nos ambientes das outras variantes.")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    model_dirs = [path for variant in TRAINED_IN for path in sorted((RUNS_DIR / variant).glob("s*"))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        episodes = pd.concat(pool.map(evaluate_model, model_dirs), ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(OUT_DIR / "episodes.csv", index=False)
    summary, welch = compare(episodes)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)
    (OUT_DIR / "summary.md").write_text(summary.round(3).to_markdown(index=False), encoding="utf-8")
    welch.to_csv(OUT_DIR / "welch.csv", index=False)
    (OUT_DIR / "welch.md").write_text(welch.round(4).to_markdown(index=False), encoding="utf-8")
    print(summary.round(2).to_string(index=False))
    print(welch.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
