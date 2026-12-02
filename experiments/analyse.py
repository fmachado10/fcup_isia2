"""Resume um grupo de treinos: tabela final com intervalos de confiança e curvas de aprendizagem.

Lê runs/<grupo>/<configuração>/s<seed>/eval.csv e escreve em results/<grupo>/:
- summary.csv e summary.md: média e IC a 95 % de cada métrica no fim do treino;
- curves_<métrica>.png: média ao longo do treino, com o IC a 95 % sombreado.

O valor "no fim do treino" de cada seed é a média das últimas 3 avaliações, para
reduzir o ruído de uma avaliação isolada. O IC usa a distribuição t de Student com
n - 1 graus de liberdade, porque há poucas seeds por configuração.

Uso (na raiz do repositório):
    python experiments/analyse.py tuning
    python experiments/analyse.py variants
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

METRICS = ["original_return", "distance", "fell", "energy", "return"]
CURVE_METRICS = ["original_return", "fell"]
LAST_EVALS = 3


def load_group(group_dir: Path) -> pd.DataFrame:
    """Junta os eval.csv de todas as seeds de todas as configurações do grupo."""
    frames = []
    for path in sorted(group_dir.glob("*/s*/eval.csv")):
        df = pd.read_csv(path)
        df["config"] = path.parent.parent.name
        df["seed"] = path.parent.name
        frames.append(df)
    if not frames:
        raise SystemExit(f"Não há eval.csv em {group_dir}")
    return pd.concat(frames, ignore_index=True)


def mean_ci(values: pd.Series) -> tuple[float, float]:
    """Devolve a média e a meia-largura do IC a 95 % (t de Student)."""
    n = len(values)
    if n < 2:
        return values.mean(), float("nan")
    half_width = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n ** 0.5
    return values.mean(), half_width


def summarise(data: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por configuração, com média ± IC de cada métrica no fim do treino."""
    final = data.sort_values("timesteps").groupby(["config", "seed"]).tail(LAST_EVALS)
    per_seed = final.groupby(["config", "seed"])[METRICS + ["timesteps"]].mean()
    rows = []
    for config, group in per_seed.groupby("config"):
        row = {"config": config, "seeds": len(group), "timesteps": int(group["timesteps"].min())}
        for metric in METRICS:
            row[metric], row[f"{metric}_ci95"] = mean_ci(group[metric])
        rows.append(row)
    return pd.DataFrame(rows)


def plot_curves(data: pd.DataFrame, metric: str, path: Path) -> None:
    """Desenha a curva de aprendizagem de uma métrica, uma linha por configuração."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for config, group in data.groupby("config"):
        by_step = group.groupby("timesteps")[metric]
        mean = by_step.mean()
        half_width = by_step.apply(lambda values: mean_ci(values)[1]).fillna(0)
        ax.plot(mean.index, mean, label=config)
        ax.fill_between(mean.index, mean - half_width, mean + half_width, alpha=0.2)
    ax.set_xlabel("passos de treino")
    ax.set_ylabel(metric)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume um grupo de treinos.")
    parser.add_argument("group", help="nome da pasta dentro de runs/, por exemplo tuning ou variants")
    args = parser.parse_args()

    data = load_group(Path("runs") / args.group)
    out_dir = Path("results") / args.group
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = summarise(data)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(summary.round(3).to_markdown(index=False), encoding="utf-8")
    print(summary.round(2).to_string(index=False))
    for metric in CURVE_METRICS:
        plot_curves(data, metric, out_dir / f"curves_{metric}.png")


if __name__ == "__main__":
    main()
