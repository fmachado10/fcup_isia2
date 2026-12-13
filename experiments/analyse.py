"""Resume um grupo de treinos: tabela final com intervalos de confiança e curvas de aprendizagem.

Lê runs/<grupo>/<configuração>/s<seed>/eval.csv e escreve em results/<grupo>/:
- summary.csv e summary.md: média e IC a 95 % de cada métrica no fim do treino;
- curves_<métrica>.png: média ao longo do treino, com o IC a 95 % sombreado;
- welch.csv e welch.md: teste t de Welch de cada configuração contra a baseline, se esta existir.

O valor "no fim do treino" de cada seed é a média das últimas 3 avaliações, para
reduzir o ruído de uma avaliação isolada. O IC usa a distribuição t de Student com
n - 1 graus de liberdade, porque há poucas seeds por configuração.

O teste de Welch compara as médias por seed sem assumir variâncias iguais, porque as
variantes têm dispersões muito diferentes entre seeds. Como cada métrica é testada uma
vez por variante, usamos a correção de Bonferroni: o limiar de 0,05 é dividido pelo
número de comparações com a baseline.

Com --add, entram também configurações de outros grupos. Serve para comparar a extensão
com os treinos finais já feitos, sem os repetir.

Uso (na raiz do repositório):
    python experiments/analyse.py tuning
    python experiments/analyse.py variants
    python experiments/analyse.py final
    python experiments/analyse.py tuning --baseline base
    python experiments/analyse.py extension --add final/original final/no_velocities --baseline no_velocities_stack
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

METRICS = ["original_return", "distance", "fell", "energy", "return"]
CURVE_METRICS = ["original_return", "fell"]
# A recompensa da própria variante (`return`) fica de fora: não é comparável entre variantes.
WELCH_METRICS = ["original_return", "distance", "fell", "energy"]
ALPHA = 0.05
LAST_EVALS = 3


def load_group(group_dir: Path, extra_configs: list[Path] | None = None) -> pd.DataFrame:
    """Junta os eval.csv de todas as seeds de todas as configurações do grupo.

    Args:
        group_dir (Path): Pasta do grupo, com uma subpasta por configuração.
        extra_configs (list[Path] | None): Pastas de configurações de outros grupos a juntar,
            por exemplo runs/final/original.

    Returns:
        pd.DataFrame: Todas as avaliações, com as colunas `config` e `seed` acrescentadas.
    """
    paths = sorted(group_dir.glob("*/s*/eval.csv"))
    for config_dir in extra_configs or []:
        paths += sorted(config_dir.glob("s*/eval.csv"))
    frames = []
    for path in paths:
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


def final_per_seed(data: pd.DataFrame) -> pd.DataFrame:
    """Valor de cada métrica no fim do treino, uma linha por configuração e seed."""
    final = data.sort_values("timesteps").groupby(["config", "seed"]).tail(LAST_EVALS)
    return final.groupby(["config", "seed"])[METRICS + ["timesteps"]].mean()


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por configuração, com média ± IC de cada métrica entre seeds.

    Args:
        per_seed (pd.DataFrame): Um valor por configuração e seed, como devolvido por `final_per_seed`.

    Returns:
        pd.DataFrame: Número de seeds, passos de treino e, para cada métrica, a média e o IC.
    """
    rows = []
    for config, group in per_seed.groupby("config"):
        row = {"config": config, "seeds": len(group), "timesteps": int(group["timesteps"].min())}
        for metric in METRICS:
            row[metric], row[f"{metric}_ci95"] = mean_ci(group[metric])
        rows.append(row)
    return pd.DataFrame(rows)


def welch_tests(per_seed: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Compara cada configuração com a baseline, métrica a métrica, com o teste t de Welch.

    Args:
        per_seed (pd.DataFrame): Um valor por configuração e seed, como devolvido por `final_per_seed`.
        baseline (str): Nome da configuração de referência.

    Returns:
        pd.DataFrame: Uma linha por configuração e métrica, com as médias, a diferença,
            o valor p e se a diferença é significativa com a correção de Bonferroni.
    """
    base = per_seed.loc[baseline]
    others = [c for c in per_seed.index.unique("config") if c != baseline]
    rows = []
    for config in others:
        values = per_seed.loc[config]
        for metric in WELCH_METRICS:
            _, p_value = stats.ttest_ind(values[metric], base[metric], equal_var=False)
            rows.append({"config": config, "metric": metric, "mean": values[metric].mean(),
                         "baseline_mean": base[metric].mean(),
                         "difference": values[metric].mean() - base[metric].mean(),
                         "p_value": p_value, "significant": bool(p_value < ALPHA / len(others))})
    return pd.DataFrame(rows)


def draw_curve(ax: plt.Axes, data: pd.DataFrame, metric: str, label: str) -> None:
    """Desenha num eixo a média de uma métrica entre seeds ao longo do treino, com o IC a 95 % sombreado."""
    by_step = data.groupby("timesteps")[metric]
    mean = by_step.mean()
    half_width = by_step.apply(lambda values: mean_ci(values)[1]).fillna(0)
    ax.plot(mean.index, mean, label=label)
    ax.fill_between(mean.index, mean - half_width, mean + half_width, alpha=0.2)


def plot_curves(data: pd.DataFrame, metric: str, path: Path) -> None:
    """Desenha a curva de aprendizagem de uma métrica, uma linha por configuração."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for config, group in data.groupby("config"):
        draw_curve(ax, group, metric, config)
    ax.set_xlabel("passos de treino")
    ax.set_ylabel(metric)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Resume o grupo de runs/ pedido e escreve as tabelas, as curvas e os testes em results/<grupo>/."""
    parser = argparse.ArgumentParser(description="Resume um grupo de treinos.")
    parser.add_argument("group", help="nome da pasta dentro de runs/, por exemplo tuning ou variants")
    parser.add_argument("--baseline", default="original", help="configuração contra a qual fazer os testes de Welch")
    parser.add_argument("--add", nargs="*", default=[], metavar="GRUPO/CONFIG",
                        help="configurações de outros grupos a incluir, por exemplo final/original")
    args = parser.parse_args()

    data = load_group(Path("runs") / args.group, [Path("runs") / extra for extra in args.add])
    out_dir = Path("results") / args.group
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = final_per_seed(data)
    summary = summarise(per_seed)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(summary.round(3).to_markdown(index=False), encoding="utf-8")
    print(summary.round(2).to_string(index=False))
    for metric in CURVE_METRICS:
        plot_curves(data, metric, out_dir / f"curves_{metric}.png")

    if args.baseline in set(data["config"]):
        welch = welch_tests(per_seed, args.baseline)
        welch.to_csv(out_dir / "welch.csv", index=False)
        (out_dir / "welch.md").write_text(welch.round(4).to_markdown(index=False), encoding="utf-8")
        print(welch.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
