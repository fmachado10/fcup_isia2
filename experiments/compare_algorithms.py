"""Compara o SAC, o TD3 e o PPO nas quatro variantes do Hopper, com o mesmo número de passos.

Lê os eval.csv de runs/final (SAC), runs/td3 e runs/ppo, corta todos os treinos em `--until`
passos e usa só as seeds que existem em todos os algoritmos e variantes. Nenhum hiperparâmetro
dos três depende do total de passos, por isso um treino de 1 milhão de passos cortado aos 300 mil
é igual a um treino de 300 mil (docs/plano.md, secção 13). Como em analyse.py, o valor final de
cada seed é a média das 3 últimas avaliações, aqui as 3 últimas até `--until`.

Escreve em results/algos/<until>/ (por exemplo results/algos/1m/ e results/algos/300k/):
- summary.csv e summary.md: média e IC a 95 % de cada métrica, por variante e algoritmo;
- welch.csv e welch.md: em cada variante, o TD3 e o PPO contra o SAC no `original_return`,
  com a correção de Bonferroni para as 2 comparações (p < 0,025). O SAC é a referência por ser
  o único algoritmo afinado;
- retention.csv e retention.md: o `original_return` de cada variante a dividir pelo do
  original, com o mesmo algoritmo e as mesmas seeds (descritivo, sem teste);
- curves_by_variant.png: um painel por variante, com a curva do `original_return` de cada algoritmo.

Uso (na raiz do repositório):
    python experiments/compare_algorithms.py --until 1000000
    python experiments/compare_algorithms.py --until 300000
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analyse import draw_curve, final_per_seed, load_group, summarise, welch_tests

# Algoritmo -> grupo de runs/ com os treinos das quatro variantes.
ALGO_GROUPS = {"sac": "final", "td3": "td3", "ppo": "ppo"}
REFERENCE = "sac"
VARIANTS = ["original", "energy_penalty", "no_velocities", "weak_knee"]
WELCH_METRIC = "original_return"


def load_algorithms(runs_dir: Path) -> pd.DataFrame:
    """Junta as avaliações dos três algoritmos nas quatro variantes.

    Args:
        runs_dir (Path): Pasta com os grupos de `ALGO_GROUPS`.

    Returns:
        pd.DataFrame: Todas as avaliações, com as colunas `variant` e `seed`. A coluna `config`
            passa a ser o algoritmo, para as funções de analyse.py compararem algoritmos.
    """
    frames = []
    for algo, group in ALGO_GROUPS.items():
        data = load_group(runs_dir / group).rename(columns={"config": "variant"})
        data["config"] = algo
        frames.append(data)
    data = pd.concat(frames, ignore_index=True)
    return data[data["variant"].isin(VARIANTS)]


def cut(data: pd.DataFrame, until: int) -> pd.DataFrame:
    """Fica com as avaliações até `until` passos, só das seeds comuns a todos os treinos.

    Args:
        data (pd.DataFrame): Avaliações, como devolvidas por `load_algorithms`.
        until (int): Último passo de treino a considerar.

    Returns:
        pd.DataFrame: As avaliações cortadas.

    Raises:
        SystemExit: Se faltar uma variante a algum algoritmo, se não houver seeds comuns ou se
            algum treino das seeds comuns não chegar aos `until` passos.
    """
    seeds = data.groupby(["config", "variant"])["seed"].unique()
    if len(seeds) < len(ALGO_GROUPS) * len(VARIANTS):
        raise SystemExit(f"Faltam variantes: só há {', '.join('/'.join(pair) for pair in seeds.index)}")
    common = set.intersection(*(set(values) for values in seeds))
    if not common:
        raise SystemExit("Não há seeds comuns aos três algoritmos")
    data = data[data["seed"].isin(common)]
    reached = data.groupby(["config", "variant", "seed"])["timesteps"].max()
    if reached.min() < until:
        short = ", ".join("/".join(run) for run in reached[reached < until].index)
        raise SystemExit(f"Treinos que não chegam aos {until} passos: {short}. "
                         f"O maior número de passos comum é {reached.min()}.")
    return data[data["timesteps"] <= until]


def tidy(table: pd.DataFrame) -> pd.DataFrame:
    """Põe as colunas `variant` e `algo` à frente e ordena as linhas pela ordem das variantes e dos algoritmos."""
    table = table.rename(columns={"config": "algo"})
    rank = {name: i for i, name in enumerate([*VARIANTS, *ALGO_GROUPS])}
    first = ["variant", "algo"]
    table = table.sort_values(first, key=lambda column: column.map(rank))
    return table[first + [c for c in table.columns if c not in first]].reset_index(drop=True)


def retention(summary: pd.DataFrame) -> pd.DataFrame:
    """`original_return` de cada variante a dividir pelo do original, com o mesmo algoritmo.

    Args:
        summary (pd.DataFrame): A tabela de médias de `compare`, com as colunas `variant` e `algo`.

    Returns:
        pd.DataFrame: Uma linha por algoritmo e variante alterada, com as duas médias e a razão.
    """
    in_original = summary[summary["variant"] == "original"].set_index("algo")["original_return"]
    table = summary.loc[summary["variant"] != "original", ["variant", "algo", "original_return"]].copy()
    table["original_return_in_original"] = table["algo"].map(in_original)
    table["retention"] = table["original_return"] / table["original_return_in_original"]
    return table.reset_index(drop=True)


def compare(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resume e testa cada variante à parte e calcula a retenção.

    Args:
        data (pd.DataFrame): Avaliações já cortadas por `cut`.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tabela de médias com IC, a dos
            testes de Welch contra o SAC e a da retenção.
    """
    summaries, tests = [], []
    for variant in VARIANTS:
        per_seed = final_per_seed(data[data["variant"] == variant])
        summaries.append(summarise(per_seed).assign(variant=variant))
        welch = welch_tests(per_seed, REFERENCE)
        tests.append(welch[welch["metric"] == WELCH_METRIC].assign(variant=variant))
    summary = tidy(pd.concat(summaries, ignore_index=True))
    return summary, tidy(pd.concat(tests, ignore_index=True)), retention(summary)


def plot_by_variant(data: pd.DataFrame, path: Path) -> None:
    """Desenha um painel por variante, com a curva do `original_return` de cada algoritmo."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, variant in zip(axes.flat, VARIANTS):
        for algo in ALGO_GROUPS:
            draw_curve(ax, data[(data["variant"] == variant) & (data["config"] == algo)], "original_return", algo)
        ax.set_title(variant)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("passos de treino")
    for ax in axes[:, 0]:
        ax.set_ylabel("original_return")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def until_label(until: int) -> str:
    """Nome da pasta de resultados para um corte: 1000000 dá "1m" e 300000 dá "300k"."""
    if until % 1_000_000 == 0:
        return f"{until // 1_000_000}m"
    if until % 1000 == 0:
        return f"{until // 1000}k"
    return str(until)


def main() -> None:
    """Corta os treinos no passo pedido e escreve a comparação dos três algoritmos em results/algos/."""
    parser = argparse.ArgumentParser(description="Compara o SAC, o TD3 e o PPO com o mesmo número de passos.")
    parser.add_argument("--until", type=int, default=1_000_000, help="passo de treino onde cortar todos os treinos")
    args = parser.parse_args()

    data = cut(load_algorithms(Path("runs")), args.until)
    print(f"Seeds comuns: {', '.join(sorted(data['seed'].unique()))}")
    out_dir = Path("results/algos") / until_label(args.until)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, welch, retention_table = compare(data)
    for name, table, digits in [("summary", summary, 3), ("welch", welch, 4), ("retention", retention_table, 3)]:
        table.to_csv(out_dir / f"{name}.csv", index=False)
        (out_dir / f"{name}.md").write_text(table.round(digits).to_markdown(index=False), encoding="utf-8")
        print(table.round(digits).to_string(index=False))
    plot_by_variant(data, out_dir / "curves_by_variant.png")


if __name__ == "__main__":
    main()
