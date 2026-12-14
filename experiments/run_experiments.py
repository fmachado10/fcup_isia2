"""Corre um grupo de treinos em paralelo, um processo por treino.

Grupos:
- tuning: afinação de hiperparâmetros do SAC no Hopper original (docs/hiperparametros.md);
- variants: as quatro variantes do Hopper com os mesmos hiperparâmetros (configs/sac.toml),
  em treinos curtos para confirmar que as variantes fazem sentido;
- final: os mesmos treinos das variantes, com mais passos e mais seeds, numa pasta à parte;
- extension: a no_velocities com as últimas observações juntas (docs/plano.md, secção 11).
  Fica num grupo à parte para não mudar os testes de Welch dos treinos finais;
- td3 e ppo: as quatro variantes treinadas com o TD3 e com o PPO (docs/plano.md, secção 13),
  com configs/td3.toml e configs/ppo.toml. Os outros grupos usam configs/sac.toml.

Nos grupos de variantes os treinos são ordenados por seed (seed 1 de todas as variantes,
depois a seed 2, ...). Assim, se a execução parar a meio, as seeds terminadas cobrem todas
as variantes.

Os treinos já terminados (com model.zip) são saltados, por isso, se a execução for
interrompida, basta voltar a correr o mesmo comando para continuar.

Uso (na raiz do repositório):
    python experiments/run_experiments.py tuning --seeds 1 2 3 --timesteps 300000 --workers 6
    python experiments/run_experiments.py variants --seeds 1 2 3 --timesteps 300000 --workers 6
    python experiments/run_experiments.py final --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
    python experiments/run_experiments.py extension --seeds 1 2 3 4 5 --timesteps 1000000 --workers 5
    python experiments/run_experiments.py ppo --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
    python experiments/run_experiments.py td3 --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
"""

import argparse
import copy
import ctypes
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from hopper_rl.train import load_config, train

BASE_CONFIG = Path("configs/sac.toml")
RUNS_DIR = Path("runs")

# Variantes treinadas em cada grupo.
MAIN_VARIANTS = ["original", "energy_penalty", "no_velocities", "weak_knee"]
GROUP_VARIANTS = {
    "variants": MAIN_VARIANTS,
    "final": MAIN_VARIANTS,
    "extension": ["no_velocities_stack"],
    "td3": MAIN_VARIANTS,
    "ppo": MAIN_VARIANTS,
}
# Ficheiro de configuração de cada grupo que não usa o do SAC (BASE_CONFIG).
GROUP_CONFIG = {
    "td3": Path("configs/td3.toml"),
    "ppo": Path("configs/ppo.toml"),
}

# Nome da configuração -> alterações à secção [model] de configs/sac.toml.
# Muda-se um hiperparâmetro de cada vez em relação à base, para que cada diferença
# nos resultados tenha uma só causa. A razão de cada valor está em docs/hiperparametros.md.
TUNING = {
    "base": {},
    "lr_1e-4": {"learning_rate": 1e-4},
    "lr_1e-3": {"learning_rate": 1e-3},
    "gamma_0.98": {"gamma": 0.98},
    "gamma_0.995": {"gamma": 0.995},
    "net_64_64": {"policy_kwargs": {"net_arch": [64, 64]}},
    "net_400_300": {"policy_kwargs": {"net_arch": [400, 300]}},
}


def build_jobs(group: str, seeds: list[int], timesteps: int) -> list[dict]:
    """Lista os treinos do grupo, um por combinação de configuração (ou variante) e seed."""
    base = load_config(GROUP_CONFIG.get(group, BASE_CONFIG))
    jobs = []
    if group == "tuning":
        for name, overrides in TUNING.items():
            config = copy.deepcopy(base)
            config["model"].update(overrides)
            for seed in seeds:
                jobs.append({"variant": "original", "seed": seed, "config": config,
                             "out_dir": RUNS_DIR / "tuning" / name / f"s{seed}", "timesteps": timesteps})
    else:
        for seed in seeds:
            for variant in GROUP_VARIANTS[group]:
                jobs.append({"variant": variant, "seed": seed, "config": base,
                             "out_dir": RUNS_DIR / group / variant / f"s{seed}", "timesteps": timesteps})
    return jobs


def run_job(job: dict) -> Path:
    """Corre um treino num processo à parte, com uma só thread (ver hopper_rl.train)."""
    torch.set_num_threads(1)
    train(job["variant"], job["seed"], job["config"], job["out_dir"], job["timesteps"], progress_bar=False)
    return job["out_dir"]


def keep_awake() -> None:
    """Pede ao Windows para não suspender o computador enquanto este processo corre.

    Uma suspensão pára os treinos (já nos custou uma hora na afinação). O pedido acaba
    sozinho quando o processo termina; não muda as definições de energia. Fechar a tampa
    do portátil continua a suspendê-lo.
    """
    if sys.platform == "win32":
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main() -> None:
    """Corre em paralelo os treinos do grupo pedido que ainda não têm modelo final."""
    parser = argparse.ArgumentParser(description="Corre um grupo de treinos em paralelo.")
    parser.add_argument("group", choices=["tuning", *GROUP_VARIANTS])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    jobs = build_jobs(args.group, args.seeds, args.timesteps)
    pending = [job for job in jobs if not (job["out_dir"] / "model.zip").exists()]
    print(f"{len(pending)} treinos por fazer ({len(jobs) - len(pending)} já feitos), "
          f"{args.workers} em paralelo", flush=True)

    keep_awake()
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_job, job) for job in pending]
        for done, future in enumerate(as_completed(futures), start=1):
            minutes = (time.time() - start) / 60
            print(f"[{done}/{len(pending)}] {future.result()} ({minutes:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
