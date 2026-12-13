"""Grava em GIF um episódio de cada agente final, para a apresentação.

Para mostrar um agente típico e não o melhor, cada vídeo usa o modelo da seed mediana:
avaliamos o model.zip de cada seed em 10 episódios no ambiente do vídeo e ficamos com o
de `original_return` mediano. O episódio gravado é o primeiro da avaliação (seed 10000),
com a política determinística, como em `hopper_rl.evaluate`.

Os GIF ficam em results/videos/<agente>_in_<ambiente>.gif (com o algoritmo à frente, por exemplo
td3_original_in_original.gif, nos agentes que não são do SAC), com uma imagem a cada 5 passos
(0,04 s de simulação), o que dá 25 imagens por segundo em tempo real. Usamos GIF porque o
imageio, que já vem com o gymnasium[mujoco], os escreve sem precisar do ffmpeg.

Uso (na raiz do repositório):
    python experiments/record_videos.py
"""

from pathlib import Path

import imageio.v3 as iio
from stable_baselines3.common.base_class import BaseAlgorithm

from hopper_rl.algos import load_model
from hopper_rl.envs import make_env
from hopper_rl.evaluate import evaluate, run_episode

RUNS_DIR = Path("runs")
OUT_DIR = Path("results/videos")
# (grupo, variante onde o agente foi treinado, variante onde é gravado)
VIDEOS = [
    ("final", "original", "original"),
    ("final", "energy_penalty", "energy_penalty"),
    ("final", "weak_knee", "weak_knee"),
    ("final", "no_velocities", "no_velocities"),
    ("final", "original", "weak_knee"),
    ("extension", "no_velocities_stack", "no_velocities_stack"),
    ("td3", "original", "original"),
    ("ppo", "original", "original"),
]
# Grupos de runs/ treinados com outro algoritmo que não o SAC; o nome do GIF começa pelo grupo.
OTHER_ALGO_GROUPS = ["td3", "ppo"]
SCORE_EPISODES = 10
EPISODE_SEED = 10_000
FRAME_SKIP = 5


def seed_scores(seed_dirs: list[Path], variant: str) -> dict[str, float]:
    """`original_return` médio de cada modelo final em `SCORE_EPISODES` episódios da variante."""
    scores = {}
    for seed_dir in seed_dirs:
        model = load_model(seed_dir / "model.zip")
        scores[seed_dir.name] = evaluate(model, variant, SCORE_EPISODES)["original_return"].mean()
    return scores


def median_seed(scores: dict[str, float]) -> str:
    """Seed com o valor mediano (com um número par de seeds, a de baixo das duas do meio)."""
    ordered = sorted(scores, key=scores.get)
    return ordered[(len(ordered) - 1) // 2]


def record_gif(model: BaseAlgorithm, variant: str, path: Path) -> None:
    """Grava num GIF o episódio de avaliação com a seed `EPISODE_SEED`.

    Args:
        model (BaseAlgorithm): Modelo treinado.
        variant (str): Variante onde o episódio corre.
        path (Path): Ficheiro GIF a escrever.
    """
    # A câmara "track" do hopper.xml segue o centro de massa; a câmara por omissão em
    # rgb_array fica parada e o Hopper sai do enquadramento ao fim de poucos metros.
    env = make_env(variant, render_mode="rgb_array", camera_name="track")
    obs, _ = env.reset(seed=EPISODE_SEED)
    frames = [env.render()]
    terminated = truncated = False
    step = 0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        step += 1
        if step % FRAME_SKIP == 0 or terminated:
            frames.append(env.render())
    frame_ms = FRAME_SKIP * env.unwrapped.dt * 1000
    env.close()
    iio.imwrite(path, frames, duration=frame_ms, loop=0)


def main() -> None:
    """Grava o GIF de cada entrada de `VIDEOS` e salta as que ainda não têm todos os treinos."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for group, trained_in, evaluated_in in VIDEOS:
        seed_dirs = sorted((RUNS_DIR / group / trained_in).glob("s*"))
        if not seed_dirs or not all((d / "model.zip").exists() for d in seed_dirs):
            print(f"Treinos em falta ou por acabar em {RUNS_DIR / group / trained_in}; salto este vídeo")
            continue
        seed = median_seed(seed_scores(seed_dirs, evaluated_in))
        model = load_model(RUNS_DIR / group / trained_in / seed / "model.zip")
        prefix = f"{group}_" if group in OTHER_ALGO_GROUPS else ""
        path = OUT_DIR / f"{prefix}{trained_in}_in_{evaluated_in}.gif"
        record_gif(model, evaluated_in, path)
        # O mesmo episódio sem desenho, para as métricas: a seed e a política são as mesmas.
        env = make_env(evaluated_in)
        m = run_episode(model, env, EPISODE_SEED)
        env.close()
        ending = "caiu" if m["fell"] else "chegou aos 1000 passos"
        print(f"{path} ({group}/{trained_in}/{seed}): {m['distance']:.1f} m em {m['length']} passos, "
              f"original_return {m['original_return']:.0f}, {ending}", flush=True)


if __name__ == "__main__":
    main()
