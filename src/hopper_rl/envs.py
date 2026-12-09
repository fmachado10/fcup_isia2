"""Criação do Hopper-v5 original e das suas variantes.

Cada variante é o Hopper-v5 com uma lista de wrappers Gymnasium aplicados por ordem.
As alterações ao ambiente são feitas com wrappers, como recomendado pelo docente,
em vez de editar os ficheiros de gymnasium/envs/mujoco/.
"""

from collections.abc import Callable
from functools import partial

import gymnasium as gym
from gymnasium.wrappers import FrameStackObservation

from hopper_rl.wrappers import EnergyPenalty, NoVelocities, WeakKnee

BASE_ENV_ID = "Hopper-v5"
# Observações juntas na extensão no_velocities_stack (docs/plano.md, secção 11).
STACK_SIZE = 4

# Nome da variante -> wrappers a aplicar sobre o Hopper-v5, por esta ordem.
# "original" é a baseline pedida no enunciado: o ambiente sem alterações.
VARIANTS: dict[str, list[Callable[[gym.Env], gym.Env]]] = {
    "original": [],
    "energy_penalty": [EnergyPenalty],
    "no_velocities": [NoVelocities],
    "weak_knee": [WeakKnee],
    # Extensão e não uma quarta alteração: o ambiente é o da no_velocities, mas a política
    # recebe as últimas STACK_SIZE observações, de onde pode estimar as velocidades.
    "no_velocities_stack": [NoVelocities, partial(FrameStackObservation, stack_size=STACK_SIZE)],
}


def make_env(variant: str = "original", render_mode: str | None = None, **make_kwargs) -> gym.Env:
    """Cria o Hopper-v5 com os wrappers da variante pedida.

    Args:
        variant (str): Nome da variante, uma das chaves de `VARIANTS`.
        render_mode (str | None): `None` para treino, `"human"` para ver uma janela
            ou `"rgb_array"` para gravar vídeo.
        **make_kwargs: Outros argumentos do `gym.make`, por exemplo `camera_name` ao gravar vídeo.

    Returns:
        gym.Env: O ambiente pronto a usar; falta chamar `reset`.

    Raises:
        ValueError: Se a variante não existir.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Variante desconhecida: {variant!r}. Opções: {', '.join(VARIANTS)}")
    env = gym.make(BASE_ENV_ID, render_mode=render_mode, **make_kwargs)
    for wrapper in VARIANTS[variant]:
        env = wrapper(env)
    return env
