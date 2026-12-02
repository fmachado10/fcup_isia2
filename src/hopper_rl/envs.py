"""Criação do Hopper-v5 original e das suas variantes.

Cada variante é o Hopper-v5 com uma lista de wrappers Gymnasium aplicados por ordem.
As alterações ao ambiente são feitas com wrappers, como recomendado pelo docente,
em vez de editar os ficheiros de gymnasium/envs/mujoco/.
"""

import gymnasium as gym

from hopper_rl.wrappers import EnergyPenalty, NoVelocities, WeakKnee

BASE_ENV_ID = "Hopper-v5"

# Nome da variante -> wrappers a aplicar sobre o Hopper-v5, por esta ordem.
# "original" é a baseline pedida no enunciado: o ambiente sem alterações.
VARIANTS: dict[str, list[type[gym.Wrapper]]] = {
    "original": [],
    "energy_penalty": [EnergyPenalty],
    "no_velocities": [NoVelocities],
    "weak_knee": [WeakKnee],
}


def make_env(variant: str = "original", render_mode: str | None = None) -> gym.Env:
    """Cria o Hopper-v5 com os wrappers da variante pedida.

    Args:
        variant (str): Nome da variante, uma das chaves de `VARIANTS`.
        render_mode (str | None): `None` para treino, `"human"` para ver uma janela
            ou `"rgb_array"` para gravar vídeo.

    Returns:
        gym.Env: O ambiente pronto a usar; falta chamar `reset`.

    Raises:
        ValueError: Se a variante não existir.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Variante desconhecida: {variant!r}. Opções: {', '.join(VARIANTS)}")
    env = gym.make(BASE_ENV_ID, render_mode=render_mode)
    for wrapper in VARIANTS[variant]:
        env = wrapper(env)
    return env
