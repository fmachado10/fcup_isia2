"""Wrappers que alteram o Hopper-v5, um por categoria de alteração do enunciado.

- `EnergyPenalty`: altera a recompensa.
- `NoVelocities`: altera o espaço de estados (observação parcial).
- `WeakKnee`: acrescenta um desafio (um motor com metade da força).

Os valores por omissão dos parâmetros estão justificados em docs/plano.md, secção 3.

Todos herdam também de `RecordConstructorArgs`, como os wrappers do próprio Gymnasium:
guarda os argumentos do construtor, o que permite ao `check_env` recriar o ambiente.
"""

import gymnasium as gym
import numpy as np

# No Hopper-v5 a observação tem 11 valores: 5 posições (altura do tronco e ângulos do
# tronco, coxa, perna e pé) seguidas de 6 velocidades (ver hopper_v5.py, _get_obs).
N_POSITIONS = 5
# Ordem dos motores no Hopper-v5: 0 = anca (thigh_joint), 1 = joelho (leg_joint), 2 = tornozelo (foot_joint).
KNEE_ACTUATOR = 1


class EnergyPenalty(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Penaliza a energia gasta pelos motores, para obrigar a um andar mais económico.

    O Hopper original já desconta 0.001 x soma dos binários ao quadrado, um valor tão
    pequeno que quase não influencia a política. Este wrapper soma uma penalização
    100 vezes maior sobre o mesmo termo.

    Attributes:
        weight (float): Peso da penalização extra por passo.
    """

    def __init__(self, env: gym.Env, weight: float = 0.1):
        gym.utils.RecordConstructorArgs.__init__(self, weight=weight)
        gym.Wrapper.__init__(self, env)
        self.weight = weight

    def step(self, action):
        """Dá um passo no ambiente e desconta a penalização da energia gasta nesse passo.

        Args:
            action (np.ndarray): Binários pedidos aos 3 motores, em [-1, 1].

        Returns:
            tuple: `(obs, reward, terminated, truncated, info)`, como no Gymnasium. Só a
                recompensa muda; `info` mantém as parcelas da recompensa original.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        # data.ctrl é o binário efetivamente aplicado aos motores neste passo.
        energy = float(np.sum(np.square(self.env.unwrapped.data.ctrl)))
        return obs, reward - self.weight * energy, terminated, truncated, info


class NoVelocities(gym.ObservationWrapper, gym.utils.RecordConstructorArgs):
    """Retira as 6 velocidades da observação, deixando só as 5 posições.

    O agente deixa de saber a que velocidade se move e passa a ter observação parcial:
    duas situações com a mesma pose mas velocidades diferentes parecem-lhe iguais.
    """

    def __init__(self, env: gym.Env):
        gym.utils.RecordConstructorArgs.__init__(self)
        gym.ObservationWrapper.__init__(self, env)
        space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=space.low[:N_POSITIONS], high=space.high[:N_POSITIONS], dtype=space.dtype
        )

    def observation(self, observation):
        """Fica com as 5 primeiras componentes da observação, que são as posições.

        Args:
            observation (np.ndarray): Observação do Hopper-v5, com 11 valores.

        Returns:
            np.ndarray: As 5 posições, sem as velocidades.
        """
        return observation[:N_POSITIONS]


class WeakKnee(gym.ActionWrapper, gym.utils.RecordConstructorArgs):
    """Reduz a força do motor do joelho, simulando um motor avariado ou gasto.

    O espaço de ações não muda: o agente continua a pedir valores em [-1, 1], mas o
    joelho só aplica uma fração do binário pedido, e o agente não é informado disso.

    Attributes:
        strength (float): Fração da força original que o joelho mantém.
    """

    def __init__(self, env: gym.Env, strength: float = 0.5):
        gym.utils.RecordConstructorArgs.__init__(self, strength=strength)
        gym.ActionWrapper.__init__(self, env)
        self.strength = strength

    def action(self, action):
        """Multiplica o binário do joelho por `strength` antes de a ação chegar ao simulador.

        Args:
            action (np.ndarray): Binários pedidos pelo agente, em [-1, 1].

        Returns:
            np.ndarray: Uma cópia da ação, com o joelho enfraquecido e os outros motores iguais.
        """
        weakened = np.array(action, dtype=np.float32)
        weakened[KNEE_ACTUATOR] *= self.strength
        return weakened
