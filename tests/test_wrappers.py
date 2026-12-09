"""Testes dos wrappers de cada variante: cada um tem de alterar só o que diz alterar."""

import numpy as np

from hopper_rl.envs import STACK_SIZE, make_env
from hopper_rl.wrappers import KNEE_ACTUATOR, N_POSITIONS

ACTION = np.array([0.5, 0.8, -0.3], dtype=np.float32)


def step_once(variant: str, seed: int = 0):
    """Faz reset e um passo com a mesma ação, devolvendo o ambiente e o resultado do passo."""
    env = make_env(variant)
    env.reset(seed=seed)
    return env, env.step(ACTION)


def test_energy_penalty_subtracts_weighted_energy():
    _, (_, original_reward, *_) = step_once("original")
    env, (_, reward, *_) = step_once("energy_penalty")
    energy = float(np.sum(np.square(ACTION)))
    assert np.isclose(reward, original_reward - 0.1 * energy)
    env.close()


def test_energy_penalty_keeps_original_reward_parts_in_info():
    _, (_, _, _, _, original_info) = step_once("original")
    env, (_, _, _, _, info) = step_once("energy_penalty")
    assert info["reward_forward"] == original_info["reward_forward"]
    env.close()


def test_no_velocities_keeps_only_positions():
    _, (original_obs, *_) = step_once("original")
    env, (obs, *_) = step_once("no_velocities")
    assert obs.shape == (N_POSITIONS,)
    assert env.observation_space.shape == (N_POSITIONS,)
    assert np.array_equal(obs, original_obs[:N_POSITIONS])
    env.close()


def test_no_velocities_stack_shifts_previous_positions():
    env = make_env("no_velocities_stack")
    first, _ = env.reset(seed=0)
    second, *_ = env.step(ACTION)
    _, (positions, *_) = step_once("no_velocities")
    assert second.shape == (STACK_SIZE, N_POSITIONS)
    # A observação mais recente fica no fim; a anterior recua uma posição.
    assert np.array_equal(second[-1], positions)
    assert np.array_equal(second[-2], first[-1])
    env.close()


def test_weak_knee_halves_only_the_knee_torque():
    env, _ = step_once("weak_knee")
    applied = env.unwrapped.data.ctrl
    assert np.isclose(applied[KNEE_ACTUATOR], 0.5 * ACTION[KNEE_ACTUATOR])
    other = [i for i in range(len(ACTION)) if i != KNEE_ACTUATOR]
    assert np.allclose(applied[other], ACTION[other])
    env.close()
