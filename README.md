# Hopper com alterações, treinado com SAC, TD3 e PPO

ISIA 2026/27, trabalho 2. Alteramos o ambiente `Hopper-v5` do Gymnasium (MuJoCo) com
wrappers, treinamos agentes de três algoritmos do Stable-Baselines3 (SAC, TD3 e PPO) em
cada variante e comparamos com o ambiente original e entre algoritmos.

As decisões e a sua justificação estão em [docs/plano.md](docs/plano.md); o registo dos
hiperparâmetros em [docs/hiperparametros.md](docs/hiperparametros.md).

**Grupo PL2_WG09:** Rodrigo Dias (202407281) e Francisco Machado (202403514).

## Variantes

| Variante | Alteração |
|---|---|
| `original` | Hopper-v5 sem alterações (baseline) |
| `energy_penalty` | Recompensa: penalização da energia gasta 100 vezes maior |
| `no_velocities` | Espaço de estados: a observação perde as 6 velocidades |
| `weak_knee` | Desafio: o motor do joelho só tem 50 % da força |
| `no_velocities_stack` | Extensão: a `no_velocities` com as últimas 4 observações juntas (`FrameStackObservation`) |

## Algoritmos

| Algoritmo | Configuração | Treinos |
|---|---|---|
| SAC | `configs/sac.toml` (afinado, secção 5 do plano) | `runs/final/`, 5 seeds |
| TD3 | `configs/td3.toml` (valores do artigo, com o que é comum igual ao SAC) | `runs/td3/`, 5 seeds |
| PPO | `configs/ppo.toml` (valores do artigo, com o que é comum igual ao SAC) | `runs/ppo/`, 5 seeds |

O algoritmo de cada treino vem da chave `algo` do ficheiro de configuração (secção 13 do plano).

## Instalação

É preciso Python 3.12 a 3.14: o `numpy==2.5.5` de `requirements.txt` já não suporta o 3.11. O PyTorch
instala-se primeiro, na versão só de CPU (ver docs/plano.md, secção 7). Testámos a instalação com
Python 3.13 em Windows e em macOS; em Linux não a testámos.

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

macOS e Linux (no macOS, o PyTorch do PyPI já é só de CPU, por isso dispensa o `--index-url`):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # no macOS: pip install torch==2.15.0
pip install -r requirements.txt
```

## Comandos

```powershell
pytest -m "not slow"                                   # testes rápidos (~10 s)
pytest                                                 # inclui um treino curto de cada algoritmo em cada variante
python -m hopper_rl.train --variant weak_knee --seed 1                    # um treino completo com o SAC
python -m hopper_rl.train --variant weak_knee --seed 1 --config configs/td3.toml   # o mesmo com o TD3
python -m hopper_rl.evaluate runs/weak_knee/sac_s1/model.zip --variant weak_knee --episodes 20
python -m hopper_rl.watch runs/weak_knee/sac_s1/model.zip --variant weak_knee     # ver o agente numa janela
python experiments/run_experiments.py tuning --seeds 1 2 3 --timesteps 300000 --workers 6
python experiments/run_experiments.py variants --seeds 1 2 3 --timesteps 300000 --workers 6
python experiments/run_experiments.py final --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
python experiments/run_experiments.py extension --seeds 1 2 3 4 5 --timesteps 1000000 --workers 5
python experiments/run_experiments.py ppo --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
python experiments/run_experiments.py td3 --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
python experiments/analyse.py tuning                   # tabela e curvas em results/tuning/
python experiments/analyse.py final                    # tabela, curvas e testes de Welch em results/final/
python experiments/analyse.py extension --add final/original final/no_velocities --baseline no_velocities_stack
python experiments/analyse.py td3                      # o mesmo que o final, para o TD3 (e ppo para o PPO)
python experiments/compare_algorithms.py --until 1000000   # os três algoritmos em results/algos/1m/
python experiments/compare_algorithms.py --until 300000    # eficiência de amostras em results/algos/300k/
python experiments/benchmark.py                        # passos/s de cada algoritmo em results/algos/speed.csv
python experiments/cross_evaluate.py --workers 6       # avaliação cruzada em results/cross/
python experiments/record_videos.py                    # GIF de cada agente em results/videos/
tensorboard --logdir runs                              # curvas de treino em http://localhost:6006
```

A apresentação está em `slides/` (`apresentacao.pptx` e o PDF), com o guião e as perguntas
e respostas preparadas para a defesa.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/hopper_rl/` | `wrappers.py` (alterações), `envs.py` (variantes), `algos.py` (algoritmos), `train.py`, `evaluate.py`, `watch.py` |
| `configs/` | hiperparâmetros do SAC, do TD3 e do PPO |
| `experiments/` | treinos em paralelo, análise estatística, comparação de algoritmos, avaliação cruzada, vídeos e medição da velocidade |
| `tests/` | testes dos wrappers, do ambiente, dos algoritmos, do treino e das análises |
| `runs/` | saída em bruto dos treinos (fora do git) |
| `results/` | tabelas, gráficos e vídeos usados na apresentação |
| `docs/` | plano, decisões e registo de hiperparâmetros |
| `slides/` | apresentação, guião e perguntas e respostas |
