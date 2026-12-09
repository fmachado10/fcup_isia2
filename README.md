# Hopper com alterações, treinado com SAC

ISIA 2026/27, trabalho 2. Alteramos o ambiente `Hopper-v5` do Gymnasium (MuJoCo) com
wrappers, treinamos um agente SAC do Stable-Baselines3 em cada variante e comparamos
com o ambiente original.

As decisões e a sua justificação estão em [docs/plano.md](docs/plano.md); o registo dos
hiperparâmetros em [docs/hiperparametros.md](docs/hiperparametros.md).

**Grupo:** Rodrigo Dias (202407281) e Francisco Machado (202403514).

## Variantes

| Variante | Alteração |
|---|---|
| `original` | Hopper-v5 sem alterações (baseline) |
| `energy_penalty` | Recompensa: penalização da energia gasta 100 vezes maior |
| `no_velocities` | Espaço de estados: a observação perde as 6 velocidades |
| `weak_knee` | Desafio: o motor do joelho só tem 50 % da força |
| `no_velocities_stack` | Extensão: a `no_velocities` com as últimas 4 observações juntas (`FrameStackObservation`) |

## Instalação (Windows, PowerShell)

É preciso Python 3.11 a 3.14. O PyTorch instala-se primeiro, na versão só de CPU (ver docs/plano.md, secção 7).

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Comandos

```powershell
pytest -m "not slow"                                   # testes rápidos (~10 s)
pytest                                                 # inclui um treino curto em cada variante
python -m hopper_rl.train --variant weak_knee --seed 1                    # um treino completo
python -m hopper_rl.evaluate runs/weak_knee/sac_s1/model.zip --variant weak_knee --episodes 20
python -m hopper_rl.watch runs/weak_knee/sac_s1/model.zip --variant weak_knee     # ver o agente numa janela
python experiments/run_experiments.py tuning --seeds 1 2 3 --timesteps 300000 --workers 6
python experiments/run_experiments.py variants --seeds 1 2 3 --timesteps 300000 --workers 6
python experiments/run_experiments.py final --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
python experiments/run_experiments.py extension --seeds 1 2 3 4 5 --timesteps 1000000 --workers 5
python experiments/analyse.py tuning                   # tabela e curvas em results/tuning/
python experiments/analyse.py final                    # tabela, curvas e testes de Welch em results/final/
python experiments/analyse.py extension --add final/original final/no_velocities --baseline no_velocities_stack
python experiments/cross_evaluate.py --workers 6       # avaliação cruzada em results/cross/
python experiments/record_videos.py                    # GIF de cada agente em results/videos/
tensorboard --logdir runs                              # curvas de treino em http://localhost:6006
```

A apresentação está em `slides/` (`apresentacao.pptx` e o PDF), com o guião e as perguntas
e respostas preparadas para a defesa.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/hopper_rl/` | `wrappers.py` (alterações), `envs.py` (variantes), `train.py`, `evaluate.py`, `watch.py` |
| `configs/` | hiperparâmetros do SAC |
| `experiments/` | treinos em paralelo, análise estatística, avaliação cruzada e vídeos |
| `tests/` | testes dos wrappers, do ambiente, do treino e das análises |
| `runs/` | saída em bruto dos treinos (fora do git) |
| `results/` | tabelas, gráficos e vídeos usados na apresentação |
| `docs/` | plano, decisões e registo de hiperparâmetros |
| `slides/` | apresentação, guião e perguntas e respostas |
