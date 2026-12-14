# CLAUDE.md

Orientações para o Claude Code neste repositório.

## Contexto

Trabalho prático 2 de ISIA (FCUP, 2026/27): alterar um ambiente Gymnasium, treinar agentes
com três algoritmos do Stable-Baselines3 e comparar com o ambiente original. A entrega final é uma apresentação.
O grupo tem dois estudantes: Rodrigo Dias e Francisco Machado.

- O ambiente é o `Hopper-v5` (MuJoCo), aprovado pelo docente, que recomendou fazer as alterações com wrappers.
- O plano, as decisões e as respetivas razões estão em `docs/plano.md`; o registo de hiperparâmetros em `docs/hiperparametros.md`.
- Os algoritmos são o SAC (afinado, `runs/final/`), o TD3 e o PPO (sem afinação, `runs/td3/` e `runs/ppo/`); a escolha e as hipóteses estão em `docs/plano.md`, secção 13.
- O código está em `src/hopper_rl/`, os testes em `tests/` e os scripts de experiências em `experiments/`. A saída em bruto vai para `runs/` e os resumos para `results/`.

## O que o enunciado pede

- Semana 1: escolher o ambiente, identificar alterações significativas (recompensa, desafios, espaço de estados) e implementá-las mantendo a interface Gymnasium.
- Semana 2: escolher três algoritmos do SB3, de preferência de famílias diferentes, integrar os agentes e afinar os hiperparâmetros, documentando cada alteração e a razão. A análise discute a eficácia de cada algoritmo e a sua adequação ao ambiente.
- Semana 3: treinar e avaliar com métricas adequadas e várias seeds (resultados estatisticamente significativos), comparar com o ambiente original e preparar a apresentação.

## Princípio geral

O trabalho deve ser feito como o fariam estudantes universitários do 3.º ano: rigoroso e bem
justificado, mas com uma dimensão proporcional a uma unidade curricular. Cada decisão tem uma
razão escrita em `docs/plano.md` ou em `docs/hiperparametros.md`, e cada ficheiro tem de poder
ser explicado pelo grupo na apresentação. Entre uma solução elegante e uma óbvia, escolher a óbvia.

## Língua e estilo

- Português europeu (pt-PT, Acordo Ortográfico) em todo o texto: documentação, comentários, docstrings, slides, commits e respostas.
- Termos técnicos em inglês quando são os usados na área: wrapper, seed, replay buffer, baseline, policy, reward shaping.
- Identificadores no código (variáveis, funções, classes, ficheiros, nomes das variantes) em inglês.
- Sem emojis. Sem texto com ar de gerado por IA: nada de frases de enchimento, adjetivos promocionais ("robusto", "abrangente"), conclusões que repetem o que já foi dito, nem excesso de negrito e listas.
- Tom de relatório académico: direto, na primeira pessoa do plural. Explicar o porquê e não só o quê. Assumir limitações e resultados negativos.

## Código

- PEP 8, type hints nas assinaturas e docstrings no estilo Google em pt-PT (secções `Args:`, `Returns:`, `Raises:`, `Attributes:` em inglês).
- Comentários explicam o porquê, não repetem o código.
- Cada alteração ao ambiente é um wrapper em `wrappers.py`, que herda também de `gym.utils.RecordConstructorArgs`, e é registada em `VARIANTS` em `envs.py`. Uma variante tem uma só alteração.
- Os hiperparâmetros ficam em `configs/<algo>.toml`, não soltos no código; a chave `algo` diz o algoritmo, e `algos.py` cria e carrega os modelos. Qualquer mudança é registada em `docs/hiperparametros.md`.
- Usar o que o Gymnasium e o SB3 já oferecem antes de escrever infraestrutura nova. Sem abstrações prematuras (factories, registries genéricos, hierarquias de classes).
- Funções curtas (até cerca de 30 linhas) e módulos abaixo de 300 linhas.
- Sem código morto nem `print` de debug esquecidos.

## Rigor

- Não inventar resultados nem referências. Cada número apresentado vem de `results/` ou de um treino identificado em `runs/`.
- Comparar variantes com métricas que não dependem da recompensa da variante (`original_return`, `distance`, `fell`, `energy`), porque a `energy_penalty` muda a recompensa.
- Várias seeds por configuração; média com IC a 95 % (t de Student). Não tirar conclusões de um único treino.
- Mudar o ambiente ou o treino invalida os resultados anteriores; avisar quando for preciso voltar a correr experiências.
- Cada alteração de lógica é acompanhada de testes simples em `tests/`. Correr `pytest -m "not slow"` antes de dar uma tarefa por concluída.
- Se algo não foi testado ou verificado, dizê-lo explicitamente.

## Git

- Commits pequenos, com mensagem em português no imperativo.
- Não fazer commit de `runs/` nem de `.venv/`.

## Comandos

```powershell
.venv\Scripts\Activate.ps1
pytest -m "not slow"
python -m hopper_rl.train --variant original --seed 1 --timesteps 20000      # treino rápido de teste
python experiments/run_experiments.py tuning --seeds 1 2 3 --timesteps 300000 --workers 6
python experiments/run_experiments.py final --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
python experiments/run_experiments.py td3 --seeds 1 2 3 4 5 --timesteps 1000000 --workers 6
python experiments/analyse.py tuning
python experiments/compare_algorithms.py --until 1000000
```
