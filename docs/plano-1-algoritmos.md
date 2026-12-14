# Plano 1: acrescentar o TD3 e o PPO

O enunciado atualizado pede três algoritmos do Stable-Baselines3, de preferência de famílias
diferentes, e que a análise discuta a eficácia de cada um e a sua adequação ao ambiente. O
projeto foi feito com a versão anterior do enunciado (um só algoritmo) e só tem SAC. Este plano
acrescenta o TD3 e o PPO sem voltar a treinar o SAC e sem invalidar os resultados que já temos.

**Concluído quando:** o TD3 e o PPO estiverem treinados nas 4 variantes com 1 M passos e o
mesmo protocolo de avaliação do SAC, as tabelas e os testes estiverem em `results/`, a
documentação estiver atualizada e a verificação de regressão do SAC passar (lista no fim).

**Estado (14/12):** concluído. Este plano previa 3 seeds para o TD3 e o PPO; a 14/12 treinámos
também as seeds 4 e 5, com os mesmos ficheiros de configuração, e os resultados finais dos três
algoritmos usam 5 seeds (`plano.md`, secção 13).

## 1. Decisões

### 1.1 Algoritmos

| Algoritmo | Ramo na taxonomia da OpenAI (Spinning Up) | Política | Dados | Porquê |
|---|---|---|---|---|
| SAC | entre otimização da política e Q-learning | estocástica, entropia máxima | off-policy | já treinado e afinado |
| TD3 | o mesmo ramo do SAC | determinística, com ruído gaussiano para explorar | off-policy | sucessor do DDPG (exemplo do enunciado), que corrige a sobrestimação dos valores Q; isola o efeito de uma política estocástica contra uma determinística |
| PPO | otimização da política | estocástica | on-policy | exemplo do enunciado e de outro ramo; mede o custo de não reaproveitar a experiência |

O SAC e o TD3 ficam no mesmo ramo da taxonomia. O enunciado diz "preferably", e a escolha
justifica-se pela diferença entre política estocástica e determinística, e entre as formas de
explorar. Descartados:

- **DQN** (Q-learning puro): exige ações discretas. Discretizar os 3 motores com um wrapper (por exemplo 3 níveis por motor, 27 ações) seria possível, mas é um risco grande para um dia e afasta a comparação do Hopper original. Vai para o trabalho futuro.
- **DDPG**: o TD3 é a sua versão corrigida (Fujimoto et al., 2018); ter os dois não acrescenta um ramo.
- **A2C**: mesmo ramo do PPO e, em geral, pior no MuJoCo.

### 1.2 Hiperparâmetros

**Regra:** os hiperparâmetros que os três partilham (learning rate 3e-4, γ = 0,99 e rede
[256, 256]) ficam iguais aos do SAC; os específicos de cada algoritmo ficam com os valores do
respetivo artigo, que são os valores por omissão do SB3. Não há afinação nova.

**Porquê:** não há tempo para afinar (a afinação do SAC levou 21 treinos). Igualar o que é comum
deixa o algoritmo como única diferença. A afinação do SAC acabou por manter os valores por
omissão, por isso, na prática, os três usam os valores por omissão ou do artigo, com o que é
comum igualado. Mesmo assim, o SAC foi o único a passar por uma afinação, e isso vai para as
limitações.

**TD3** (`configs/td3.toml`):

| Hiperparâmetro | Valor | Origem |
|---|---|---|
| `learning_rate` | 3e-4 | igual ao SAC (o SB3 usa 1e-3) |
| `buffer_size`, `batch_size`, `tau`, `gamma`, `train_freq`, `gradient_steps` | 1 000 000, 256, 0,005, 0,99, 1, 1 | iguais ao SAC |
| `learning_starts` | 10 000 | igual ao SAC (o SB3 usa 100) |
| `policy_delay`, `target_policy_noise`, `target_noise_clip` | 2, 0,2, 0,5 | artigo do TD3 (= SB3) |
| ruído de exploração | gaussiano, desvio padrão 0,1 | artigo do TD3; o SB3 não põe ruído por omissão |
| `net_arch` | [256, 256] | igual ao SAC; o SB3 usa [400, 300], que na afinação do SAC não foi melhor |

**PPO** (`configs/ppo.toml`):

| Hiperparâmetro | Valor | Origem |
|---|---|---|
| `learning_rate`, `gamma` | 3e-4, 0,99 | iguais ao SAC (e aos valores por omissão do PPO) |
| `n_steps`, `batch_size`, `n_epochs`, `gae_lambda`, `clip_range`, `ent_coef` | 2048, 64, 10, 0,95, 0,2, 0,0 | artigo do PPO para o MuJoCo (= SB3) |
| `net_arch` | [256, 256] | igual ao SAC; o SB3 usa [64, 64] |

Não usamos `VecNormalize` no PPO. Costuma ajudar no MuJoCo, mas o ambiente tem de ser igual nos
três algoritmos, e a avaliação passaria a depender das estatísticas de normalização. Vai para as
limitações.

### 1.3 Orçamento

**1 M passos × 3 seeds × 4 variantes, para o TD3 e para o PPO**, o que dá 24 treinos novos. O
SAC já tem 1 M passos com 5 seeds em `runs/final`. As comparações entre algoritmos usam as seeds
comuns aos três (1 a 3).

Porquê 1 M passos e não 300 mil:

- **Os nossos próprios resultados mostram que 300 mil passos enganam.** Com o SAC, aos 300 mil passos, a `energy_penalty` e a `weak_knee` pareciam muito piores do que o original (67 % de quedas). Aos 1 M ficaram perto dele (`plano.md`, secções 8 e 9). Comparar algoritmos só aos 300 mil passos mediria sobretudo a velocidade de aprendizagem, e não o efeito das alterações.
- Os três algoritmos ficam comparáveis com os resultados principais do SAC, que são de 1 M passos.
- 1 M passos é o orçamento do artigo do PPO para o MuJoCo.

Porquê 3 seeds e não 5: com 5 seeds, o TD3 levaria cerca de 20 h (estimativa), o que não cabe
no prazo.

**Os treinos de 1 M passos incluem os de 300 mil.** Verificámos a 12/12 que, com a mesma seed,
os treinos do SAC de 1 M passos são iguais aos de 300 mil até aos 300 mil (o `eval.csv` é
idêntico em `original/s1` e `weak_knee/s1`). Isto acontece porque nenhum hiperparâmetro do SAC
depende do total de passos. No TD3 e no PPO acontece o mesmo, porque o learning rate e o
`clip_range` são constantes. Ainda não o verificámos para estes dois. Daqui vêm duas vantagens:

- a comparação aos 300 mil passos (eficiência de amostras) sai dos mesmos treinos, sem custo;
- se os treinos não acabarem a tempo, podemos analisar no maior número de passos a que todos chegaram (secção 4).

**Velocidade medida** (12/12, 1 thread, um treino sozinho, sem avaliações, Hopper original, rede
[256, 256]): PPO 876 passos/s, TD3 117 e SAC 71.

**Tempos estimados** (não medidos). Partem do tempo real dos treinos finais do SAC (479 min por
treino de 1 M passos, com 6 em paralelo) e da velocidade relativa medida acima:

| Grupo | Treinos | Por treino | Total com 6 em paralelo |
|---|---|---|---|
| PPO, 1 M, seeds 1 a 3 | 12 | cerca de 1 h | 2 h a 2 h 30 |
| TD3, 1 M, seeds 1 a 3 | 12 | cerca de 5 h | 10 h a 13 h |
| Opcional: PPO, 1 M, seeds 4 e 5 | 8 | cerca de 1 h | cerca de 2 h |

O intervalo do TD3 conta com a margem de erro das previsões anteriores: nos treinos finais do
SAC prevíamos 25 h e foram 32 h (mais 28 %). As seeds 4 e 5 do TD3 levariam mais 10 h e ficam de
fora.

### 1.4 Hipóteses e testes, fixados antes de ver os resultados

- **H1, eficiência de amostras:** no original, aos 300 mil passos, o SAC e o TD3 ficam acima do PPO, porque reaproveitam a experiência guardada. Aos 1 M passos a diferença diminui, mas o PPO continua abaixo.
- **H2, `no_velocities`:** falha com os três algoritmos, porque nenhum tem memória. A falta de velocidades é um problema da observação e não do algoritmo.
- **H3, `energy_penalty` e `weak_knee`:** o efeito vai no mesmo sentido nos três (atraso na aprendizagem; menos energia na `energy_penalty`). Como o PPO aprende mais devagar, esperamos que, com ele, o atraso ainda pese aos 1 M passos, enquanto com o SAC já quase desapareceu.
- **TD3 contra SAC:** esperamos um comportamento parecido, sem hipótese sobre o sentido da diferença.

Testes, todos aos 1 M passos. Os valores aos 300 mil passos são só descritivos, para H1:

- **Dentro de cada algoritmo:** teste de Welch de cada variante contra o original, com Bonferroni para 3 comparações (p < 0,017), nas métricas de sempre. É o `analyse.py`, como no SAC.
- **Entre algoritmos, em cada variante:** Welch do TD3 e do PPO contra o SAC (a referência, por ser o único afinado), com Bonferroni para 2 comparações (p < 0,025), no `original_return`, nas seeds 1 a 3.
- **Retenção (descritiva, sem teste):** o `original_return` da variante a dividir pelo do original, com o mesmo algoritmo e as mesmas seeds. Responde à pergunta "a alteração afeta os três da mesma forma?".
- Com 3 seeds, só diferenças muito grandes chegam a ser significativas. O SAC tem 5 seeds em `results/final`, e por isso deteta diferenças menores. Ao comparar quais efeitos são significativos em cada algoritmo, usar as seeds 1 a 3 também no SAC, ou dizer que o número de seeds é diferente.

## 2. Alterações ao código

| Ficheiro | Alteração |
|---|---|
| `configs/sac.toml` | acrescentar `algo = "sac"` no topo; nenhum hiperparâmetro muda |
| `configs/td3.toml`, `configs/ppo.toml` (novos) | os valores da secção 1.2; o ruído do TD3 fica numa secção `[noise]` com `std = 0.1`, porque o TOML não guarda objetos |
| `src/hopper_rl/algos.py` (novo, cerca de 40 linhas) | `ALGOS = {"sac": SAC, "td3": TD3, "ppo": PPO}`; `build_model(config, env, seed, tensorboard_log)`, que cria o modelo e o ruído do TD3; `load_model(model_path)`, que lê o `config.json` da pasta do modelo e usa a classe certa (sem `config.json` ou sem `algo`, assume SAC, por causa dos treinos antigos) |
| `src/hopper_rl/train.py` | usar `build_model` em vez de `SAC(...)`; gravar o `algo` no `config.json`; docstrings e mensagens deixam de dizer só SAC |
| `src/hopper_rl/evaluate.py`, `src/hopper_rl/watch.py` | `SAC.load` passa a `load_model` |
| `experiments/cross_evaluate.py`, `experiments/record_videos.py` | `SAC.load` passa a `load_model`; com os modelos SAC, o comportamento fica igual |
| `experiments/run_experiments.py` | grupos `ppo` e `td3` com as 4 variantes e o ficheiro de configuração de cada um (`GROUP_CONFIG`); os outros grupos continuam com `sac.toml` |
| `experiments/compare_algorithms.py` (novo, cerca de 120 linhas) | lê `runs/final` (SAC), `runs/td3` e `runs/ppo`, corta todos em `--until` passos e usa só as seeds comuns aos três. Reutiliza `load_group`, `final_per_seed`, `summarise` e `welch_tests` do `analyse.py`. Escreve em `results/algos/<until>/` (por exemplo `results/algos/1m/` e `results/algos/300k/`): `summary` (algoritmo × variante), `welch` (TD3 e PPO contra o SAC em cada variante), `retention` e `curves_by_variant.png` (4 painéis com 3 curvas cada) |
| `experiments/benchmark.py` (novo, cerca de 40 linhas) | a medição de passos/s da secção 1.3, gravada em `results/algos/speed.csv`, para o número dos slides ter uma fonte |
| Opcional: `experiments/record_videos.py` | um GIF do TD3 e um do PPO no original (seed mediana), com o nome do algoritmo no ficheiro para não substituir o do SAC |

Pormenores do PPO que não precisam de código novo, mas que devem ficar escritos no `plano.md`:

- O `PeriodicEval` funciona com o PPO porque há um só ambiente de treino: `num_timesteps` sobe de 1 em 1 durante a recolha. A avaliação a meio de um rollout usa outro ambiente e não mexe no rollout buffer.
- O PPO pára nos 1 001 472 passos (489 rollouts de 2048), mas a avaliação dos 1 000 000 existe. As 3 últimas avaliações são as mesmas que nos outros algoritmos (980, 990 e 1000 mil).

## 3. Testes e verificações

- **`tests/test_algos.py` (rápido):** cada `configs/*.toml` cria, sem treinar, um modelo do algoritmo certo no Hopper; o TD3 tem ruído de ação; o `load_model` de uma pasta sem `config.json` devolve um SAC.
- **`tests/test_train.py` (lento):** parametrizar também por algoritmo, com configurações mínimas (no PPO, `n_steps = 200` e `batch_size = 50`), mantendo a verificação das avaliações aos 200 e 400 passos.
- **`tests/test_compare_algorithms.py` (rápido, dados sintéticos):** a retenção é a variante a dividir pelo original do mesmo algoritmo; o Welch é contra o SAC; o corte em `--until` e o filtro das seeds comuns funcionam.
- **Regressão do SAC:** correr `python -m hopper_rl.train --variant original --seed 1 --timesteps 20000 --runs-dir <pasta temporária>`. As 2 linhas do `eval.csv` têm de ser iguais às 2 primeiras de `runs/variants/original/s1/eval.csv`. Se não forem, o código novo mudou o SAC: parar e ver o que mudou.
- **Smoke test:** 20 mil passos com `configs/ppo.toml` e com `configs/td3.toml`; depois, `evaluate` e `watch` com os modelos. Com 1 M passos não há tempo para repetir os treinos, por isso este teste é obrigatório.
- **O corte aos 300 mil passos no TD3 e no PPO:** confirmar com o smoke test que dois treinos com a mesma seed e totais diferentes (por exemplo 20 mil e 30 mil passos) dão o mesmo `eval.csv` até aos 20 mil. Se não derem, a comparação aos 300 mil passos não pode sair dos treinos de 1 M.
- `pytest` completo e `ruff check` antes de cada commit.

## 4. Ordem de trabalho

As horas partem de começar às 12h45 de sábado, 12/12, e são estimativas.

| # | Passo | Tempo | Hora prevista | Portátil |
|---|---|---|---|---|
| 1 | Código da secção 2, sem `compare_algorithms.py` nem `benchmark.py` | 1 h | até 13h45 | livre |
| 2 | Testes, regressão do SAC, smoke tests e verificação do corte | 30 min | até 14h15 | livre |
| 3 | Commit ("Acrescenta o TD3 e o PPO ao treino") e lançar os treinos num terminal (comandos abaixo) | 5 min | 14h15 | ocupado 12 a 15 h |
| 4 | Enquanto treina, **antes de ver os resultados do TD3**: escrever no `plano.md` a secção nova com as decisões 1.1 a 1.4 (pré-registo) | 30 min | sábado à tarde | |
| 5 | Enquanto treina: `compare_algorithms.py` e os seus testes | 45 min | sábado à tarde | |
| 6 | Enquanto treina: README, `CLAUDE.md` e `hiperparametros.md`; os slides do plano 2 que não dependem dos resultados | 2 h 30 | sábado à tarde e à noite | |
| 7 | Quando o PPO acabar: `python experiments/analyse.py ppo` e confirmar que a curva do original sobe. Se ficar parada perto de zero, procurar o erro antes de o TD3 avançar muito | 15 min | 16h15 a 16h45 | |
| 8 | Quando todos os treinos do TD3 passarem os 300 mil passos: `compare_algorithms.py --until 300000`. Serve de rascunho para os slides e de reserva se a noite correr mal | 15 min | cerca das 23h | |
| 9 | Quando o TD3 acabar: `analyse.py td3`, `compare_algorithms.py --until 1000000` e `benchmark.py` com o portátil livre. Opcional: vídeos e seeds 4 e 5 do PPO | 30 min | domingo, entre as 2h e as 5h30 ou de manhã | livre |
| 10 | Resultados e leitura no `plano.md`, atualizar as secções 14 (estado) e 15 (limitações), que mudaram de número com a secção nova (13); commit | 45 min | domingo de manhã | |

Comandos do passo 3. O PPO vai primeiro: em 2 h a 2 h 30 fica completo e confirma, num treino
inteiro, que um algoritmo novo funciona antes de o TD3 ocupar o portátil a noite toda.

```powershell
python experiments/run_experiments.py ppo --seeds 1 2 3 --timesteps 1000000 --workers 6
python experiments/run_experiments.py td3 --seeds 1 2 3 --timesteps 1000000 --workers 6
```

**Pontos de controlo:**

- Cerca de 1 h depois de o TD3 arrancar, contar as linhas dos `eval.csv` (uma por cada 10 mil passos) e projetar a hora de fim de cada ronda.
- **Domingo às 10h:** se o TD3 ainda não tiver acabado, parar os treinos e analisar no maior número de passos a que todos chegaram (`--until`). A partir daí o tempo vai para os slides. Um treino interrompido não grava o `model.zip`, por isso não há vídeo nem `watch` desse agente. O `eval.csv` fica completo até onde chegou.

## 5. Implicações

- **Computador:** 12 a 15 h com o portátil ocupado, durante a noite de sábado para domingo. Tem de estar ligado à corrente e com a tampa aberta: o `run_experiments.py` pede ao Windows para não suspender, mas fechar a tampa suspende. O `benchmark.py` tem de correr com o portátil livre, senão os números ficam errados.
- **Sem margem para repetir:** um erro descoberto tarde não pode ser corrigido com outro treino de 1 M passos. Por isso os smoke tests e a regressão do SAC são obrigatórios antes de lançar, e o PPO corre primeiro.
- **Resultados do SAC:** nenhum é invalidado, desde que a regressão passe. A avaliação cruzada, a extensão `no_velocities_stack` e os vídeos continuam a ser só do SAC, e os slides têm de o dizer.
- **Pergunta do trabalho:** passa de "como mudam a aprendizagem e o desempenho de um agente SAC" para "como mudam, e se o efeito depende do algoritmo". Manter o agente fixo continua a valer dentro de cada algoritmo. Muda o título do README, a secção 1 do `plano.md` e o título dos slides.
- **Justiça da comparação:** o SAC passou por uma afinação e os outros não. O que atenua: a afinação manteve os valores por omissão, e o que é comum aos três está igualado. Com 1 M passos, o orçamento deixa de prejudicar o PPO.
- **Custo:** por passo, o PPO é cerca de 12 vezes mais rápido do que o SAC e o TD3 cerca de 1,6 vezes. Com o mesmo número de passos, o PPO gasta muito menos tempo de relógio. A discussão da adequação de cada algoritmo deve ter em conta os dois eixos: desempenho por passo e por hora.
- **Potência estatística:** 3 seeds para o TD3 e o PPO, contra 5 do SAC (secção 1.4). As seeds 4 e 5 do PPO custam cerca de 2 h e podem correr no domingo de manhã, se houver tempo.
- **Documentação a atualizar:** README (título, comandos, estrutura); `plano.md` (secções 1 e 4, secção nova, 13 e 14; referências a Schulman et al., 2017, para o PPO, e a Achiam, 2018, para a taxonomia); `hiperparametros.md` (linhas novas, com data); `CLAUDE.md` ("escolher um algoritmo" passa a três); `perguntas-respostas.md` (no plano 2).
- **Dependências:** nenhuma nova. O TD3 e o PPO vêm no `stable_baselines3`.

## 6. Riscos

| Risco | O que fazer |
|---|---|
| O TD3 demora mais do que o estimado | Pontos de controlo da secção 4; às 10h de domingo, analisar no maior número de passos comum e dizê-lo |
| A regressão do SAC falha | Parar antes de lançar treinos e comparar o código com o último commit |
| O corte aos 300 mil passos não dá os mesmos valores no TD3 ou no PPO | A comparação aos 300 mil passos fica de fora; a de 1 M não é afetada |
| O PPO aprende pouco | É um resultado possível (H1). Confirmar que não é um erro: a curva sobe, o smoke test passa e os outros algoritmos treinam com o mesmo código |
| O portátil suspende ou desliga durante a noite | Voltar a correr o mesmo comando: os treinos com `model.zip` são saltados. Os que estavam a meio recomeçam do zero, e o mais provável é já não acabarem: usar o corte das 10h |

## Lista de conclusão

- [x] Regressão do SAC: `eval.csv` igual
- [x] Corte aos 300 mil passos verificado no TD3 e no PPO
- [x] `pytest` completo e `ruff check` sem erros
- [x] 24 treinos novos com `model.zip` (`runs/ppo/`, `runs/td3/`), ou o corte das 10h aplicado e escrito; mais 16 a 14/12 (seeds 4 e 5)
- [x] `results/ppo/`, `results/td3/`, `results/algos/1m/`, `results/algos/300k/` e `results/algos/speed.csv`
- [x] Secção nova no `plano.md`, com o pré-registo escrito antes dos resultados do TD3, e depois os resultados e a leitura
- [x] README, `CLAUDE.md` e `hiperparametros.md` atualizados
- [x] Commits feitos
