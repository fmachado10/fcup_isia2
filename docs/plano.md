# Trabalho 2: plano e decisões

ISIA 2026/27. Alterações ao Hopper-v5 (Gymnasium/MuJoCo) e agente SAC (Stable-Baselines3).

Este documento explica o que decidimos e porquê. Os resultados vêm de `results/` e o
registo das alterações de hiperparâmetros está em [hiperparametros.md](hiperparametros.md).

## 1. Pergunta

Como é que três tipos de alteração ao ambiente, um por categoria do enunciado (recompensa,
espaço de estados e desafio adicional), mudam a aprendizagem e o desempenho final de um
agente SAC, quando o algoritmo e os hiperparâmetros ficam iguais aos da baseline?

Manter o agente fixo é o que permite atribuir as diferenças ao ambiente.

## 2. Ambiente: Hopper-v5

Um robô 2D de uma perna (tronco, coxa, perna e pé) tem de avançar para a frente aos saltos.

| | |
|---|---|
| Ações | 3 valores contínuos em [-1, 1]: binário da anca, do joelho e do tornozelo |
| Observação | 11 valores: altura e ângulo do tronco, ângulos das 3 articulações e as 6 velocidades |
| Recompensa por passo | velocidade para a frente + 1 (por estar de pé) − 0,001 × soma dos binários ao quadrado |
| Fim do episódio | cai (tronco abaixo de 0,7 m ou inclinado mais de 0,2 rad) ou chega aos 1000 passos |

Porquê o Hopper:

- O enunciado refere simulações robóticas, e o professor aprovou o MuJoCo, desde que nos concentremos no ambiente do Gymnasium e usemos wrappers.
- É o mais simples dos robôs MuJoCo (3 motores, contra 6 do Walker2d). Cada treino é mais barato, e por isso cabem mais seeds e mais testes estatísticos.
- A recompensa tem parcelas separadas, que o ambiente devolve em `info`. Isso permite medir a recompensa original mesmo quando a alteramos.
- Cair ou não cair dá uma métrica de sucesso natural.

## 3. Alterações

Todas são wrappers Gymnasium (`src/hopper_rl/wrappers.py`), aplicados sobre o `Hopper-v5`
sem mudar os ficheiros do Gymnasium. Cada variante tem uma só alteração, para que o efeito
observado tenha uma só causa.

| Variante | Categoria | O que muda | Parâmetro |
|---|---|---|---|
| `original` | baseline | nada | |
| `energy_penalty` | recompensa | subtrai 0,1 × soma dos binários ao quadrado a cada passo | `weight = 0.1` |
| `no_velocities` | espaço de estados | a observação perde as 6 velocidades e fica com as 5 posições | |
| `weak_knee` | desafio adicional | o motor do joelho só aplica 50 % do binário pedido | `strength = 0.5` |

**`energy_penalty`.** O custo de controlo original (0,001) é tão pequeno que o agente quase o
ignora. Ao multiplicá-lo por 100, a penalização chega a 0,3 por passo com os motores no
máximo. Isto é uma fração relevante do bónus de 1 por estar de pé, mas não torna preferível
ficar parado, porque avançar continua a dar mais recompensa do que a penalização retira.
Hipótese: o agente aprende um andar que gasta menos energia, talvez à custa de alguma velocidade.

**`no_velocities`.** Sem velocidades, o agente vê duas situações com a mesma pose mas a
mover-se de forma diferente como se fossem iguais, e o problema passa a ter observação
parcial. A rede do SAC não tem memória, por isso não consegue estimar as velocidades a
partir de observações anteriores. Hipótese: aprende mais devagar, cai mais e fica com pior
desempenho final. Se a diferença for grande, uma extensão natural é juntar as últimas
observações com o wrapper `FrameStackObservation` do Gymnasium e ver quanto se recupera.

**`weak_knee`.** Simula um motor avariado ou gasto. O agente não é informado: continua a pedir
binários em [-1, 1], mas o joelho só aplica metade. Os 50 % foram escolhidos para ser uma
limitação clara, sem tornar o salto impossível. Os treinos preliminares (secção 8) confirmam que o agente
consegue avançar com este valor. Hipótese: menor velocidade, com o agente a compensar com a anca e o tornozelo.

Os testes em `tests/test_wrappers.py` confirmam que cada wrapper muda só o que diz mudar, e
`tests/test_envs.py` passa todas as variantes pelo verificador do Gymnasium (`check_env`).

## 4. Algoritmo: SAC

Escolhemos o Soft Actor-Critic (Haarnoja et al., 2018):

- As ações do Hopper são contínuas, o que exclui o DQN. Ficam o SAC, o TD3, o DDPG, o PPO e o A2C.
- É off-policy e reaproveita a experiência guardada num replay buffer. Por isso precisa de menos passos de simulação do que o PPO, o que conta num ambiente MuJoCo, que é mais pesado.
- Ajusta automaticamente o coeficiente de entropia (`ent_coef = "auto"`), o que deixa menos um hiperparâmetro sensível para afinar.
- O TD3 e o DDPG ficam como comparação possível na semana 3. O DDPG é o antecessor dos dois e costuma ser menos estável (Fujimoto et al., 2018).

## 5. Hiperparâmetros

**Ponto de partida** (`configs/sac.toml`): os valores por omissão do SB3, que seguem o artigo
do SAC, com `learning_starts = 10000`, como no RL Baselines3 Zoo para o Hopper.

**Afinação**, feita só no Hopper original. Os hiperparâmetros escolhidos são depois usados
em todas as variantes, para não misturar o efeito do ambiente com o da afinação.

Mudamos um hiperparâmetro de cada vez em relação à base. Com poucos recursos, isto dá
6 configurações em vez das 27 de uma grelha completa, e cada diferença tem uma só causa.
A contrapartida é não vermos interações entre hiperparâmetros.

| Hiperparâmetro | Valores testados | Razão |
|---|---|---|
| `learning_rate` | 1e-4, **3e-4**, 1e-3 | O mais influente em geral; testamos cerca de 3 vezes abaixo e acima, em escala logarítmica. |
| `gamma` | 0.98, **0.99**, 0.995 | Muda o horizonte de planeamento de ~50 para ~200 passos (1/(1−γ)). A recompensa do Hopper é densa, por isso um horizonte curto pode bastar; um longo pode ajudar a evitar quedas. |
| `net_arch` | [64, 64], **[256, 256]**, [400, 300] | Uma rede pequena (mais rápida) e a rede usada no artigo do TD3. |

A negrito, a base. Ficam fixos `batch_size`, `tau` e `buffer_size`, que costumam ter menos
influência, para limitar o número de treinos.

**Orçamento:** 300 mil passos por treino e 3 seeds por configuração. Isto chega para ordenar
as configurações; os treinos finais terão 1 milhão de passos.

**Critério de escolha**, fixado antes de ver os resultados para não o ajustarmos aos números:
a configuração com maior `original_return` médio no fim do treino. Em caso de empate dentro
dos intervalos de confiança, fica a base, ou a mais simples.

**Resultado:** ficou a base, que teve o maior `original_return` (3149 ± 737) e a menor taxa
de quedas (13 %). A tabela completa e a leitura de cada configuração estão em
[hiperparametros.md](hiperparametros.md).

## 6. Avaliação

- **Métricas comparáveis entre variantes.** A recompensa da `energy_penalty` é diferente da original, por isso não se pode comparar diretamente. Para cada episódio de avaliação registamos (`src/hopper_rl/evaluate.py`): a recompensa original do Hopper (`original_return`, reconstruída a partir de `info`), a distância percorrida, a velocidade média, a energia (soma dos binários ao quadrado), se caiu (`fell`) e a recompensa da própria variante (`return`).
- **Curvas de aprendizagem.** A cada 10 mil passos, 10 episódios com a política determinística, gravados em `eval.csv` (callback `PeriodicEval` em `train.py`).
- **Seeds.** Cada configuração corre com várias seeds (3 na afinação, 5 ou mais nos treinos finais), porque um único treino de deep RL pode ser enganador (Henderson et al., 2018). As seeds de avaliação começam em 10000, para não coincidirem com as de treino.
- **Resultado final de cada treino:** a média das 3 últimas avaliações, para reduzir o ruído de uma avaliação isolada.
- **Estatística:** média e intervalo de confiança a 95 % com a distribuição t de Student (`experiments/analyse.py`). Na semana 3, acrescentamos um teste de Welch entre cada variante e a baseline.
- **Avaliação cruzada (semana 3):** o agente treinado no original avaliado nas variantes e vice-versa, para medir a robustez.

## 7. Custo computacional

Medido neste portátil (6 núcleos físicos e 12 lógicos, RTX 2060):

- O SAC no Hopper faz cerca de 64 passos/s com 1 thread e 75 com 4. Como mais threads quase não aceleram, cada treino corre com 1 thread e correm 6 em paralelo (`experiments/run_experiments.py`). Em paralelo, cada treino desce para cerca de 41 passos/s, mas o total (cerca de 250 passos/s) é mais de 3 vezes o de um treino sozinho com 4 threads.
- Não usamos a GPU. Com redes pequenas e lotes de 256 exemplos, o tempo vai sobretudo para a simulação e para passar dados entre CPU e GPU. Correr 6 treinos em CPU em paralelo rende mais do que 1 na GPU. Esta escolha não foi medida; parte do que é habitual com redes pequenas.
- Um treino de 300 mil passos demora entre 2 e 3 horas (a rede [400, 300] é a mais lenta; a [64, 64] a mais rápida). A afinação e as variantes preliminares (33 treinos) levaram cerca de 14 horas, sem contar uma pausa de uma hora com o portátil suspenso. Os treinos finais (4 variantes × 5 seeds × 1 milhão de passos) vão levar perto de 25 horas, por isso têm de arrancar logo que a afinação esteja decidida.

## 8. Resultados preliminares das variantes

SAC com a configuração base, 300 mil passos e 3 seeds por variante. Cada valor é a média
das 3 últimas avaliações de cada treino, com IC a 95 %. Fonte: `results/variants/summary.md`
e as curvas em `results/variants/`. A energia por metro e a velocidade foram calculadas a
partir dos mesmos `eval.csv` (média ± desvio padrão entre seeds).

| Variante | `original_return` | Distância (m) | Quedas | Energia por metro | Velocidade (m/s) |
|---|---|---|---|---|---|
| `original` | 3149 ± 737 | 17,6 ± 4,9 | 13 % | 46 ± 4 | 2,32 ± 0,13 |
| `energy_penalty` | 1999 ± 552 | 11,3 ± 3,3 | 67 % | 36 ± 5 | 2,41 ± 0,04 |
| `weak_knee` | 1841 ± 696 | 10,1 ± 4,0 | 68 % | 36 ± 8 | 2,20 ± 0,08 |
| `no_velocities` | 262 ± 75 | 1,0 ± 0,3 | 100 % | 190 ± 3 | 0,96 ± 0,12 |

O que se vê até agora:

- **`energy_penalty`.** O agente gasta cerca de 23 % menos energia por metro do que no original e anda à mesma velocidade, o que confirma a primeira parte da hipótese. O custo não está na velocidade, como esperávamos, mas na estabilidade: cai em dois terços dos episódios. A penalização retira em média só cerca de 2 % da recompensa (`return` 1959 contra `original_return` 1999), mas muda claramente o comportamento.
- **`weak_knee`.** Com metade do binário no joelho o agente ainda avança a uma velocidade parecida, por isso o valor de 50 % não torna a tarefa impossível. Tal como na `energy_penalty`, cai muito mais vezes.
- **`no_velocities`.** O agente não aprende a andar: avança cerca de 1 m e cai ao fim de 110 a 150 passos em todas as seeds. Confirma que, sem velocidades, uma política sem memória não consegue equilibrar o Hopper. Proposta para a semana 3: acrescentar uma variante com `FrameStackObservation` (últimas observações juntas) para medir quanto do desempenho se recupera.
- As curvas da `energy_penalty` e da `weak_knee` ainda estão a subir aos 300 mil passos, por isso a diferença para o original pode diminuir nos treinos de 1 milhão. Estes números servem para confirmar que as variantes fazem sentido, não para conclusões finais.

## 9. Estado e próximos passos

| Semana | Pedido no enunciado | Estado |
|---|---|---|
| 1 | Escolher o ambiente, identificar e implementar alterações | Feito: 3 variantes implementadas como wrappers e testadas |
| 2 | Algoritmo, agente, afinação de hiperparâmetros documentada | Feito: SAC integrado; afinação com 21 treinos e escolha da base pelo critério fixado antes; comparação preliminar das 4 variantes (12 treinos) |
| 3 | Treino e avaliação com várias seeds, comparação com o original, apresentação | Por fazer: treinos finais de 1M passos com a configuração base e 5 seeds (cerca de 25 horas), testes de Welch, avaliação cruzada, vídeos e slides |

## 10. Limitações conhecidas

- A afinação com um hiperparâmetro de cada vez não deteta interações entre eles.
- Os valores dos parâmetros das variantes (0,1 e 50 %) foram escolhidos por raciocínio e não por calibração. Se uma variante se revelar trivial ou impossível, ajustamos o valor e registamos a mudança.
- Com 3 seeds, os intervalos de confiança da afinação vão ser largos. Servem para ordenar configurações, não para tirar conclusões finais.

## Referências

- Fujimoto, S., van Hoof, H. e Meger, D. (2018). Addressing Function Approximation Error in Actor-Critic Methods. ICML.
- Haarnoja, T., Zhou, A., Abbeel, P. e Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. ICML.
- Henderson, P. et al. (2018). Deep Reinforcement Learning that Matters. AAAI.
- Raffin, A. et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. JMLR, 22(268).
- Sutton, R. S. e Barto, A. G. (2018). Reinforcement Learning: An Introduction (2.ª ed.). MIT Press.
- Todorov, E., Erez, T. e Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. IROS.
- Towers, M. et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032.
