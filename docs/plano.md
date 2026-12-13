# Trabalho 2: plano e decisões

ISIA 2026/27. Alterações ao Hopper-v5 (Gymnasium/MuJoCo) e agentes SAC, TD3 e PPO (Stable-Baselines3).

Este documento explica o que decidimos e porquê. Os resultados vêm de `results/` e o
registo das alterações de hiperparâmetros está em [hiperparametros.md](hiperparametros.md).

## 1. Pergunta

Como é que três tipos de alteração ao ambiente, um por categoria do enunciado (recompensa,
espaço de estados e desafio adicional), mudam a aprendizagem e o desempenho final de um
agente, quando o algoritmo e os hiperparâmetros ficam iguais aos da baseline? E o efeito de
cada alteração depende do algoritmo (SAC, TD3 ou PPO)?

Manter o agente fixo dentro de cada algoritmo é o que permite atribuir as diferenças ao
ambiente. A comparação entre algoritmos (secção 13) foi acrescentada no fim, quando o enunciado
passou a pedir três algoritmos.

## 2. Ambiente: Hopper-v5

Um robô 2D de uma perna (tronco, coxa, perna e pé) tem de avançar para a frente aos saltos.

| | |
|---|---|
| Ações | 3 valores contínuos em [-1, 1]: binário da anca, do joelho e do tornozelo |
| Observação | 11 valores: altura e ângulo do tronco, ângulos das 3 articulações e as 6 velocidades |
| Recompensa por passo | velocidade para a frente + 1 (por estar de pé) − 0,001 × soma dos binários ao quadrado |
| Fim do episódio | cai (tronco abaixo de 0,7 m ou inclinado mais de 0,2 rad) ou chega aos 1000 passos |

Pelas propriedades de ambientes dadas nas aulas (ISIA_2; Russell e Norvig, 2022), o Hopper
original é totalmente observável, de um só agente, determinístico (o MuJoCo não tem ruído; só a
pose inicial é sorteada no `reset`), sequencial, estático (o simulador espera pela ação do
agente) e contínuo nos estados e nas ações. O agente não conhece a dinâmica, e por isso os três
algoritmos são model-free. A observação tem a propriedade de Markov: a posição x, a única parte
do estado que fica de fora, não influencia a dinâmica nem a recompensa. O problema é, portanto,
um MDP (Sutton e Barto, 2018, cap. 3).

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

No formalismo das aulas, um MDP fica definido pela dinâmica p(s′, r | s, a) (ISIA_8; Sutton e
Barto, 2018). Cada variante mexe numa peça diferente. A `energy_penalty` muda r. A `weak_knee`
muda a distribuição de s′ para a mesma ação a, sem mudar o espaço de ações. A `no_velocities`
não muda a dinâmica, mas o agente deixa de observar o estado completo, e o problema passa de
MDP a POMDP.

**`energy_penalty`.** O custo de controlo original (0,001) é tão pequeno que o agente quase o
ignora. Ao multiplicá-lo por 100, a penalização chega a 0,3 por passo com os motores no
máximo. Isto é uma fração relevante do bónus de 1 por estar de pé, mas não torna preferível
ficar parado, porque avançar continua a dar mais recompensa do que a penalização retira.
Hipótese: o agente aprende um andar que gasta menos energia, talvez à custa de alguma velocidade.

**`no_velocities`.** Sem velocidades, o agente vê duas situações com a mesma pose mas a
mover-se de forma diferente como se fossem iguais, e o problema passa a ter observação
parcial (um POMDP). A rede do SAC não tem memória: é um agente reativo simples (ISIA_2), que
escolhe a ação só a partir da perceção atual, e um agente assim só funciona bem quando o
ambiente é totalmente observável. Não consegue, por isso, estimar as velocidades a
partir de observações anteriores. Hipótese: aprende mais devagar, cai mais e fica com pior
desempenho final. Se a diferença for grande, uma extensão natural é juntar as últimas
observações com o wrapper `FrameStackObservation` do Gymnasium e ver quanto se recupera
(secção 11).

**`weak_knee`.** Simula um motor avariado ou gasto. O agente não é informado: continua a pedir
binários em [-1, 1], mas o joelho só aplica metade. Os 50 % foram escolhidos para ser uma
limitação clara, sem tornar o salto impossível. Os treinos preliminares (secção 8) confirmam que o agente
consegue avançar com este valor. Hipótese: menor velocidade, com o agente a compensar com a anca e o tornozelo.

Os testes em `tests/test_wrappers.py` confirmam que cada wrapper muda só o que diz mudar, e
`tests/test_envs.py` passa todas as variantes pelo verificador do Gymnasium (`check_env`).

## 4. Algoritmo principal: SAC

Escolhemos o Soft Actor-Critic (Haarnoja et al., 2018):

- As ações do Hopper são contínuas, o que exclui o DQN. Ficam o SAC, o TD3, o DDPG, o PPO e o A2C.
- É off-policy e reaproveita a experiência guardada num replay buffer. Por isso precisa de menos passos de simulação do que o PPO, o que conta num ambiente MuJoCo, que é mais pesado.
- Ajusta automaticamente o coeficiente de entropia (`ent_coef = "auto"`), o que deixa menos um hiperparâmetro sensível para afinar.
- Com o enunciado atualizado, acrescentámos o TD3 e o PPO, com os hiperparâmetros comuns iguais aos do SAC e sem afinação (secção 13). O SAC continua a ser a referência: foi o único afinado, e a avaliação cruzada e a extensão (secções 10 e 11) só existem para ele.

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
- **Estatística:** média e intervalo de confiança a 95 % com a distribuição t de Student (`experiments/analyse.py`). Para comparar cada variante com a baseline usamos o teste t de Welch, que não assume variâncias iguais (as variantes têm dispersões muito diferentes entre seeds). Como cada métrica é testada contra a baseline uma vez por variante, aplicamos a correção de Bonferroni: com 3 variantes, uma diferença só conta como significativa se p < 0,05 / 3 ≈ 0,017.
- **Avaliação cruzada:** os modelos finais avaliados também no ambiente de outra variante, para medir a robustez (secção 10).

## 7. Custo computacional

Medido neste portátil (6 núcleos físicos e 12 lógicos, RTX 2060):

- O SAC no Hopper faz cerca de 64 passos/s com 1 thread e 75 com 4. Como mais threads quase não aceleram, cada treino corre com 1 thread e correm 6 em paralelo (`experiments/run_experiments.py`). Em paralelo, cada treino desce para cerca de 41 passos/s, mas o total (cerca de 250 passos/s) é mais de 3 vezes o de um treino sozinho com 4 threads.
- Não usamos a GPU. Com redes pequenas e lotes de 256 exemplos, o tempo vai sobretudo para a simulação e para passar dados entre CPU e GPU. Correr 6 treinos em CPU em paralelo rende mais do que 1 na GPU. Esta escolha não foi medida; parte do que é habitual com redes pequenas.
- Um treino de 300 mil passos demora entre 2 e 3 horas (a rede [400, 300] é a mais lenta; a [64, 64] a mais rápida). A afinação e as variantes preliminares (33 treinos) levaram cerca de 14 horas, sem contar uma pausa de uma hora com o portátil suspenso. Para os treinos finais (4 variantes × 5 seeds × 1 milhão de passos) prevíamos perto de 25 horas; levaram 32 (1905 minutos, de 5 a 6 de dezembro), com cerca de 8 horas por treino nos dois primeiros grupos de 6 e 9,5 horas no terceiro. Os 2 últimos treinos correram sozinhos e mais depressa.
- Experimentámos ver o agente numa janela durante os treinos finais: cada treino gravava o modelo em `latest.zip` a cada avaliação e um processo à parte mostrava-o. A janela ocupava quase um núcleo e cada treino descia de 34 para 28 passos/s (medido sem contar as avaliações), por isso retirámos essa opção. Os treinos de `runs/final/` foram lançados com essa versão e têm um `latest.zip`, que não afeta os resultados. Para ver um agente, usamos o `hopper_rl.watch` com o modelo final.
- Avaliar sem treinar é barato: a avaliação cruzada (15 modelos × 2 ambientes × 20 episódios) levou 2,5 minutos com 5 processos, e os vídeos cerca de 4 minutos. Os 5 treinos da extensão (secção 11) correram 5 em paralelo, de 8 para 9 de dezembro, e levaram entre 471 e 480 minutos cada (cerca de 35 passos/s), quase o mesmo que os treinos finais.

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

## 9. Resultados finais

SAC com a configuração base, 1 milhão de passos e 5 seeds por variante. Como na secção 8,
cada valor é a média das 3 últimas avaliações de cada treino, com IC a 95 %. Fonte:
`results/final/summary.md`, `results/final/welch.md` e as curvas em `results/final/`. A
energia por metro e a velocidade foram calculadas a partir dos mesmos `eval.csv` (média ±
desvio padrão entre seeds).

| Variante | `original_return` | Distância (m) | Quedas | Energia por episódio | Energia por metro | Velocidade (m/s) |
|---|---|---|---|---|---|---|
| `original` | 3286 ± 240 | 18,6 ± 1,7 | 11 % | 797 ± 103 | 43 ± 3 | 2,42 ± 0,13 |
| `energy_penalty` | 3079 ± 726 | 17,6 ± 4,1 | 20 % | 580 ± 148 | 33 ± 3 | 2,52 ± 0,08 |
| `weak_knee` | 3111 ± 371 | 17,4 ± 2,0 | 15 % | 597 ± 141 | 34 ± 4 | 2,32 ± 0,04 |
| `no_velocities` | 275 ± 48 | 1,2 ± 0,3 | 100 % | 201 ± 18 | 179 ± 37 | 1,07 ± 0,23 |

Valores p do teste de Welch de cada variante contra o `original` (a negrito, os
significativos com a correção de Bonferroni, p < 0,017):

| Variante | `original_return` | Distância | Quedas | Energia |
|---|---|---|---|---|
| `energy_penalty` | 0,49 | 0,56 | 0,57 | **0,012** |
| `weak_knee` | 0,31 | 0,23 | 0,71 | **0,014** |
| `no_velocities` | **< 0,001** | **< 0,001** | **< 0,001** | **< 0,001** |

Leitura:

- **`energy_penalty`.** Não encontramos diferença significativa no desempenho (`original_return`, distância e quedas), mas o agente gasta menos 27 % de energia por episódio (p = 0,012) e cerca de 23 % por metro, à mesma velocidade. Confirma-se a hipótese de um andar mais económico, mas não a de que este custaria velocidade. As quedas frequentes dos treinos de 300 mil passos (67 %) quase desaparecem com 1 milhão (20 %); eram um atraso na aprendizagem, e não um limite da variante. Fica uma diferença: é a variante mais irregular entre seeds (a seed 2 cai em 70 % dos episódios), e o seu IC do `original_return` é três vezes mais largo do que o do original.
- **`weak_knee`.** Também sem diferença significativa no desempenho: com metade da força no joelho o agente acaba por andar quase como no original. Pelas curvas, aprende mais devagar e só se aproxima do original na parte final do treino. A energia mais baixa (p = 0,014) não deve ser lida como um andar mais económico. A energia é medida sobre o binário aplicado (`data.ctrl`), e o wrapper reduz a metade o binário do joelho antes de este chegar ao `ctrl`. Parte da descida, talvez toda, vem só da forma como medimos. Não registámos a energia por motor, por isso não conseguimos separar os dois efeitos.
- **`no_velocities`.** Confirma-se a hipótese: nenhuma das 5 seeds aprende a andar, e as diferenças são significativas em todas as métricas. A energia é a mais baixa por episódio só porque os episódios são curtos (cai ao fim de 110 a 140 passos); por metro é a mais alta. Juntar as últimas 4 observações resolve só parte do problema (secção 11).
- **Não significativo não quer dizer igual.** Com 5 seeds e a correção de Bonferroni, o teste só deteta diferenças grandes. Uma diferença de cerca de 200 no `original_return` (5 a 6 %), como a que vemos entre o original e as duas primeiras variantes, precisaria de mais seeds para ser confirmada ou excluída.

## 10. Avaliação cruzada

Os resultados da secção 9 medem cada agente no ambiente onde foi treinado. Aqui trocamos o
ambiente: o agente treinado no original anda com o joelho fraco, e o treinado com o joelho
fraco anda com o joelho normal. Isto mede a robustez de cada política a uma mudança que não
viu no treino (`experiments/cross_evaluate.py`).

- **Agentes:** o `model.zip` final (1 milhão de passos) das 5 seeds do `original`, da `energy_penalty` e da `weak_knee`.
- **Ambientes:** o `original` e a `weak_knee`. A `energy_penalty` só muda a recompensa, por isso avaliar nela dá exatamente os mesmos episódios que no original. A `no_velocities` fica de fora, porque a observação tem 5 valores e os outros modelos esperam 11.
- **Episódios:** 20 por modelo e ambiente, com as seeds de avaliação 10000 a 10019. O valor de cada seed é a média dos 20 episódios, e entre seeds usamos média e IC a 95 %, como antes.
- **Testes, fixados antes de ver os resultados:** em cada ambiente, comparamos cada agente com o que foi treinado nesse ambiente (Welch, com Bonferroni para as 2 comparações de cada ambiente, p < 0,025). A energia fica de fora da leitura, porque na `weak_knee` é medida depois de o wrapper reduzir o binário do joelho (secção 9).

Fonte: `results/cross/summary.md` e `results/cross/welch.md`; os valores por seed estão em
`results/cross/episodes.csv`.

| Agente treinado em | No original: `original_return` | Distância (m) | Quedas | Com joelho fraco: `original_return` | Distância (m) | Quedas |
|---|---|---|---|---|---|---|
| `original` | 3171 ± 493 | 18,0 ± 2,9 | 22 % | 2263 ± 855 | 12,8 ± 4,5 | 65 % |
| `energy_penalty` | 3253 ± 400 | 18,6 ± 2,3 | 16 % | 2094 ± 1251 | 11,9 ± 7,0 | 68 % |
| `weak_knee` | 2607 ± 958 | 14,6 ± 5,2 | 39 % | 2913 ± 1011 | 16,3 ± 5,5 | 22 % |

Nenhuma das 4 comparações é significativa (p entre 0,20 e 0,73 no `original_return`).
Com 5 seeds e uma dispersão tão grande entre elas (no mesmo ambiente, há seeds que caem em
todos os episódios e outras que nunca caem), os intervalos são largos. O que se segue são
tendências, não conclusões.

- **O agente do original com o joelho fraco** desce em média de 3171 para 2263 no `original_return` (−29 %), e as quedas passam de 22 % para 65 %. Em 4 das 5 seeds piora claramente, e 3 delas caem em 90 % ou mais dos episódios. A seed 4 é a exceção: anda igual nos dois ambientes (3244 e 3229) e nunca cai. O agente não se adapta a meio do episódio: continua a pedir os mesmos binários e, com metade da força no joelho, acaba por perder o equilíbrio (vídeo `original_in_weak_knee.gif`, secção 12).
- **O agente da `energy_penalty`** comporta-se como o do original nos dois ambientes. O andar mais económico não o torna mais nem menos robusto à avaria.
- **O agente da `weak_knee` com o joelho normal** também não fica igual: 3 seeds andam como com o joelho fraco (a seed 3 cai em todos os episódios nos dois ambientes), mas as seeds 4 e 5 passam a cair em 45 % dos episódios. A política fica afinada para a dinâmica em que treinou, mesmo quando a outra é mais fácil.
- **Diferença para a secção 9.** O agente do original no próprio ambiente tem aqui 3171 ± 493 e 22 % de quedas, contra 3286 ± 240 e 11 % na secção 9. O método é diferente: aqui é um só modelo (o final) e 20 episódios; na secção 9 é a média das 3 últimas avaliações do treino. Num treino, a política do SAC ainda muda entre avaliações, e o modelo final pode apanhar um momento pior. A seed 3 do original é o caso extremo: o modelo final cai em 95 % dos episódios, contra 37 % na média das 3 últimas avaliações.

## 11. Extensão: a `no_velocities` com as últimas observações

A `no_velocities` falhou porque a política não tem memória (secção 9). A extensão testa
essa explicação: o ambiente é o mesmo, mas a política passa a receber as últimas 4
observações juntas, com o wrapper `FrameStackObservation` do Gymnasium. A entrada da rede
passa de 5 para 20 valores (4 × 5 posições). Chamamos a esta configuração
`no_velocities_stack`. Nos termos das aulas, o agente passa a ter um estado interno construído
a partir do histórico de perceções: é o "agent state" do ISIA_8 e, de forma rudimentar, o
agente reativo baseado em modelo do ISIA_2.

Não é uma quarta alteração ao ambiente, mas uma forma de o agente lidar com a `no_velocities`.
Por isso fica num grupo à parte (`runs/extension/`), e os testes da secção 9, com a correção
de Bonferroni para 3 variantes, não mudam.

- **Porquê 4 observações.** Com 2 já seria possível estimar a velocidade pela diferença entre posições, porque entre observações passam sempre 0,008 s. Usamos 4, o valor com que Mnih et al. (2015) deram ao DQN a perceção do movimento nos jogos da Atari; também permite estimar a aceleração. Não afinámos este valor.
- **Início do episódio.** No `reset`, a primeira observação é repetida 4 vezes (`padding_type="reset"`, o valor por omissão). Isso corresponde a velocidade nula, o que é próximo da realidade, porque o Hopper começa quase parado.
- **Treino:** a configuração base (`configs/sac.toml`), 1 milhão de passos e 5 seeds, como nos treinos finais, sem nova afinação.
- **Hipótese:** recupera grande parte do desempenho, porque as velocidades podem ser estimadas pelas diferenças entre posições. Talvez não todo, porque a rede tem de aprender a fazer essas diferenças.
- **Testes, fixados antes de ver os resultados:** Welch da `no_velocities_stack` contra a `no_velocities` (recupera alguma coisa?) e contra o `original` (recupera tudo?), com Bonferroni para as 2 comparações (p < 0,025), nas mesmas métricas da secção 9. A análise é `python experiments/analyse.py extension --add final/original final/no_velocities --baseline no_velocities_stack`.

### Resultados

Como na secção 9, cada valor é a média das 3 últimas avaliações de cada treino, com IC a
95 %. As linhas do `original` e da `no_velocities` são as da secção 9. Fonte:
`results/extension/summary.md`, `results/extension/welch.md` e as curvas em
`results/extension/`. A energia por metro, a velocidade e os passos por episódio foram
calculados a partir dos mesmos `eval.csv` (média ± desvio padrão entre seeds, só média nos
passos).

| Configuração | `original_return` | Distância (m) | Quedas | Energia por episódio | Energia por metro | Velocidade (m/s) | Passos por episódio |
|---|---|---|---|---|---|---|---|
| `original` | 3286 ± 240 | 18,6 ± 1,7 | 11 % | 797 ± 103 | 43 ± 3 | 2,42 ± 0,13 | 963 |
| `no_velocities_stack` | 1021 ± 96 | 5,6 ± 0,6 | 100 % | 415 ± 63 | 74 ± 4 | 2,19 ± 0,11 | 321 |
| `no_velocities` | 275 ± 48 | 1,2 ± 0,3 | 100 % | 201 ± 18 | 179 ± 37 | 1,07 ± 0,23 | 131 |

Valores p do teste de Welch da `no_velocities_stack` contra cada uma das outras (a negrito,
os significativos com a correção de Bonferroni, p < 0,025):

| Contra | `original_return` | Distância | Quedas | Energia |
|---|---|---|---|---|
| `no_velocities` | **< 0,001** | **< 0,001** | sem teste (100 % nas duas) | **< 0,001** |
| `original` | **< 0,001** | **< 0,001** | **< 0,001** | **< 0,001** |

Leitura:

- **Recupera alguma coisa.** Com as últimas 4 observações, o `original_return` passa de 275 para 1021 (3,7 vezes), a distância de 1,2 para 5,6 m e o episódio dura 321 passos em vez de 131. A velocidade sobe de 1,07 para 2,19 m/s, perto dos 2,42 do original. As 5 seeds ficam entre 906 e 1092, todas acima da melhor seed da `no_velocities` (317). Juntar posições sucessivas dá à política informação suficiente para avançar depressa, o que apoia, em parte, a explicação da secção 9: à política faltava memória.
- **Não recupera tudo, nem grande parte.** Fica com 31 % do `original_return` do original e 30 % da distância, e cai em todos os episódios das últimas avaliações, nas 5 seeds. A hipótese só se confirma em parte: esperávamos recuperar grande parte do desempenho e recuperámos menos de um terço. No vídeo (`no_velocities_stack_in_no_velocities_stack.gif`, secção 12), o robô salta para a frente a boa velocidade, mas inclina-se e baixa o tronco a cada salto até sair da zona saudável (tronco abaixo de 0,7 m).
- **Porque não chega mais longe.** Não testámos, por isso ficam só hipóteses. A curva ainda sobe devagar no fim do treino (média entre seeds de cerca de 800 aos 500 mil passos e 1100 no último ponto), e a da `no_velocities` estabiliza a partir dos 200 mil passos; com mais passos é provável que melhore um pouco mais. Os hiperparâmetros foram afinados para a observação com velocidades, e a rede tem de aprender sozinha a estimar velocidades a partir das diferenças entre posições.
- **Um mínimo local comum.** No início do treino, algumas seeds das duas configurações sem velocidades passam por avaliações em que ficam paradas de pé os 1000 passos (cerca de 1000 de `original_return`, 0 m percorridos), só com o bónus de estar de pé. Nas duas, o agente sai desse comportamento e passa a avançar e a cair.

## 12. Vídeos

`experiments/record_videos.py` grava em GIF um episódio de cada agente final, para a
apresentação. Para não escolhermos o melhor treino, cada vídeo usa o modelo da seed mediana:
avaliamos o modelo final de cada seed em 10 episódios no ambiente do vídeo e ficamos com o
de `original_return` mediano. O episódio gravado é sempre o primeiro da avaliação (seed 10000).
Os GIF estão em `results/videos/`, a 25 imagens por segundo e em tempo real.

| Vídeo | Modelo | O que acontece no episódio |
|---|---|---|
| `original_in_original.gif` | `final/original/s4` | 18,0 m em 1000 passos, sem cair |
| `energy_penalty_in_energy_penalty.gif` | `final/energy_penalty/s3` | 19,4 m em 1000 passos, sem cair |
| `weak_knee_in_weak_knee.gif` | `final/weak_knee/s2` | 18,4 m em 1000 passos, sem cair |
| `no_velocities_in_no_velocities.gif` | `final/no_velocities/s5` | 1,3 m e cai ao fim de 131 passos |
| `original_in_weak_knee.gif` | `final/original/s2` | 16,5 m e cai ao fim de 799 passos |
| `no_velocities_stack_in_no_velocities_stack.gif` | `extension/no_velocities_stack/s3` | 5,1 m e cai ao fim de 300 passos |
| `td3_original_in_original.gif` | `td3/original/s1` | 17,5 m em 1000 passos, sem cair |
| `ppo_original_in_original.gif` | `ppo/original/s3` | 7,7 m e cai ao fim de 353 passos, quando o tronco desce abaixo dos 0,7 m |

Os dois últimos são do TD3 e do PPO (secção 13), só no original, com a seed mediana entre 3.
Foram gravados a 13/12, com o mesmo script; os GIF do SAC, gravados de novo na mesma
execução, ficaram iguais aos anteriores byte a byte. No vídeo do PPO, o robô avança com a perna
muito dobrada e acaba por baixar o tronco até sair da zona saudável.

Os GIF usam a câmara `track` do `hopper.xml`, que segue o centro de massa. A câmara por
omissão do Gymnasium 1.4 em `rgb_array` fica parada, e o Hopper saía do enquadramento.

## 13. Três algoritmos: SAC, TD3 e PPO

O enunciado foi atualizado depois de termos feito o trabalho das secções anteriores, que usa
um só algoritmo. Passou a pedir três algoritmos do SB3, de preferência de famílias diferentes,
e que a análise discuta a eficácia de cada um e a sua adequação ao ambiente. Acrescentámos o
TD3 e o PPO sem voltar a treinar o SAC, por isso os resultados das secções 8 a 12 continuam
válidos. As decisões, as hipóteses e os testes desta secção foram escritos a 12/12, antes de
vermos qualquer resultado do TD3 ou do PPO.

### Algoritmos

| Algoritmo | Ramo na taxonomia da OpenAI (Achiam, 2018) | Política | Dados | Porquê |
|---|---|---|---|---|
| SAC | entre a otimização da política e o Q-learning | estocástica, com entropia máxima | off-policy | já treinado e afinado (secções 4 e 5) |
| TD3 | o mesmo do SAC | determinística, com ruído gaussiano para explorar | off-policy | sucessor do DDPG, que corrige a sobrestimação dos valores Q (Fujimoto et al., 2018); ao lado do SAC, isola o efeito de uma política estocástica contra uma determinística |
| PPO | otimização da política | estocástica | on-policy | outro ramo (Schulman et al., 2017); como não reaproveita a experiência, mede quanto custa não ter replay buffer |

O SAC e o TD3 ficam no mesmo ramo da taxonomia. Com ações contínuas, os algoritmos do SB3 base
só cobrem dois ramos: o A2C e o PPO na otimização da política, e o DDPG, o TD3 e o SAC entre
esta e o Q-learning. Três algoritmos obrigam, por isso, a repetir um ramo, a não ser que as
ações sejam discretizadas para o DQN. Dentro do ramo repetido, a escolha do TD3 justifica-se
pelas diferenças entre política estocástica e determinística e entre as formas de explorar.

Na classificação das aulas (value-based, policy-based e actor-critic; ISIA_8), os três são
actor-critic: aprendem uma política (o ator) e uma função de valor (o crítico). O que os separa
é a forma de usar a experiência. O PPO é on-policy, como o SARSA, e só aprende com dados
recolhidos pela política atual. O SAC e o TD3 são off-policy, como o Q-learning, e usam o replay
buffer e as redes alvo que as aulas apresentaram com o DQN.

Descartámos:

- **DQN** (Q-learning puro): exige ações discretas. Discretizar os 3 motores com um wrapper (por exemplo 3 níveis por motor, 27 ações) seria possível, mas afastava a comparação do Hopper original e não cabia no prazo. Fica para trabalho futuro.
- **DDPG**: o TD3 é a sua versão corrigida, e ter os dois não acrescenta um ramo.
- **A2C**: o mesmo ramo do PPO e, em geral, pior no MuJoCo.

No código, `src/hopper_rl/algos.py` cria o modelo a partir do ficheiro de configuração (chave
`algo`) e carrega um modelo treinado com a classe certa, lida do `config.json` do treino. O
resto (treino, avaliação e análise) é igual para os três.

### Hiperparâmetros

**Regra:** os hiperparâmetros que os três partilham (learning rate 3e-4, γ = 0,99 e rede
[256, 256]) ficam iguais aos do SAC; os que são só de cada algoritmo ficam com os valores do
respetivo artigo, que são os valores por omissão do SB3. Não houve afinação nova: não havia tempo
(a afinação do SAC levou 21 treinos), e igualar o que é comum deixa o algoritmo como única
diferença. Como a afinação do SAC manteve os valores por omissão, na prática os três usam os
valores por omissão ou do artigo, com o que é comum igualado. Mesmo assim, o SAC foi o único
afinado (secção 15). O registo está em [hiperparametros.md](hiperparametros.md).

- **TD3** (`configs/td3.toml`). Iguais ao SAC: o learning rate (o SB3 usa 1e-3), `learning_starts` = 10000 (o SB3 usa 100), a rede (o SB3 usa [400, 300], que na afinação do SAC não foi melhor), o replay buffer de 1 milhão, os lotes de 256, `tau`, `train_freq` e `gradient_steps`. Do artigo: a política e as redes alvo só são atualizadas a cada 2 atualizações dos críticos, e a ação alvo leva ruído de desvio padrão 0,2, limitado a 0,5. Para explorar, as ações do treino levam ruído gaussiano de desvio padrão 0,1, como no artigo; o SB3 não põe ruído por omissão.
- **PPO** (`configs/ppo.toml`). Iguais ao SAC: o learning rate, γ e a rede, que no PPO é a mesma para a política e para o crítico (o SB3 usa [64, 64]). Do artigo, para o MuJoCo: rollouts de 2048 passos, 10 épocas por rollout com minibatches de 64, λ = 0,95 no GAE, `clip_range` = 0,2 e sem bónus de entropia. A ativação também fica a do artigo e do SB3 (tanh), enquanto o SAC e o TD3 usam ReLU.
- **Sem `VecNormalize` no PPO.** Normalizar as observações e as recompensas costuma ajudar o PPO no MuJoCo, mas o ambiente tem de ser igual nos três algoritmos, e a avaliação passaria a depender das estatísticas de normalização.

### Orçamento

1 milhão de passos e 3 seeds por variante, para o TD3 e para o PPO: 24 treinos novos, em
`runs/td3/` e `runs/ppo/`. O SAC já tem 1 milhão de passos com 5 seeds em `runs/final/`. As
comparações entre algoritmos usam as seeds comuns aos três (1 a 3).

- **Porquê 1 milhão e não 300 mil passos.** Os nossos resultados mostram que 300 mil passos enganam: com o SAC, a `energy_penalty` e a `weak_knee` pareciam muito piores do que o original aos 300 mil passos (cerca de dois terços de quedas) e ficaram perto dele aos 1 milhão (secções 8 e 9). Comparar algoritmos só aos 300 mil passos mediria sobretudo a velocidade de aprendizagem, e não o efeito das alterações. Com 1 milhão, os três ficam comparáveis com os resultados principais do SAC, e é também o orçamento do artigo do PPO para o MuJoCo.
- **Porquê 3 seeds e não 5.** Com 5, o TD3 levaria cerca de 20 horas (estimativa), o que não cabia no prazo.
- **Seeds 4 e 5 do TD3 e do PPO (decisão de 13/12).** O prazo de entrega é 14/12 às 23:59, o que deixa uma noite para os 16 treinos em falta (8 do TD3 e 8 do PPO), com os mesmos ficheiros de configuração e o mesmo comando (`--seeds 4 5`). Assim, os três algoritmos ficam com as 5 seeds do SAC. Decidimos isto depois de ver os resultados com 3 seeds (mais abaixo), e por isso fixamos já a regra, antes de ver os novos: os resultados com 5 seeds substituem os de 3 em todas as tabelas e slides, sejam quais forem; os testes e os limiares não mudam (Bonferroni para 3 comparações dentro de cada algoritmo e para 2 entre algoritmos); as comparações entre algoritmos passam a usar as seeds 1 a 5. Os resultados com 3 seeds ficam no histórico do git (commit `82c3fec`). Se os treinos do TD3 não acabarem até às 14h de 14/12, entregamos os resultados com 3 seeds e esta nota passa para as limitações.
- **Um treino de 1 milhão de passos inclui o de 300 mil.** Nenhum hiperparâmetro dos três depende do total de passos (o learning rate e o `clip_range` são constantes), por isso, com a mesma seed, um treino mais longo é igual a um mais curto até onde este chega. Verificámos: no SAC, os `eval.csv` de `runs/final` são iguais aos de `runs/variants` até aos 300 mil passos, nas 4 variantes e nas seeds 1 a 3; no TD3 e no PPO, dois treinos de teste com a mesma seed, de 20 mil e de 30 mil passos, dão o mesmo `eval.csv` até aos 20 mil. Assim, a comparação aos 300 mil passos (eficiência de amostras) sai dos mesmos treinos, e, se os treinos não acabarem a tempo, podemos comparar no maior número de passos a que todos chegaram.
- **Velocidade**, medida com `experiments/benchmark.py` (`results/algos/speed.csv`): SAC 71 passos/s, TD3 114 e PPO 835 (12/12; um treino sozinho, com 1 thread, sem avaliações, no Hopper original). Por passo, o PPO é cerca de 12 vezes mais rápido do que o SAC, e o TD3 cerca de 1,6 vezes. Com 6 treinos em paralelo e as avaliações, um treino de 1 milhão de passos do SAC levou cerca de 8 horas (secção 7); na mesma proporção, esperamos cerca de 5 horas para o TD3 e 1 hora para o PPO (estimativa). A adequação de cada algoritmo deve ter em conta os dois eixos: desempenho por passo e por hora de computador.

Dois pormenores do PPO, que não precisaram de código novo:

- O `PeriodicEval` (secção 6) funciona igual, porque há um só ambiente de treino e o contador de passos sobe de 1 em 1 durante a recolha dos rollouts. Uma avaliação a meio de um rollout usa outro ambiente e não mexe no rollout buffer.
- O PPO só pára no fim de um rollout, aos 1 001 472 passos (489 rollouts de 2048), mas a avaliação dos 1 000 000 existe. As 3 últimas avaliações, que dão o valor final, são as mesmas que nos outros algoritmos (980, 990 e 1000 mil passos).

### Hipóteses e testes

Fixados antes de ver os resultados:

- **H1, eficiência de amostras:** no original, aos 300 mil passos, o SAC e o TD3 ficam acima do PPO, porque reaproveitam a experiência guardada. Aos 1 milhão a diferença diminui, mas o PPO continua abaixo.
- **H2, `no_velocities`:** falha com os três algoritmos, porque nenhum tem memória. A falta das velocidades é um problema da observação, e não do algoritmo.
- **H3, `energy_penalty` e `weak_knee`:** o efeito vai no mesmo sentido nos três (atraso na aprendizagem e, na `energy_penalty`, menos energia gasta). Como o PPO aprende mais devagar, esperamos que com ele o atraso ainda pese aos 1 milhão de passos, enquanto com o SAC já quase desapareceu.
- **TD3 contra SAC:** esperamos um comportamento parecido, sem hipótese sobre o sentido da diferença.

Testes, todos aos 1 milhão de passos; os valores aos 300 mil passos são só descritivos, para a H1:

- **Dentro de cada algoritmo:** Welch de cada variante contra o original, com Bonferroni para 3 comparações (p < 0,017), nas métricas da secção 9 (`python experiments/analyse.py td3` e `ppo`).
- **Entre algoritmos, em cada variante:** Welch do TD3 e do PPO contra o SAC, no `original_return` e nas seeds 1 a 3, com Bonferroni para 2 comparações (p < 0,025). O SAC é a referência por ser o único afinado (`python experiments/compare_algorithms.py --until 1000000`).
- **Retenção, descritiva e sem teste:** o `original_return` de cada variante a dividir pelo do original, com o mesmo algoritmo e as mesmas seeds. Responde à pergunta "a alteração afeta os três da mesma forma?".
- Com 3 seeds, só diferenças muito grandes chegam a ser significativas. O SAC tem 5 seeds em `results/final`, e por isso deteta diferenças menores; ao comparar que efeitos são significativos em cada algoritmo, usamos também as seeds 1 a 3 no SAC, ou dizemos que o número de seeds é diferente.

### Resultados

Os 24 treinos acabaram a 12/12, sem ser preciso o corte das 10h: os do PPO entre as 13h05 e
as 14h24 e os do TD3 entre as 14h25 e as 23h44. Com 6 em paralelo, cada treino do PPO levou
entre 34 e 39 minutos e cada um do TD3 entre 4 h e 5 h 10 (o segundo grupo de 6 foi mais
rápido do que o primeiro).

Todos os valores usam as seeds 1 a 3 dos três algoritmos, por isso os do SAC são um pouco
diferentes dos da secção 9, que usa 5 seeds. Como antes, cada valor é a média das 3 últimas
avaliações de cada treino, com IC a 95 %. Fonte: `results/algos/1m/` e `results/algos/300k/`
(`summary.md`, `welch.md`, `retention.md` e `curves_by_variant.png`) e, para os testes dentro
de cada algoritmo, `results/td3/welch.md` e `results/ppo/welch.md`. A energia por metro e a
velocidade foram calculadas a partir dos mesmos `eval.csv` (média ± desvio padrão entre seeds).

Aos 1 milhão de passos, o `original_return` e, entre parênteses, a percentagem de episódios
com queda:

| Variante | SAC | TD3 | PPO |
|---|---|---|---|
| `original` | 3365 ± 559 (14 %) | 2657 ± 1938 (36 %) | 1888 ± 885 (84 %) |
| `energy_penalty` | 2914 ± 1821 (28 %) | 3374 ± 358 (0 %) | 2146 ± 2204 (56 %) |
| `weak_knee` | 2998 ± 895 (20 %) | 3340 ± 151 (0 %) | 1945 ± 3178 (73 %) |
| `no_velocities` | 265 ± 120 (100 %) | 267 ± 117 (100 %) | 809 ± 1129 (100 %) |

Valores p do teste de Welch do TD3 e do PPO contra o SAC, no `original_return` (a negrito,
os significativos com a correção de Bonferroni, p < 0,025):

| Variante | TD3 contra SAC | PPO contra SAC |
|---|---|---|
| `original` | 0,25 | **0,006** |
| `energy_penalty` | 0,39 | 0,31 |
| `weak_knee` | 0,24 | 0,29 |
| `no_velocities` | 0,97 | 0,17 |

Dentro do TD3 e do PPO, nenhuma variante difere significativamente do original, em nenhuma
métrica (p < 0,017). Os valores p mais baixos são os da `no_velocities`: no TD3, 0,033 no
`original_return`, 0,027 na distância e 0,033 na energia; no PPO, 0,034 no `original_return`
e 0,022 na distância.

Retenção (o `original_return` da variante a dividir pelo do original, com o mesmo algoritmo)
aos 1 milhão de passos e, entre parênteses, aos 300 mil:

| Variante | SAC | TD3 | PPO |
|---|---|---|---|
| `energy_penalty` | 0,87 (0,64) | 1,27 (1,33) | 1,14 (0,70) |
| `weak_knee` | 0,89 (0,59) | 1,26 (0,40) | 1,03 (1,65) |
| `no_velocities` | 0,08 (0,08) | 0,10 (0,14) | 0,43 (0,27) |

Aos 300 mil passos, no original, o `original_return` é 3149 ± 737 com o SAC, 1769 ± 1258
com o TD3 e 1546 ± 2670 com o PPO.

Leitura:

- **H1, eficiência de amostras: confirma-se só em parte.** Aos 300 mil passos, no original, o SAC está bem acima do PPO, mas o TD3 fica quase ao mesmo nível do PPO, e a melhor seed do PPO (2787) passa as três do TD3. Aos 1 milhão, o PPO continua abaixo, e é a única diferença significativa entre algoritmos (1888 contra 3365 do SAC, p = 0,006). A diferença para o SAC quase não diminui (de 1602 para 1477), e a diferença para o TD3 aumenta. As curvas mostram uma coisa que a hipótese não previa: até cerca dos 150 mil passos o PPO sobe tão depressa como o SAC, e depois fica perto dos 2000, com grandes oscilações entre avaliações. No fim, anda à mesma velocidade que o SAC (2,55 ± 0,07 contra 2,51 ± 0,04 m/s), mas cai em 84 % dos episódios, em média ao fim de 533 passos (vídeo `ppo_original_in_original.gif`, secção 12). Neste ambiente, o problema do PPO não foi tanto aprender devagar, mas ficar num nível mais baixo e instável.
- **H2, `no_velocities`: confirma-se.** Com os três algoritmos, todas as seeds caem em todos os episódios das últimas avaliações. Dentro do TD3 e do PPO o teste não é significativo, ao contrário do SAC com 5 seeds (secção 9): com 3 seeds e a dispersão do original destes algoritmos, o teste tem pouca potência, mas a falha vê-se em cada treino. Não esperávamos que o PPO chegasse mais longe do que os outros dois: 809 contra 265 do SAC e 267 do TD3 (retenção de 0,43 contra 0,08 e 0,10), com episódios de 332 passos em média, contra cerca de 130, e uma curva que ainda sobe no fim do treino. A diferença para o SAC não é significativa (p = 0,17) e varia muito entre seeds (406, 718 e 1302). A melhor seed fica acima da média da extensão com o SAC (1021, secção 11), sem memória nenhuma. Isto não muda a conclusão, porque nenhum aprende a andar sem cair, mas mostra que o nível a que cada um fica depende do algoritmo: dizer que é só um problema da observação é uma explicação incompleta. Não testámos a razão.
- **H3, `energy_penalty` e `weak_knee`: não se confirma.** Aos 300 mil passos, o efeito não vai no mesmo sentido nos três. Com o SAC, as duas variantes estão atrasadas em relação ao original, como na secção 8; com o TD3, só a `weak_knee` está atrasada (a curva fica perto dos 300 até cerca dos 250 mil passos), e a `energy_penalty` vai à frente do original; com o PPO é ao contrário. Com 3 seeds e IC tão largos, estas diferenças podem ser só variação entre seeds. Aos 1 milhão, nenhum algoritmo mostra diferença significativa entre estas variantes e o original, e o atraso que esperávamos no PPO não aparece (retenções de 1,14 e 1,03). A parte da energia confirma-se nos três, sem teste: na `energy_penalty`, a energia por metro desce de 44 ± 2 para 32 ± 3 com o SAC (−27 %), de 70 ± 3 para 46 ± 2 com o TD3 (−33 %) e de 82 ± 15 para 38 ± 12 com o PPO (−53 %). Na energia por episódio, a descida só é significativa com o SAC e 5 seeds (secção 9).
- **TD3 contra SAC: parecidos aos 1 milhão de passos, com diferenças pelo caminho.** Nenhuma diferença é significativa (p entre 0,24 e 0,97). A média mais baixa do TD3 no original vem de uma seed: as seeds 1 e 2 ficam em 3176 e 3037, perto do SAC, e a seed 3 em 1760, com quedas em 97 % dos episódios das últimas avaliações. Na `energy_penalty` e na `weak_knee`, o TD3 é o mais regular dos três: nenhuma das 6 seeds cai nas últimas avaliações, e os IC são os mais estreitos. Não prevíamos duas diferenças. O TD3 gasta mais energia por metro do que o SAC (70 contra 44 no original, a 2,34 ± 0,22 contra 2,51 ± 0,04 m/s), e não testámos porquê. Também aprende mais devagar no original e na `weak_knee` (aos 300 mil passos, 1769 contra 3149 e 705 contra 1841). No original, o Welch aos 300 mil passos dá p = 0,023, mas, como fixámos antes, os valores aos 300 mil passos são só descritivos.
- **Eficácia e adequação ao ambiente.** Por passo de treino, o SAC é o mais eficaz no original, aos 300 mil e aos 1 milhão de passos, e é também o único afinado (secção 15). O TD3 chega a valores parecidos aos 1 milhão de passos e é mais rápido por passo (114 contra 71 passos/s), mas demorou mais a arrancar no original e na `weak_knee`. O PPO é de longe o mais barato: um treino de 1 milhão de passos levou cerca de 35 minutos, contra 4 a 5 horas do TD3 e 8 a 9,5 do SAC (secção 7, noutros dias). Em contrapartida, fica abaixo e cai na maior parte dos episódios. Se o recurso escasso forem as interações com o ambiente, como num robô real, os dois off-policy são os mais adequados. Se for o tempo de computador num simulador rápido, o PPO podia correr muito mais passos ou seeds no mesmo tempo; não o testámos. O PPO corre sem `VecNormalize`, que costuma ajudá-lo no MuJoCo, por isso parte da diferença pode vir daí.
- **O efeito das alterações depende do algoritmo?** Em parte. Com os três algoritmos, a `no_velocities` impede o agente de andar sem cair, e a `energy_penalty` reduz a energia por metro. Nenhum dos três piora significativamente com a `energy_penalty` ou com a `weak_knee` aos 1 milhão de passos. O que muda de algoritmo para algoritmo é o atraso a meio do treino e o nível a que cada um fica na `no_velocities`, e, com 3 seeds, não conseguimos separar a primeira destas diferenças da variação entre seeds.

## 14. Estado

| Semana | Pedido no enunciado | Estado |
|---|---|---|
| 1 | Escolher o ambiente, identificar e implementar alterações | Feito: 3 variantes implementadas como wrappers e testadas |
| 2 | Algoritmos, agente, afinação de hiperparâmetros documentada | Feito: SAC integrado; afinação com 21 treinos e escolha da base pelo critério fixado antes; comparação preliminar das 4 variantes (12 treinos). TD3 e PPO acrescentados a 12/12, sem afinação (secção 13) |
| 3 | Treino e avaliação com várias seeds, comparação com o original, apresentação | Feito: treinos finais (20 treinos de 1M passos) e testes de Welch (secção 9), avaliação cruzada (secção 10), vídeos (secção 12) e slides (`slides/`). Extensão com 5 treinos de 1M passos (secção 11). Comparação dos três algoritmos, com 24 treinos de 1M passos do TD3 e do PPO (secção 13). Slides refeitos com os três algoritmos, na estrutura do enunciado (10 principais e 10 de reserva) |

## 15. Limitações conhecidas

- A afinação com um hiperparâmetro de cada vez não deteta interações entre eles.
- Os valores dos parâmetros das variantes (0,1 e 50 %) foram escolhidos por raciocínio e não por calibração. Não testámos outros valores, por isso não sabemos a partir de que penalização ou de que força do joelho o desempenho começa a cair.
- Com 3 seeds, os intervalos de confiança da afinação são largos. Servem para ordenar configurações, não para tirar conclusões finais.
- Com 5 seeds por variante, os testes de Welch só detetam diferenças grandes (secção 9). Na avaliação cruzada nenhuma diferença chegou a ser significativa (secção 10).
- A energia é medida sobre o binário aplicado e não por motor, por isso não é comparável entre a `weak_knee` e as outras variantes.
- Os resultados finais usam a média das 3 últimas avaliações e a avaliação cruzada usa o modelo final. Como a política ainda muda no fim do treino, os dois métodos dão valores um pouco diferentes para o mesmo agente (secção 10).
- A extensão usa só 4 observações, 1 milhão de passos e os hiperparâmetros afinados para a observação com velocidades. Não sabemos quanto mais recuperaria com mais observações, mais passos ou uma afinação própria (secção 11).
- Só o SAC foi afinado. O TD3 e o PPO usam os valores dos artigos, com o que é comum igualado ao SAC (secção 13). Parte de uma diferença entre algoritmos pode vir de uma configuração melhor ou pior para este ambiente, e não do algoritmo.
- O TD3 e o PPO têm 3 seeds, contra 5 do SAC; os testes entre algoritmos só detetam diferenças muito grandes. Dentro do TD3 e do PPO nenhuma diferença foi significativa, nem a da `no_velocities`, que se vê em todos os treinos (secção 13).
- O PPO corre sem `VecNormalize`, que costuma ajudá-lo no MuJoCo.
- A avaliação cruzada e a extensão só foram feitas com o SAC. Do TD3 e do PPO há só um vídeo de cada, no original (secção 12).
- Não sabemos porque é que o PPO fica acima dos outros dois na `no_velocities` nem porque é que o TD3 gasta mais energia por metro do que o SAC (secção 13).

## Referências

- Achiam, J. (2018). Spinning Up in Deep Reinforcement Learning. OpenAI. https://spinningup.openai.com
- Fujimoto, S., van Hoof, H. e Meger, D. (2018). Addressing Function Approximation Error in Actor-Critic Methods. ICML.
- Haarnoja, T., Zhou, A., Abbeel, P. e Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. ICML.
- Henderson, P. et al. (2018). Deep Reinforcement Learning that Matters. AAAI.
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature, 518, 529–533.
- Raffin, A. et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. JMLR, 22(268).
- Russell, S. e Norvig, P. (2022). Artificial Intelligence: A Modern Approach (4.ª ed.). Pearson.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. e Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Sutton, R. S. e Barto, A. G. (2018). Reinforcement Learning: An Introduction (2.ª ed.). MIT Press.
- Todorov, E., Erez, T. e Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. IROS.
- Towers, M. et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032.
