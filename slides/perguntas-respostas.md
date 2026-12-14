# Perguntas e respostas para a defesa (Hopper + SAC, TD3 e PPO, ISIA 2026/27)

Preparação para as perguntas sobre o trabalho 2. Os números vêm de `results/` e de
`docs/plano.md`; entre parênteses fica a fonte, para se poder ir confirmar, e o slide de
reserva que ajuda a responder, quando há um.

Divisão por omissão, igual à do guião: **A** (Rodrigo) responde ao ambiente, às alterações,
aos algoritmos e à afinação (secções 1 a 6); **B** (Francisco) aos resultados, à comparação
entre algoritmos, à avaliação cruzada, à extensão e ao código (secções 7 a 14). O outro
completa se for preciso.

Regra geral: dizer o número, dizer de onde vem e, se não foi medido, dizê-lo. "Não medimos
isso" é melhor resposta do que um palpite.

---

## 1. Ambiente

**P: Porque escolheram o Hopper?**
R: O enunciado refere simulações robóticas e o professor aprovou o MuJoCo, desde que trabalhássemos sobre o ambiente do Gymnasium e com wrappers. Entre os robôs MuJoCo, o Hopper é o mais simples (3 motores, contra 6 do Walker2d), por isso cada treino é mais barato e cabem mais seeds. E o ambiente devolve as parcelas da recompensa em `info`, o que nos deixa medir a recompensa original mesmo quando a alteramos (plano.md, secção 2).

**P: O que vê e o que controla o agente?**
R: Controla 3 binários contínuos em [−1, 1], na anca, no joelho e no tornozelo. O simulador descreve o estado com 12 valores (6 posições e 6 velocidades); o agente vê 11: a altura e o ângulo do tronco, os ângulos das 3 articulações e as 6 velocidades. A posição horizontal fica de fora da observação, como no Hopper-v5 por omissão, para a política não depender do sítio onde o robô está (slide 2).

**P: Como é a recompensa original?**
R: Por passo: a velocidade para a frente, mais 1 por estar de pé, menos 0,001 vezes a soma dos binários ao quadrado. Entre passos passam 0,008 s (4 passos de física de 0,002 s).

**P: Quando acaba um episódio? Qual a diferença entre terminated e truncated?**
R: `terminated` quando o Hopper deixa de estar "healthy": o tronco desce abaixo de 0,7 m, inclina mais de 0,2 rad, ou um valor do estado sai de [−100, 100]. `truncated` quando chega aos 1000 passos ainda de pé. É por isso que contamos uma queda como `terminated` (`evaluate.py`).

**P: Como classificam o ambiente, com as propriedades dadas nas aulas?**
R: Totalmente observável, de um só agente, determinístico (o MuJoCo não tem ruído; só a pose inicial é sorteada no `reset`), sequencial, estático (o simulador espera pela ação) e contínuo nos estados e nas ações. O agente não conhece a dinâmica, por isso os três algoritmos são model-free. Na `no_velocities` passa a parcialmente observável (ISIA_2; plano.md, secção 2).

**P: É um MDP? E sem a posição x?**
R: É. A observação tem a propriedade de Markov, porque a posição x, a única parte do estado que fica de fora, não influencia a dinâmica nem a recompensa. Sem as velocidades deixa de ser: na `no_velocities`, o problema é um POMDP (plano.md, secções 2 e 3).

## 2. Alterações

**P: Porque três alterações e não uma?**
R: O enunciado dá três categorias de alteração (recompensa, desafios, espaço de estados). Fizemos uma de cada para comparar o efeito de cada tipo. Cada variante tem uma só alteração, para que a diferença para o original tenha uma só causa.

**P: Porque usaram wrappers e não alteraram o código do Hopper?**
R: Foi a recomendação do professor. Um wrapper mantém a interface do Gymnasium, não obriga a mexer nos ficheiros instalados e deixa o original intacto para a comparação. Cada wrapper herda também de `RecordConstructorArgs`, como os do próprio Gymnasium, e todas as variantes passam no `check_env`.

**P: Como escolheram o peso 0,1 da `energy_penalty`?**
R: Por raciocínio, não por calibração. O custo original (0,001) é tão pequeno que o agente quase o ignora. Com 0,1, a penalização chega a 0,3 por passo com os 3 motores no máximo, uma fração relevante do bónus de 1 por estar de pé, mas que não torna preferível ficar parado. Não testámos outros valores (limitação, plano.md, secção 15).

**P: Porque é que a penalização não leva o agente a ficar parado?**
R: Parado ganha no máximo 1 por passo (o bónus) e, para se equilibrar, ainda gasta algum binário. A andar ganha também a velocidade, cerca de 2,5 m/s, e a penalização do agente treinado fica muito abaixo disso: nos treinos finais do SAC, o `return` da variante (3021) é só 2 % menor do que o `original_return` (3079) (`results/final/summary.csv`).

**P: Porque é que tirar as velocidades é tão grave?**
R: Sem velocidades, duas situações com a mesma pose mas a moverem-se de forma diferente parecem iguais. O agente não sabe se está a cair nem a que velocidade vai. As redes dos três algoritmos não têm memória, por isso não conseguem estimar a velocidade a partir das observações anteriores. O problema passa de MDP a POMDP, e a política é um agente reativo simples (ISIA_2): decide só com a perceção atual, o que só funciona bem quando o ambiente é totalmente observável.

**P: O agente da `weak_knee` sabe que o joelho está fraco?**
R: Não. O espaço de ações é o mesmo e o agente continua a pedir valores em [−1, 1]; o wrapper multiplica o do joelho por 0,5 antes de chegar ao simulador. O agente só o descobre pelas consequências. É a alteração "às ações do agente" que o enunciado pede (slide 5).

**P: A `weak_knee` é mesmo uma alteração às ações? O espaço de ações não muda.**
R: Muda o efeito das ações, não o espaço. Na dinâmica do MDP, p(s′, r | s, a), a `weak_knee` muda a distribuição de s′ para a mesma ação a; a `energy_penalty` muda r e a `no_velocities` muda o que o agente observa (ISIA_8; plano.md, secção 3). Pusemo-la no slide das ações porque é aplicada sobre a ação pedida, com um `ActionWrapper`, antes de chegar ao simulador.

**P: Porque 50 %?**
R: Para ser uma limitação clara sem tornar o salto impossível. Os treinos preliminares confirmaram que o agente consegue avançar com este valor (plano.md, secção 8). Não testámos outros valores.

**P: Como sabem que os wrappers fazem o que dizem?**
R: Há testes em `tests/test_wrappers.py`: a `energy_penalty` subtrai exatamente 0,1 × energia e mantém as parcelas originais em `info`; a `no_velocities` devolve só as 5 primeiras posições; a `weak_knee` reduz só o joelho, com os outros dois motores iguais. E `tests/test_envs.py` passa todas pelo `check_env`.

## 3. Algoritmos

**P: Porquê estes três e não o DQN?**
R: As ações do Hopper são contínuas e o DQN só aceita ações discretas. Discretizar os 3 motores com um wrapper (por exemplo 3 níveis por motor, 27 ações) seria possível, mas afastava a comparação do Hopper original e não cabia no prazo; fica no trabalho futuro. Escolhemos o SAC e o TD3, off-policy, que reaproveitam a experiência num replay buffer, e o PPO, on-policy, que não a reaproveita (plano.md, secção 13).

**P: O SAC e o TD3 contam como famílias diferentes?**
R: Não pela taxonomia da OpenAI (Achiam, 2018): os dois ficam entre a otimização da política e o Q-learning. Mas, com ações contínuas, o SB3 base só cobre dois ramos: o A2C e o PPO de um lado, o DDPG, o TD3 e o SAC do outro. Três algoritmos obrigam a repetir um ramo, a não ser que se discretizem as ações para o DQN. Dentro do ramo repetido, escolhemos o TD3 pela diferença que isola: o SAC tem uma política estocástica com entropia máxima, o TD3 uma política determinística com ruído para explorar. O DDPG não acrescentava nada (o TD3 é a sua versão corrigida) e o A2C é do mesmo ramo do PPO (plano.md, secção 13).

**P: Pela classificação das aulas (value-based, policy-based, actor-critic), de que tipo são?**
R: Os três são actor-critic: aprendem uma política (o ator) e uma função de valor (o crítico). O que os separa é a forma de usar a experiência. O PPO é on-policy, como o SARSA, e só aprende com dados da política atual. O SAC e o TD3 são off-policy, como o Q-learning, e usam o replay buffer e as redes alvo que vimos nas aulas com o DQN (ISIA_8; plano.md, secção 13).

**P: Como exploram os três?**
R: O SAC maximiza a recompensa mais a entropia da política; o coeficiente de entropia, ajustado automaticamente, faz o papel da temperatura da seleção softmax das aulas. O TD3 tem uma política determinística e explora com ruído gaussiano somado à ação, o equivalente contínuo de perturbar a ação gulosa. O PPO explora com a própria política estocástica (uma gaussiana). Na avaliação não há exploração (`deterministic=True`), o que corresponde à política gulosa.

**P: Porque é o SAC o algoritmo principal?**
R: Foi o primeiro que escolhemos, quando o enunciado pedia um só algoritmo. É off-policy e por isso precisa de menos passos de simulação do que o PPO, o que conta num simulador pesado, e ajusta sozinho o coeficiente de entropia (Haarnoja et al., 2018). Por isso é o único afinado e o único com 5 seeds, avaliação cruzada e extensão.

**P: Explicam o SAC numa frase?**
R: É um actor-critic que maximiza a recompensa mais a entropia da política: o ator é uma gaussiana (comprimida por uma tanh para ficar em [−1, 1]) e há dois críticos Q, usa-se o menor dos dois para não sobrestimar os valores, com redes alvo atualizadas devagar (`tau = 0.005`).

**P: E o TD3?**
R: Também tem dois críticos e usa o menor, mas o ator é determinístico: para explorar, somamos às ações do treino ruído gaussiano de desvio padrão 0,1. A política e as redes alvo só são atualizadas a cada 2 atualizações dos críticos, e a ação alvo leva ruído de 0,2, limitado a 0,5, para suavizar a estimativa do valor Q (Fujimoto et al., 2018).

**P: E o PPO?**
R: Recolhe 2048 passos com a política atual, calcula as vantagens com o GAE (λ = 0,95) e faz 10 épocas de atualizações em minibatches de 64, com um objetivo "cortado" que impede a nova política de se afastar muito da que recolheu os dados (`clip_range` = 0,2). Depois deita os dados fora (Schulman et al., 2017).

**P: Na avaliação, a política é estocástica?**
R: Não. Avaliamos com `deterministic=True` nos três: a média da gaussiana no SAC e no PPO, e o ator sem ruído no TD3. No treino, o SAC e o PPO usam a política estocástica e o TD3 o ruído de exploração.

## 4. Hiperparâmetros e afinação

**P: De onde vêm os hiperparâmetros?**
R: No SAC, dos valores por omissão do SB3, que seguem o artigo, com `learning_starts = 10000` como no RL Baselines3 Zoo para o Hopper (`configs/sac.toml`). No TD3 e no PPO, a regra foi: o que partilham com o SAC (learning rate 3e-4, γ = 0,99 e a rede) fica igual ao SAC; o resto fica com os valores do artigo de cada um, que são os do SB3 (`configs/td3.toml`, `configs/ppo.toml`, slide 13).

**P: Como afinaram o SAC?**
R: Um hiperparâmetro de cada vez em relação à base: `learning_rate` (1e-4 e 1e-3), `gamma` (0,98 e 0,995) e `net_arch` ([64, 64] e [400, 300]). São 6 configurações em vez das 27 de uma grelha completa, com 3 seeds e 300 mil passos cada (21 treinos). A contrapartida é não vermos interações entre hiperparâmetros (slide 12).

**P: Qual foi o critério?**
R: Fixado antes de ver os resultados: maior `original_return` médio no fim do treino e, em caso de empate dentro dos intervalos, a base ou a mais simples. Ganhou a base, com 3149 ± 737 e 13 % de quedas (`results/tuning/summary.md`).

**P: Porque não afinaram o TD3 nem o PPO?**
R: Por tempo: o enunciado passou a pedir três algoritmos quando o SAC já estava afinado e treinado, e a afinação do SAC levou 21 treinos. Em vez disso, igualámos ao SAC o que os três partilham, para o algoritmo ser a única diferença, e usámos os valores dos artigos no resto. É uma limitação: parte de uma diferença entre algoritmos pode vir de uma configuração melhor ou pior para este ambiente, e não do algoritmo (plano.md, secção 15).

**P: Porquê a mesma rede nos três?**
R: Para a capacidade da rede não ser mais uma diferença entre algoritmos. Os valores por omissão do SB3 são diferentes ([400, 300] no TD3, [64, 64] no PPO), e na afinação do SAC nenhuma das duas foi melhor do que [256, 256]. No PPO, a política e o crítico têm cada um a sua rede [256, 256]. A ativação fica a de cada artigo (ReLU no SAC e no TD3, tanh no PPO).

**P: O que mudaria com `VecNormalize` no PPO?**
R: O `VecNormalize` normaliza as observações e as recompensas com médias e desvios móveis, e costuma ajudar o PPO no MuJoCo. Não o usámos porque o ambiente tinha de ser igual nos três algoritmos e porque a avaliação passaria a depender das estatísticas de normalização guardadas com o modelo. É provável que o PPO melhorasse, mas não o medimos; é uma das razões para não lermos a diferença do PPO só como um defeito do algoritmo.

**P: Afinaram para cada variante?**
R: Não, de propósito. Afinámos só no original e usámos a mesma configuração em todas as variantes, para não misturar o efeito do ambiente com o efeito da afinação.

**P: Porque é que o `gamma` 0,98 falha?**
R: Cai em todos os episódios, ao fim de cerca de 200 passos. A explicação mais provável é o horizonte efetivo de cerca de 50 passos (1/(1−γ)): o agente dá pouco peso ao bónus de estar de pé que perde ao cair. Não o verificámos diretamente.

**P: Porque é que alguns intervalos da afinação são enormes?**
R: Na `lr_1e-4` e na `net_64_64`, uma das 3 seeds quase não aprendeu (681 e 774). É a variância entre seeds de que falam Henderson et al. (2018), e foi a razão para usarmos 5 seeds nos treinos finais do SAC.

## 5. Avaliação e estatística

**P: Porque não comparam a recompensa de cada variante?**
R: Porque a `energy_penalty` tem outra recompensa. Para todas usamos métricas independentes da variante: o `original_return` (reconstruído de `info`), a distância, a fração de quedas e a energia (slide 11).

**P: Como medem a energia?**
R: Soma, ao longo do episódio, dos binários aplicados ao quadrado (`data.ctrl` do MuJoCo). É uma aproximação: não é energia mecânica em joules.

**P: Como é calculado o valor final de cada treino?**
R: A cada 10 mil passos avaliamos 10 episódios com a política determinística. O valor final é a média das 3 últimas avaliações, para reduzir o ruído de uma avaliação isolada. É igual nos três algoritmos.

**P: Porquê 5 seeds? Como afeta os testes?**
R: Um único treino de deep RL pode enganar (Henderson et al., 2018), e na afinação vimos seeds que não aprenderam; por isso usamos 5 seeds por variante nos três algoritmos, e as comparações entre algoritmos usam as mesmas 5. Com 5 seeds, os testes só detetam diferenças grandes: a `no_velocities` é significativa nos três, a `energy_penalty` e a `weak_knee` não, e entre algoritmos só o PPO no original passa o limiar (p = 0,005). Duas diferenças do PPO para o SAC ficam perto sem o passar (0,050 e 0,060).

**P: As 5 seeds do TD3 e do PPO correram todas ao mesmo tempo?**
R: Não. As seeds 1 a 3 correram a 12/12 e as seeds 4 e 5 a 14/12, com os mesmos ficheiros de configuração e o mesmo comando. Antes de treinarmos as duas últimas, escrevemos que entrariam em todas as tabelas, fossem quais fossem os resultados, e que os testes e os limiares não mudavam (plano.md, secção 13).

**P: Porque a t de Student e o teste de Welch?**
R: Com poucas seeds a distribuição normal subestimaria a incerteza, por isso o IC usa a t (com 4 graus de liberdade para 5 seeds, 2 para 3). O teste de Welch compara médias sem assumir variâncias iguais, e as variantes e os algoritmos têm dispersões muito diferentes entre seeds.

**P: Porquê Bonferroni?**
R: Dentro de cada algoritmo, cada métrica é testada contra o original uma vez por variante (3 comparações): p < 0,05 / 3 ≈ 0,017. Entre algoritmos, em cada variante, o TD3 e o PPO são testados contra o SAC (2 comparações): p < 0,025. Sem correção, a probabilidade de pelo menos um falso positivo seria maior do que 5 %. É conservador.

**P: O que é a retenção?**
R: O `original_return` de uma variante a dividir pelo do original, com o mesmo algoritmo e as mesmas seeds. Responde a "a alteração afeta os três da mesma forma?" sem misturar o nível de cada algoritmo. É descritiva: não lhe aplicámos teste (slide 9).

**P: As seeds de avaliação são as de treino?**
R: Não. As de avaliação começam em 10000, para não coincidirem com as de treino.

## 6. Resultados do SAC

**P: Qual é o resultado principal com o SAC?**
R: Ao fim de 1 milhão de passos, só a `no_velocities` fica claramente pior do que o original: 275 ± 48 contra 3286 ± 240 de `original_return`, com p < 0,001 em todas as métricas. A `energy_penalty` (3079 ± 726) e a `weak_knee` (3111 ± 371) não têm diferença significativa no desempenho (`results/final/`, slide 7).

**P: Então a `energy_penalty` e a `weak_knee` são iguais ao original?**
R: Não podemos dizer isso. Não significativo não quer dizer igual: com 5 seeds e Bonferroni, o teste só deteta diferenças grandes. A diferença de cerca de 200 (5 a 6 %) precisaria de mais seeds para ser confirmada ou excluída. Não fizemos uma análise de potência.

**P: O que mudou com a `energy_penalty`?**
R: A energia: menos 27 % por episódio (p = 0,012) e cerca de 23 % por metro (43 para 33), à mesma velocidade (2,42 e 2,52 m/s). Confirma-se a hipótese do andar económico, mas não a de que custaria velocidade. Não analisámos o andar em detalhe para explicar como poupa.

**P: E a energia mais baixa da `weak_knee`?**
R: Também é significativa (p = 0,014), mas não a lemos como um andar mais económico. A energia é medida no binário aplicado, depois de o wrapper cortar o joelho para metade. Parte da descida, talvez toda, vem da forma como medimos. Não registámos a energia por motor (slide 14).

**P: Os treinos preliminares diziam outra coisa. Porquê?**
R: Aos 300 mil passos, a `energy_penalty` e a `weak_knee` caíam em dois terços dos episódios. Com 1 milhão, caem em 20 % e 15 %. Era atraso na aprendizagem e não um limite das variantes: pelas curvas, a média passa os 2500 aos 300 e 320 mil passos, contra 210 mil no original.

**P: Porque é que a `no_velocities` gasta menos energia por episódio?**
R: Porque os episódios são curtos: cai ao fim de 110 a 140 passos. Por metro é a que mais gasta (cerca de 179, contra 43 no original).

**P: A `energy_penalty` tem um intervalo muito largo. Porquê?**
R: É a variante mais irregular entre seeds: a seed 2 cai em 70 % dos episódios nas 3 últimas avaliações. O IC do `original_return` é três vezes mais largo do que o do original.

## 7. Comparação entre algoritmos

**P: Qual é o resultado principal da comparação?**
R: Com 5 seeds e 1 milhão de passos, no original, o SAC fica com 3286, o TD3 com 2645 e o PPO com 1949. Só o PPO é significativamente diferente do SAC (p = 0,005). Nas variantes, nenhuma diferença entre algoritmos é significativa (`results/algos/1m/`, slide 8).

**P: O TD3 é pior do que o SAC?**
R: Não o conseguimos dizer: nenhuma diferença é significativa (p entre 0,12 e 0,73). A média mais baixa no original vem de duas seeds: as seeds 1, 2 e 5 ficam entre 3037 e 3263, perto do SAC, e as seeds 3 e 4 em 1760 e 1991, com quedas em 97 % e 57 % dos episódios das últimas avaliações. Na `weak_knee`, o TD3 é o mais regular dos três: nenhuma das 5 seeds cai nas últimas avaliações. O que se vê é que arranca mais devagar no original e na `weak_knee` (aos 300 mil passos, 1497 contra 3099 e 814 contra 1747).

**P: Porque fica o PPO atrás?**
R: Esperávamos que ficasse atrás por ser on-policy: usa cada lote de experiência em poucas atualizações e deita-o fora, por isso precisa de mais passos. As curvas mostram outra coisa: até cerca dos 250 mil passos sobe tão depressa como o SAC, e depois fica perto dos 2000, com grandes oscilações entre avaliações. No fim anda pelo menos tão depressa como o SAC (2,59 contra 2,42 m/s), mas cai em 76 % dos episódios, que duram em média 546 passos. O PPO não foi afinado e corre sem `VecNormalize`, por isso parte da diferença pode vir daí. Não testámos qual destas razões pesa mais.

**P: E se contarmos o tempo de relógio?**
R: Aí a ordem inverte-se. Por passo, o PPO é cerca de 12 vezes mais rápido do que o SAC (835 contra 71 passos/s, `results/algos/speed.csv`): um treino de 1 milhão de passos levou 34 a 39 minutos, contra 4 a 5 horas do TD3 e 8 a 9,5 do SAC. Se o recurso escasso forem as interações com o ambiente, como num robô real, os dois off-policy são os mais adequados. Se for o tempo de computador num simulador rápido, o PPO podia correr muito mais passos ou seeds no mesmo tempo; não o testámos (slide 20).

**P: O que mostra a comparação aos 300 mil passos que a de 1 milhão não mostra?**
R: A eficiência de amostras e os atrasos. Aos 300 mil passos, no original, o SAC já está em 3099 e o TD3 e o PPO em 1497 e 1457; aos 1 milhão, o TD3 aproxima-se. E nas variantes, o atraso que cada alteração provoca muda de algoritmo para algoritmo: com o SAC, a `energy_penalty` e a `weak_knee` estão atrasadas; com o TD3, só a `weak_knee`; com o PPO, a `weak_knee` vai à frente do seu original. Aos 1 milhão estes atrasos quase desaparecem. Fixámos antes que os valores aos 300 mil passos são só descritivos (`results/algos/300k/`).

**P: A hipótese da eficiência de amostras confirmou-se?**
R: Só em parte. Aos 300 mil passos o SAC está bem acima do PPO, mas o TD3 fica ao nível do PPO, e a melhor seed do PPO (2787) passa as cinco do TD3. Aos 1 milhão, o PPO continua abaixo, e a diferença para o SAC diminui pouco (de 1642 para 1337).

**P: O efeito das alterações depende do algoritmo?**
R: Em parte. Com os três, a `no_velocities` impede o agente de andar sem cair, e a `energy_penalty` baixa a energia por metro (−23 % no SAC, −32 % no TD3, −41 % no PPO, sem teste). Nenhum dos três fica significativamente pior com a `energy_penalty` ou a `weak_knee` aos 1 milhão de passos. O que muda é o atraso a meio do treino e o nível a que cada um fica na `no_velocities`. Como os valores aos 300 mil passos não foram testados, não conseguimos separar a primeira destas diferenças da variação entre seeds (slide 9).

**P: Porque é que o PPO chega mais longe na `no_velocities`?**
R: Não sabemos; não testámos a razão. Chega a 708, contra 275 do SAC e 254 do TD3, com episódios de 294 passos em média, contra cerca de 130, e a curva ainda sobe no fim. A diferença para o SAC fica no limite, sem ser significativa (p = 0,050), e varia muito entre seeds (de 406 a 1302). Não muda a conclusão, porque nenhum anda sem cair, mas mostra que dizer que a falha é só um problema da observação é uma explicação incompleta.

**P: Porque é que a retenção do TD3 passa de 100 %?**
R: Porque o seu original é baixo por causa de duas seeds (1760 e 1991, que caem em 97 % e 57 % dos episódios). Na `weak_knee` nenhuma seed do TD3 caiu, e na `energy_penalty` só uma, por isso a média fica acima da do seu original (retenção de 1,21 e 1,24). Não quer dizer que a alteração ajude o TD3: nenhuma destas diferenças é significativa.

**P: Porque é que o TD3 gasta mais energia por metro do que o SAC?**
R: Não testámos porquê. No original gasta 68 por metro, contra 43 do SAC, a uma velocidade parecida (2,26 contra 2,42 m/s) (plano.md, secção 13).

## 8. Avaliação cruzada (só com o SAC)

**P: O que é a avaliação cruzada?**
R: Avaliar cada modelo final num ambiente diferente daquele em que treinou, sem voltar a treinar: o agente do original com o joelho fraco e o da `weak_knee` com o joelho normal. Mede a robustez a uma mudança que o agente não viu (`experiments/cross_evaluate.py`, plano.md, secção 10, slide 16).

**P: Porque não a fizeram com o TD3 e o PPO?**
R: Foi feita antes de o enunciado pedir três algoritmos, e o tempo foi para os 40 treinos novos. É uma limitação: a avaliação cruzada, a extensão e quase todos os vídeos são só do SAC.

**P: Porque é que a `energy_penalty` e a `no_velocities` não entram como ambientes?**
R: A `energy_penalty` só muda a recompensa, por isso os episódios seriam exatamente os mesmos do original. A `no_velocities` tem uma observação de 5 valores, e os outros modelos esperam 11.

**P: O que encontraram?**
R: O agente do original com o joelho fraco desce de 3171 para 2263 de `original_return` (−29 %) e as quedas passam de 22 % para 65 %. O da `energy_penalty` faz o mesmo. O da `weak_knee`, com o joelho normal, também piora em 2 das 5 seeds. Mas nenhuma comparação é significativa (p entre 0,20 e 0,73), por isso apresentamo-las como tendências (`results/cross/`).

**P: Porque é que não é significativo, se a queda é tão grande?**
R: Porque a dispersão entre seeds é enorme: no mesmo ambiente há seeds que caem em todos os episódios e outras que nunca caem (seed 4 do original anda igual nos dois ambientes). Com 5 seeds, os intervalos ficam largos (slide 17).

**P: Porque é que o original no próprio ambiente dá 3171 aqui e 3286 nos resultados finais?**
R: O método é diferente. Na avaliação cruzada usamos só o modelo final e 20 episódios; nos resultados finais, a média das 3 últimas avaliações do treino. A política do SAC ainda muda entre avaliações, e o modelo final pode apanhar um momento pior. A seed 3 do original é o caso extremo: o modelo final cai em 95 % dos episódios, contra 37 % na média das 3 últimas avaliações.

**P: Porque é que o agente não se adapta ao joelho fraco?**
R: A política é fixa depois do treino e reage só à observação. Continua a pedir os mesmos binários e, com metade da força no joelho, acaba por perder o equilíbrio. Para um agente que aguente as duas situações, teríamos de treinar com avarias aleatórias (trabalho futuro).

## 9. Extensão (só com o SAC)

**P: O que é a `no_velocities_stack`?**
R: O ambiente da `no_velocities` com o wrapper `FrameStackObservation` do Gymnasium: a política recebe as últimas 4 observações juntas, 20 valores em vez de 5. Testa a explicação de que a `no_velocities` falha por falta de memória (plano.md, secção 11, slide 18).

**P: Isso não é uma segunda alteração na mesma variante?**
R: Não é uma alteração ao ambiente: o robô, a recompensa e o que o simulador expõe são os da `no_velocities`. Muda só a entrada da política. Por isso fica num grupo à parte (`runs/extension/`), e os testes da secção 9 do plano, com Bonferroni para 3 variantes, não mudam.

**P: Porque 4 observações?**
R: Com 2 já seria possível estimar a velocidade pela diferença entre posições (passam 0,008 s entre observações). Usámos 4, o valor com que Mnih et al. (2015) deram ao DQN a perceção do movimento nos jogos da Atari; também dá para estimar a aceleração. Não afinámos o valor.

**P: Que testes fizeram?**
R: Fixados antes dos resultados: Welch contra a `no_velocities` (recupera alguma coisa?) e contra o `original` (recupera tudo?), com Bonferroni para 2 comparações (p < 0,025).

**P: Qual foi o resultado?**
R: Recupera alguma coisa, mas pouco. O `original_return` passa de 275 ± 48 para 1021 ± 96 (3,7 vezes) e a distância de 1,2 para 5,6 m, e a velocidade (2,19 m/s) fica perto da do original (2,42). Mas o agente continua a cair em todos os episódios e fica com 31 % do `original_return` do original. As duas comparações são significativas em todas as métricas (p < 0,001), exceto as quedas contra a `no_velocities`, que são 100 % nas duas e não se podem testar (plano.md, secção 11).

**P: Então a hipótese confirmou-se?**
R: Só em parte. Esperávamos recuperar grande parte do desempenho e recuperámos menos de um terço. Confirma-se que faltava memória à política, porque com as últimas posições já anda depressa; não se confirma que isso chegue para se equilibrar. E o PPO sem memória chegou a 708 em média, e a 1302 na melhor seed (secção 7 destas respostas).

**P: Porque é que continua a cair?**
R: Não testámos. No vídeo, salta para a frente a boa velocidade, mas inclina-se e baixa o tronco a cada salto até sair da zona saudável. Temos duas hipóteses: a curva ainda sobe no fim do treino, por isso com mais passos melhoraria um pouco; e os hiperparâmetros foram afinados para a observação com velocidades, enquanto aqui a rede tem de aprender a estimá-las a partir das diferenças entre posições.

**P: Porque não usaram uma rede recorrente (LSTM)?**
R: A extensão foi feita com o SAC, e o SB3 não tem SAC recorrente. Juntar observações dá uma memória curta sem mudar de algoritmo, e assim a comparação com os outros treinos do SAC continua justa. Agora que o PPO também faz parte do trabalho, o teste mais direto seria o `RecurrentPPO` do `sb3-contrib` (o PPO com uma LSTM, que aparece na tabela de algoritmos do tutorial do SB3 das aulas) contra o nosso PPO na `no_velocities`: o mesmo algoritmo, com e sem memória. Não o fizemos por falta de tempo; fica para trabalho futuro. Em termos das aulas, seria passar de um agente reativo simples para um agente com estado interno (ISIA_2).

## 10. Vídeos

**P: Como escolheram os vídeos?**
R: Para não mostrarmos o melhor treino: em cada caso, o modelo final da seed mediana (avaliámos cada seed em 10 episódios no ambiente do vídeo e ficámos com a do `original_return` mediano), e sempre o primeiro episódio da avaliação, com a seed 10000 (`experiments/record_videos.py`, slide 15).

**P: Há vídeos do TD3 e do PPO?**
R: Só no original. O do TD3 (seed 1) anda 17,5 m em 1000 passos sem cair, direito como o SAC. O do PPO (seed 3) anda 7,7 m com a perna muito dobrada e o episódio acaba aos 353 passos, quando o tronco desce abaixo dos 0,7 m (plano.md, secção 12).

**P: Porquê GIF?**
R: O `imageio`, que já vem com o `gymnasium[mujoco]`, escreve GIF sem precisar do ffmpeg, e o PowerPoint mostra-os animados. São 25 imagens por segundo, em tempo real. No PDF aparecem parados no primeiro fotograma.

## 11. Custo computacional

**P: Quanto tempo levou?**
R: A afinação e as variantes preliminares (33 treinos de 300 mil passos) cerca de 14 horas; os 20 treinos finais do SAC de 1 milhão de passos 32 horas (previstas 25), de 5 a 6 de dezembro. A extensão foram mais 5 treinos de 1 milhão de passos em paralelo, cerca de 8 horas. Os 40 treinos do TD3 e do PPO correram a 12 e a 14 de dezembro; no primeiro lote, com 6 em paralelo, cada treino do PPO levou 34 a 39 minutos e cada um do TD3 entre 4 h e 5 h 10 (plano.md, secções 7 e 13, slide 20).

**P: Porque não usaram a GPU?**
R: Medimos as threads: um treino do SAC faz 64 passos/s com 1 thread e 75 com 4. Com 6 treinos de 1 thread em paralelo chegamos a cerca de 250 passos/s no total. A GPU não a medimos: partimos do que é habitual com redes pequenas e lotes de 256, em que o tempo vai para a simulação e para copiar dados entre CPU e GPU.

## 12. Código e reprodutibilidade

**P: Como se reproduz um resultado?**
R: Cada treino grava em `config.json` a variante, a seed, o algoritmo e os hiperparâmetros. Em CPU, a mesma seed reproduz o mesmo treino: os treinos `variants/original` repetiram as seeds de `tuning/base` e deram exatamente os mesmos números (hiperparametros.md), e os GIF do SAC, gravados de novo a 13/12, ficaram iguais byte a byte. Os comandos estão no `README.md`.

**P: Como está organizado o código?**
R: `wrappers.py` tem as três alterações; `envs.py` junta-as em variantes (`VARIANTS`); `algos.py` cria e carrega o modelo de cada algoritmo a partir da chave `algo` do ficheiro de configuração; `train.py` treina e avalia a cada 10 mil passos; `evaluate.py` calcula as métricas; `watch.py` mostra um agente numa janela. Em `experiments/` estão os treinos em paralelo, a análise estatística, a comparação de algoritmos, a avaliação cruzada, os vídeos e a medição da velocidade.

**P: Como acrescentaram o TD3 e o PPO sem mudar o resto?**
R: Cada algoritmo tem o seu ficheiro em `configs/`, e `algos.py` escolhe a classe do SB3 pela chave `algo`. O treino, a avaliação e a análise são os mesmos para os três. Para o TD3, o `algos.py` cria também o ruído de exploração, porque o TOML não guarda objetos. Um treino de 1 milhão de passos inclui o de 300 mil com a mesma seed, porque nenhum hiperparâmetro depende do total de passos; verificámos isso nos `eval.csv` (plano.md, secção 13).

**P: Porque escreveram uma callback própria em vez do `EvalCallback` do SB3?**
R: O `EvalCallback` só regista a recompensa da variante, que não é comparável entre variantes. A `PeriodicEval` regista todas as métricas de `evaluate.py`. Funciona igual no PPO, porque o contador de passos sobe de 1 em 1 durante a recolha dos rollouts.

**P: Há testes?**
R: Sim, em `tests/`: wrappers, variantes com o `check_env`, determinismo de um episódio, criação e carregamento dos três algoritmos, o teste de Welch e a correção de Bonferroni com dados sintéticos, a comparação entre algoritmos, a avaliação cruzada, a escolha da seed mediana dos vídeos, e um treino curto de cada algoritmo em cada variante (marcado como lento).

## 13. Limitações e o que faríamos diferente

**P: Qual é a principal limitação?**
R: O número de seeds. Com 5 por variante, só as diferenças grandes são significativas: as de 5 a 6 % entre o original e as duas primeiras variantes do SAC ficam por decidir, e duas diferenças do PPO para o SAC (na `no_velocities` e na `weak_knee`) ficam perto do limiar sem o passar.

**P: Outras limitações?**
R: Só o SAC foi afinado, e o PPO corre sem `VecNormalize`; os valores das variantes (0,1 e 50 %) não foram calibrados; a afinação de um hiperparâmetro de cada vez não vê interações; a energia é medida no binário aplicado e não por motor; os resultados finais e a avaliação cruzada usam métodos um pouco diferentes; a extensão não foi afinada; e a avaliação cruzada e a extensão só foram feitas com o SAC (plano.md, secção 15).

**P: Se tivessem mais tempo?**
R: O DQN, com as ações discretizadas por um wrapper; 5 seeds e uma afinação própria para o TD3 e o PPO, e o PPO com `VecNormalize`; variar a força do joelho e o peso da penalização, para ver a partir de onde o desempenho cai; treinar com avarias aleatórias, para um agente robusto aos dois casos; e treinar a extensão mais tempo e com mais observações.
