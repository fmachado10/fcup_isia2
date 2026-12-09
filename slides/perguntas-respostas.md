# Perguntas e respostas para a defesa (Hopper + SAC, ISIA 2026/27)

Preparação para as perguntas sobre o trabalho 2. Os números vêm de `results/` e de
`docs/plano.md`; entre parênteses fica a fonte, para se poder ir confirmar.

Divisão por omissão, igual à do guião: **A** (Rodrigo) responde ao ambiente, às alterações,
ao algoritmo e à afinação (secções 1 a 5); **B** (Francisco) aos resultados, à avaliação
cruzada, à extensão e ao código (secções 6 a 12). O outro completa se for preciso.

Regra geral: dizer o número, dizer de onde vem e, se não foi medido, dizê-lo. "Não medimos
isso" é melhor resposta do que um palpite.

---

## 1. Ambiente

**P: Porque escolheram o Hopper?**
R: O enunciado refere simulações robóticas e o professor aprovou o MuJoCo, desde que trabalhássemos sobre o ambiente do Gymnasium e com wrappers. Entre os robôs MuJoCo, o Hopper é o mais simples (3 motores, contra 6 do Walker2d), por isso cada treino é mais barato e cabem mais seeds. E o ambiente devolve as parcelas da recompensa em `info`, o que nos deixa medir a recompensa original mesmo quando a alteramos (plano.md, secção 2).

**P: O que vê e o que controla o agente?**
R: Controla 3 binários contínuos em [−1, 1], na anca, no joelho e no tornozelo. Vê 11 valores: a altura e o ângulo do tronco, os ângulos das 3 articulações e as 6 velocidades. A posição horizontal fica de fora da observação, como no Hopper-v5 por omissão.

**P: Como é a recompensa original?**
R: Por passo: a velocidade para a frente, mais 1 por estar de pé, menos 0,001 vezes a soma dos binários ao quadrado. Entre passos passam 0,008 s (4 passos de física de 0,002 s).

**P: Quando acaba um episódio? Qual a diferença entre terminated e truncated?**
R: `terminated` quando o Hopper deixa de estar "healthy": o tronco desce abaixo de 0,7 m ou inclina mais de 0,2 rad. `truncated` quando chega aos 1000 passos ainda de pé. É por isso que contamos uma queda como `terminated` (`evaluate.py`).

## 2. Alterações

**P: Porque três alterações e não uma?**
R: O enunciado dá três categorias de alteração (recompensa, desafios, espaço de estados). Fizemos uma de cada para comparar o efeito de cada tipo. Cada variante tem uma só alteração, para que a diferença para o original tenha uma só causa.

**P: Porque usaram wrappers e não alteraram o código do Hopper?**
R: Foi a recomendação do professor. Um wrapper mantém a interface do Gymnasium, não obriga a mexer nos ficheiros instalados e deixa o original intacto para a comparação. Cada wrapper herda também de `RecordConstructorArgs`, como os do próprio Gymnasium, e todas as variantes passam no `check_env`.

**P: Como escolheram o peso 0,1 da `energy_penalty`?**
R: Por raciocínio, não por calibração. O custo original (0,001) é tão pequeno que o agente quase o ignora. Com 0,1, a penalização chega a 0,3 por passo com os 3 motores no máximo, uma fração relevante do bónus de 1 por estar de pé, mas que não torna preferível ficar parado. Não testámos outros valores (limitação, plano.md, secção 14).

**P: Porque é que a penalização não leva o agente a ficar parado?**
R: Parado ganha no máximo 1 por passo (o bónus) e, para se equilibrar, ainda gasta algum binário. A andar ganha também a velocidade, cerca de 2,5 m/s, e a penalização do agente treinado fica muito abaixo disso: nos treinos finais, o `return` da variante (3021) é só 2 % menor do que o `original_return` (3079) (`results/final/summary.csv`).

**P: Porque é que tirar as velocidades é tão grave?**
R: Sem velocidades, duas situações com a mesma pose mas a moverem-se de forma diferente parecem iguais. O agente não sabe se está a cair nem a que velocidade vai. A política e a função Q do SAC são redes sem memória, por isso não conseguem estimar a velocidade a partir das observações anteriores. O problema passa a ser parcialmente observável.

**P: O agente da `weak_knee` sabe que o joelho está fraco?**
R: Não. O espaço de ações é o mesmo e o agente continua a pedir valores em [−1, 1]; o wrapper multiplica o do joelho por 0,5 antes de chegar ao simulador. O agente só o descobre pelas consequências.

**P: Porque 50 %?**
R: Para ser uma limitação clara sem tornar o salto impossível. Os treinos preliminares confirmaram que o agente consegue avançar com este valor (plano.md, secção 8). Não testámos outros valores.

**P: Como sabem que os wrappers fazem o que dizem?**
R: Há testes em `tests/test_wrappers.py`: a `energy_penalty` subtrai exatamente 0,1 × energia e mantém as parcelas originais em `info`; a `no_velocities` devolve só as 5 primeiras posições; a `weak_knee` reduz só o joelho, com os outros dois motores iguais. E `tests/test_envs.py` passa todas pelo `check_env`.

## 3. Algoritmo

**P: Porque o SAC?**
R: As ações são contínuas, o que exclui o DQN. Entre os que restam, o SAC é off-policy e reaproveita a experiência num replay buffer, por isso precisa de menos passos de simulação do que o PPO, o que conta num simulador pesado. E ajusta sozinho o coeficiente de entropia, menos um hiperparâmetro sensível (Haarnoja et al., 2018).

**P: Explicam o SAC numa frase?**
R: É um actor-critic que maximiza a recompensa mais a entropia da política: o ator é uma gaussiana (comprimida por uma tanh para ficar em [−1, 1]) e há dois críticos Q, usa-se o menor dos dois para não sobrestimar os valores, com redes alvo atualizadas devagar (`tau = 0.005`).

**P: Porque não o PPO ou o TD3?**
R: O PPO é on-policy e costuma precisar de muito mais passos. O TD3 seria uma escolha razoável; o DDPG costuma ser menos estável (Fujimoto et al., 2018). Não comparámos algoritmos: quisemos manter o agente fixo para atribuir as diferenças ao ambiente. Repetir com o TD3 e o PPO está no trabalho futuro.

**P: Na avaliação, a política é estocástica?**
R: Não. Avaliamos com `deterministic=True`, ou seja, com a média da gaussiana. No treino o SAC usa a política estocástica.

## 4. Hiperparâmetros

**P: De onde vêm os hiperparâmetros?**
R: Dos valores por omissão do SB3, que seguem o artigo do SAC, com `learning_starts = 10000` como no RL Baselines3 Zoo para o Hopper (`configs/sac.toml`).

**P: Como afinaram?**
R: Um hiperparâmetro de cada vez em relação à base: `learning_rate` (1e-4 e 1e-3), `gamma` (0,98 e 0,995) e `net_arch` ([64, 64] e [400, 300]). São 6 configurações em vez das 27 de uma grelha completa, com 3 seeds e 300 mil passos cada (21 treinos). A contrapartida é não vermos interações entre hiperparâmetros.

**P: Qual foi o critério?**
R: Fixado antes de ver os resultados: maior `original_return` médio no fim do treino e, em caso de empate dentro dos intervalos, a base ou a mais simples. Ganhou a base, com 3149 ± 737 e 13 % de quedas (`results/tuning/summary.md`).

**P: Afinaram para cada variante?**
R: Não, de propósito. Afinámos só no original e usámos a mesma configuração em todas as variantes, para não misturar o efeito do ambiente com o efeito da afinação.

**P: Porque é que o `gamma` 0,98 falha?**
R: Cai em todos os episódios, ao fim de cerca de 200 passos. A explicação mais provável é o horizonte efetivo de cerca de 50 passos (1/(1−γ)): o agente dá pouco peso ao bónus de estar de pé que perde ao cair. Não o verificámos diretamente.

**P: Porque é que alguns intervalos da afinação são enormes?**
R: Na `lr_1e-4` e na `net_64_64`, uma das 3 seeds quase não aprendeu (681 e 774). É a variância entre seeds de que falam Henderson et al. (2018), e foi a razão para usarmos 5 seeds nos treinos finais.

## 5. Avaliação e estatística

**P: Porque não comparam a recompensa de cada variante?**
R: Porque a `energy_penalty` tem outra recompensa. Para todas usamos métricas independentes da variante: o `original_return` (reconstruído de `info`), a distância, a fração de quedas e a energia.

**P: Como medem a energia?**
R: Soma, ao longo do episódio, dos binários aplicados ao quadrado (`data.ctrl` do MuJoCo). É uma aproximação: não é energia mecânica em joules.

**P: Como é calculado o valor final de cada treino?**
R: A cada 10 mil passos avaliamos 10 episódios com a política determinística. O valor final é a média das 3 últimas avaliações, para reduzir o ruído de uma avaliação isolada.

**P: Porque 5 seeds?**
R: Um único treino de deep RL pode enganar (Henderson et al., 2018), e na afinação vimos seeds que não aprenderam. Mais seeds custariam mais horas: os 20 treinos finais já levaram 32 horas.

**P: Porque a t de Student e o teste de Welch?**
R: Com 5 seeds a distribuição normal subestimaria a incerteza, por isso o IC usa a t com 4 graus de liberdade. O teste de Welch compara médias sem assumir variâncias iguais, e as variantes têm dispersões muito diferentes entre seeds.

**P: Porquê Bonferroni?**
R: Cada métrica é testada contra o original uma vez por variante (3 comparações). Sem correção, a probabilidade de pelo menos um falso positivo seria maior do que 5 %. Bonferroni divide o limiar: p < 0,05 / 3 ≈ 0,017. É conservador.

**P: As seeds de avaliação são as de treino?**
R: Não. As de avaliação começam em 10000, para não coincidirem com as de treino.

## 6. Resultados finais

**P: Qual é o resultado principal?**
R: Ao fim de 1 milhão de passos, só a `no_velocities` fica claramente pior do que o original: 275 ± 48 contra 3286 ± 240 de `original_return`, com p < 0,001 em todas as métricas. A `energy_penalty` (3079 ± 726) e a `weak_knee` (3111 ± 371) não têm diferença significativa no desempenho (`results/final/`).

**P: Então a `energy_penalty` e a `weak_knee` são iguais ao original?**
R: Não podemos dizer isso. Não significativo não quer dizer igual: com 5 seeds e Bonferroni, o teste só deteta diferenças grandes. A diferença de cerca de 200 (5 a 6 %) precisaria de mais seeds para ser confirmada ou excluída. Não fizemos uma análise de potência.

**P: O que mudou com a `energy_penalty`?**
R: A energia: menos 27 % por episódio (p = 0,012) e cerca de 23 % por metro (43 para 33), à mesma velocidade (2,42 e 2,52 m/s). Confirma-se a hipótese do andar económico, mas não a de que custaria velocidade. Não analisámos o andar em detalhe para explicar como poupa.

**P: E a energia mais baixa da `weak_knee`?**
R: Também é significativa (p = 0,014), mas não a lemos como um andar mais económico. A energia é medida no binário aplicado, depois de o wrapper cortar o joelho para metade. Parte da descida, talvez toda, vem da forma como medimos. Não registámos a energia por motor.

**P: Os treinos preliminares diziam outra coisa. Porquê?**
R: Aos 300 mil passos, a `energy_penalty` e a `weak_knee` caíam em dois terços dos episódios. Com 1 milhão, caem em 20 % e 15 %. Era atraso na aprendizagem e não um limite das variantes: pelas curvas, a média passa os 2500 aos 300 e 320 mil passos, contra 210 mil no original.

**P: Porque é que a `no_velocities` gasta menos energia por episódio?**
R: Porque os episódios são curtos: cai ao fim de 110 a 140 passos. Por metro é a que mais gasta (cerca de 179, contra 43 no original).

**P: A `energy_penalty` tem um intervalo muito largo. Porquê?**
R: É a variante mais irregular entre seeds: a seed 2 cai em 70 % dos episódios nas 3 últimas avaliações. O IC do `original_return` é três vezes mais largo do que o do original.

## 7. Avaliação cruzada

**P: O que é a avaliação cruzada?**
R: Avaliar cada modelo final num ambiente diferente daquele em que treinou, sem voltar a treinar: o agente do original com o joelho fraco e o da `weak_knee` com o joelho normal. Mede a robustez a uma mudança que o agente não viu (`experiments/cross_evaluate.py`, plano.md, secção 10).

**P: Porque é que a `energy_penalty` e a `no_velocities` não entram como ambientes?**
R: A `energy_penalty` só muda a recompensa, por isso os episódios seriam exatamente os mesmos do original. A `no_velocities` tem uma observação de 5 valores, e os outros modelos esperam 11.

**P: O que encontraram?**
R: O agente do original com o joelho fraco desce de 3171 para 2263 de `original_return` (−29 %) e as quedas passam de 22 % para 65 %. O da `energy_penalty` faz o mesmo. O da `weak_knee`, com o joelho normal, também piora em 2 das 5 seeds. Mas nenhuma comparação é significativa (p entre 0,20 e 0,73), por isso apresentamo-las como tendências (`results/cross/`).

**P: Porque é que não é significativo, se a queda é tão grande?**
R: Porque a dispersão entre seeds é enorme: no mesmo ambiente há seeds que caem em todos os episódios e outras que nunca caem (seed 4 do original anda igual nos dois ambientes). Com 5 seeds, os intervalos ficam largos.

**P: Porque é que o original no próprio ambiente dá 3171 aqui e 3286 nos resultados finais?**
R: O método é diferente. Na avaliação cruzada usamos só o modelo final e 20 episódios; nos resultados finais, a média das 3 últimas avaliações do treino. A política do SAC ainda muda entre avaliações, e o modelo final pode apanhar um momento pior. A seed 3 do original é o caso extremo: o modelo final cai em 95 % dos episódios, contra 37 % na média das 3 últimas avaliações.

**P: Porque é que o agente não se adapta ao joelho fraco?**
R: A política é fixa depois do treino e reage só à observação. Continua a pedir os mesmos binários e, com metade da força no joelho, acaba por perder o equilíbrio. Para um agente que aguente as duas situações, teríamos de treinar com avarias aleatórias (trabalho futuro).

## 8. Extensão

**P: O que é a `no_velocities_stack`?**
R: O ambiente da `no_velocities` com o wrapper `FrameStackObservation` do Gymnasium: a política recebe as últimas 4 observações juntas, 20 valores em vez de 5. Testa a explicação de que a `no_velocities` falha por falta de memória (plano.md, secção 11).

**P: Isso não é uma segunda alteração na mesma variante?**
R: Não é uma alteração ao ambiente: o robô, a recompensa e o que o simulador expõe são os da `no_velocities`. Muda só a entrada da política. Por isso fica num grupo à parte (`runs/extension/`), e os testes da secção 9, com Bonferroni para 3 variantes, não mudam.

**P: Porque 4 observações?**
R: Com 2 já seria possível estimar a velocidade pela diferença entre posições (passam 0,008 s entre observações). Usámos 4, o valor com que Mnih et al. (2015) deram ao DQN a perceção do movimento nos jogos da Atari; também dá para estimar a aceleração. Não afinámos o valor.

**P: Que testes fizeram?**
R: Fixados antes dos resultados: Welch contra a `no_velocities` (recupera alguma coisa?) e contra o `original` (recupera tudo?), com Bonferroni para 2 comparações (p < 0,025).

**P: Qual foi o resultado?**
R: Recupera alguma coisa, mas pouco. O `original_return` passa de 275 ± 48 para 1021 ± 96 (3,7 vezes) e a distância de 1,2 para 5,6 m, e a velocidade (2,19 m/s) fica perto da do original (2,42). Mas o agente continua a cair em todos os episódios e fica com 31 % do `original_return` do original. As duas comparações são significativas em todas as métricas (p < 0,001), exceto as quedas contra a `no_velocities`, que são 100 % nas duas e não se podem testar (plano.md, secção 11).

**P: Então a hipótese confirmou-se?**
R: Só em parte. Esperávamos recuperar grande parte do desempenho e recuperámos menos de um terço. Confirma-se que faltava memória à política, porque com as últimas posições já anda depressa; não se confirma que isso chegue para se equilibrar.

**P: Porque é que continua a cair?**
R: Não testámos. No vídeo, salta para a frente a boa velocidade, mas inclina-se e baixa o tronco a cada salto até sair da zona saudável. Temos duas hipóteses: a curva ainda sobe no fim do treino, por isso com mais passos melhoraria um pouco; e os hiperparâmetros foram afinados para a observação com velocidades, enquanto aqui a rede tem de aprender a estimá-las a partir das diferenças entre posições.

**P: Porque não usaram uma rede recorrente (LSTM)?**
R: O SB3 base não tem SAC recorrente (o `RecurrentPPO` está no `sb3-contrib` e é outro algoritmo). Juntar observações dá memória curta sem mudar de algoritmo, e assim a comparação com os outros treinos de SAC continua justa.

## 9. Vídeos

**P: Como escolheram os vídeos?**
R: Para não mostrarmos o melhor treino: em cada variante, o modelo final da seed mediana (avaliámos cada seed em 10 episódios no ambiente do vídeo e ficámos com a do `original_return` mediano), e sempre o primeiro episódio da avaliação, com a seed 10000 (`experiments/record_videos.py`).

**P: Porquê GIF?**
R: O `imageio`, que já vem com o `gymnasium[mujoco]`, escreve GIF sem precisar do ffmpeg, e o PowerPoint mostra-os animados. São 25 imagens por segundo, em tempo real.

## 10. Custo computacional

**P: Quanto tempo levou?**
R: A afinação e as variantes preliminares (33 treinos de 300 mil passos) cerca de 14 horas; os 20 treinos finais de 1 milhão de passos 32 horas (previstas 25), de 5 a 6 de dezembro. A extensão foram mais 5 treinos de 1 milhão de passos em paralelo, cerca de 8 horas, de 8 para 9 de dezembro (plano.md, secção 7).

**P: Porque não usaram a GPU?**
R: Medimos as threads: um treino faz 64 passos/s com 1 thread e 75 com 4. Com 6 treinos de 1 thread em paralelo chegamos a cerca de 250 passos/s no total. A GPU não a medimos: partimos do que é habitual com redes pequenas e lotes de 256, em que o tempo vai para a simulação e para copiar dados entre CPU e GPU.

## 11. Código e reprodutibilidade

**P: Como se reproduz um resultado?**
R: Cada treino grava em `config.json` a variante, a seed e os hiperparâmetros. Em CPU, a mesma seed reproduz o mesmo treino: os treinos `variants/original` repetiram as seeds de `tuning/base` e deram exatamente os mesmos números (hiperparametros.md). Os comandos estão no `README.md`.

**P: Como está organizado o código?**
R: `wrappers.py` tem as três alterações; `envs.py` junta-as em variantes (`VARIANTS`); `train.py` treina e avalia a cada 10 mil passos; `evaluate.py` calcula as métricas; `watch.py` mostra um agente numa janela. Em `experiments/` estão os treinos em paralelo, a análise estatística, a avaliação cruzada e os vídeos.

**P: Porque escreveram uma callback própria em vez do `EvalCallback` do SB3?**
R: O `EvalCallback` só regista a recompensa da variante, que não é comparável entre variantes. A `PeriodicEval` regista todas as métricas de `evaluate.py`.

**P: Há testes?**
R: Sim, em `tests/`: wrappers, variantes com o `check_env`, determinismo de um episódio, o teste de Welch e a correção de Bonferroni com dados sintéticos, a comparação da avaliação cruzada, a escolha da seed mediana dos vídeos, e um treino curto em cada variante (marcado como lento).

## 12. Limitações e o que faríamos diferente

**P: Qual é a principal limitação?**
R: O número de seeds. Com 5, só as diferenças grandes são significativas, e as diferenças de 5 a 6 % entre o original e as duas primeiras variantes ficam por decidir.

**P: Outras limitações?**
R: Os valores das variantes (0,1 e 50 %) não foram calibrados; a afinação de um hiperparâmetro de cada vez não vê interações; a energia é medida no binário aplicado e não por motor; os resultados finais e a avaliação cruzada usam métodos um pouco diferentes; a extensão não foi afinada; e todos os resultados são de um só algoritmo (plano.md, secção 14).

**P: Se tivessem mais tempo?**
R: Mais seeds; variar a força do joelho e o peso da penalização, para ver a partir de onde o desempenho cai; treinar com avarias aleatórias, para um agente robusto aos dois casos; treinar a extensão mais tempo e com mais observações; e repetir com o TD3 e o PPO.
