# Guião da apresentação (Hopper + SAC, ISIA 2026/27)

Gerado a partir das notas do orador de `apresentacao.pptx`: o texto de cada slide é o mesmo das notas. Os números vêm de `results/` e de `docs/plano.md`.

## Divisão e tempos

| Orador | Slides | Tempo alvo |
|---|---|---|
| **B** (Francisco) | 1 | 0:25 |
| **A** (Rodrigo) | 2 a 6 | 5:00 |
| **B** (Francisco) | 7 a 12 | 4:35 |
| | **Total** | **10:00** |

- As falas têm 1252 palavras; a cerca de 130 palavras por minuto, um ritmo calmo, dão 9:38. O resto do tempo alvo é para as passagens e para deixar correr os vídeos (slides 9 a 11).
- A passagem do A para o B é no fim do slide 6 (curvas de aprendizagem): o A apresenta o problema e o método, o B os resultados.
- Os números das tabelas não precisam de ser lidos todos: basta o que está no título de cada slide.
- Se o ensaio passar do tempo, cortar primeiro a frase sobre o porquê do Hopper (slide 2) e a explicação das duas seeds que não aprenderam (slide 4). Os slides de reserva (13 a 15) só se usam para responder a perguntas.
- Perguntas prováveis e respostas em `perguntas-respostas.md`.

---

## Slide 1 · Hopper com três alterações, treinado com SAC · orador B (0:25)

Bom dia. Somos o Rodrigo Dias e o Francisco Machado. No segundo trabalho pegámos no Hopper, um robô simulado do Gymnasium, alterámo-lo de três formas e treinámos um agente SAC em cada versão. Vamos mostrar as alterações, como escolhemos e afinámos o algoritmo, e o que mudou na aprendizagem e no desempenho. (passa ao Rodrigo)

## Slide 2 · O Hopper tem de avançar aos saltos sem cair, com 3 motores e 11 observações · orador A (0:55)

O Hopper é um robô de uma perna, em duas dimensões, com tronco, coxa, perna e pé. Controla três motores, na anca, no joelho e no tornozelo, e vê onze valores: a altura e quatro ângulos, e as seis velocidades. Ganha recompensa por avançar e por se manter de pé, e paga um custo de controlo muito pequeno. O episódio acaba quando cai ou aos mil passos. Escolhemos o Hopper porque o professor aprovou o MuJoCo com wrappers, porque é o robô mais barato de treinar, o que nos deixa usar mais seeds, e porque o ambiente devolve as parcelas da recompensa, o que nos permite medir sempre a recompensa original. A pergunta é esta: com o algoritmo fixo, o que muda quando alteramos a recompensa, o que o agente vê, ou o robô?

## Slide 3 · Três alterações, uma por categoria do enunciado, cada uma num wrapper · orador A (1:05)

Fizemos uma alteração por categoria do enunciado, e cada variante tem só uma, para o efeito ter uma só causa. Na recompensa, a energy_penalty multiplica por cem o custo de controlo, que no original é tão pequeno que o agente o ignora. Escolhemos o valor para pesar, mas sem tornar preferível ficar parado. Esperamos um andar mais económico, talvez mais lento. No espaço de estados, a no_velocities tira as seis velocidades: o agente vê a pose, mas não sabe como se está a mover. Como a rede do SAC não tem memória, esperamos que aprenda pior. No desafio, a weak_knee corta para metade a força do joelho, sem o agente saber. Todas são wrappers, como o professor recomendou: em baixo está o wrapper do joelho, que é uma linha de lógica. Há testes que confirmam que cada wrapper só muda o que diz.

## Slide 4 · Escolhemos o SAC e mantivemos a configuração base: nenhuma das 6 alternativas a superou · orador A (1:15)

Como as ações são contínuas, o DQN fica de fora. Escolhemos o SAC porque é off-policy: reaproveita a experiência num replay buffer e precisa de menos passos de simulação do que o PPO, o que conta num simulador pesado. Além disso ajusta sozinho o coeficiente de entropia. Para afinar, partimos dos valores do Stable-Baselines3 e mudámos um hiperparâmetro de cada vez: learning rate, gamma e o tamanho da rede. Fixámos o critério antes de ver os números: ganha o maior original_return médio e, em empate, fica a base. Ganhou a base. Três alternativas têm intervalos que se sobrepõem, por isso pela regra de desempate fica a base. O gamma de 0,98 é o único claramente pior: cai sempre. E duas configurações têm uma seed que quase não aprendeu, o que mostra a variância entre seeds e foi a razão para usarmos cinco seeds a seguir. Os mesmos hiperparâmetros servem para todas as variantes, para não misturar o efeito do ambiente com o da afinação.

## Slide 5 · Comparamos as variantes com métricas que não dependem da recompensa de cada uma · orador A (0:50)

Para comparar, usamos métricas que não dependem da recompensa de cada variante, porque a energy_penalty muda a recompensa. A principal é o original_return: a recompensa do Hopper original, que reconstruímos a partir das parcelas que o ambiente devolve. Juntamos a distância, a fração de quedas e a energia. Cada variante treinou com cinco seeds e um milhão de passos: vinte treinos, trinta e duas horas, seis em paralelo. O valor de cada treino é a média das três últimas avaliações, e comparamos cada variante com o original com o teste de Welch, com a correção de Bonferroni para as três comparações.

## Slide 6 · Sem velocidades o agente não aprende; a penalização e o joelho fraco só atrasam a aprendizagem · orador A (0:55)

Estas são as curvas de aprendizagem: o original_return de cada variante ao longo do treino, em média sobre as cinco seeds. A vermelho, a no_velocities nunca descola: sem velocidades, o agente avança pouco mais de um metro e cai. A penalização e o joelho fraco aprendem a andar, mas mais tarde: a média passa os 2500 aos 300 e 320 mil passos, contra 210 mil no original. Aos 300 mil passos ainda caem em metade a três quartos dos episódios; ao fim de um milhão já quase não caem. Nos nossos treinos preliminares de 300 mil passos parecia que estas duas variantes eram muito piores; afinal era só atraso. (passa ao Francisco)

## Slide 7 · Ao fim de 1 M passos, só a no_velocities fica claramente pior do que o original · orador B (0:45)

Ao fim de um milhão de passos, a energy_penalty e a weak_knee ficam perto do original, com cerca de 3100 contra 3300, e o teste de Welch não encontra diferença no retorno, na distância nem nas quedas. A no_velocities é a única claramente pior, com p abaixo de 0,001 em tudo. Atenção a uma coisa: não significativo não quer dizer igual. Com cinco seeds, o teste só apanha diferenças grandes, e uma diferença de 5 a 6 % precisaria de mais seeds. A única outra diferença significativa é a energia, que está no slide seguinte.

## Slide 8 · A penalização poupa 27 % de energia por episódio, sem perder velocidade · orador B (0:45)

A energia é a única métrica em que a energy_penalty difere do original: gasta menos 27 % por episódio, com p de 0,012, e cerca de 23 % menos por metro. E anda à mesma velocidade, até um pouco mais depressa. Por isso confirma-se o andar mais económico, mas não o custo em velocidade que esperávamos. A weak_knee também aparece com menos energia, mas aqui temos de ser honestos: medimos a energia no binário aplicado, e o wrapper já cortou o joelho para metade. Não conseguimos separar o efeito real do efeito da medição.

## Slide 9 · Nos vídeos, três agentes andam os 1000 passos; o que não vê as velocidades cai logo · orador B (0:35)

Estes são os vídeos de um agente de cada variante. Para não mostrarmos o melhor treino, escolhemos a seed mediana de cada uma, e o primeiro episódio da avaliação. Os três primeiros chegam aos mil passos; a olho, os andares são parecidos. O da no_velocities dá um salto, desequilibra-se e cai ao fim de 131 passos.

## Slide 10 · Trocado de ambiente, cada agente piora: o do original cai em 65 % dos episódios com o joelho fraco · orador B (1:00)

Na avaliação cruzada trocámos o ambiente sem voltar a treinar. O agente do original, com o joelho fraco, desce de cerca de 3200 para 2300 e passa a cair em 65 % dos episódios; em quatro das cinco seeds piora. O agente da penalização comporta-se igual. E o agente treinado com o joelho fraco também não fica bem com o joelho normal: duas das cinco seeds passam a cair em quase metade dos episódios. Ou seja, cada política fica afinada para a dinâmica em que treinou. Mas atenção: com cinco seeds nenhuma destas diferenças é significativa, por isso apresentamo-las como tendências. O vídeo mostra o agente do original com o joelho fraco: anda quase 800 passos e acaba por cair.

## Slide 11 · Com as últimas 4 observações o agente recupera parte do andar, mas continua a cair em todos os episódios · orador B (0:50)

Na extensão voltámos à variante sem velocidades, mas a política recebe as últimas quatro observações juntas, com o FrameStackObservation do Gymnasium. Se o problema era falta de memória, com posições sucessivas o agente pode estimar as velocidades. Recupera uma parte: o retorno passa de 275 para cerca de 1000, e a velocidade fica perto da do original. Mas continua a cair em todos os episódios. No vídeo, salta depressa, mas baixa o tronco a cada salto até cair. Fica com 31 % do retorno do original, e as duas diferenças são significativas. Esperávamos recuperar grande parte e recuperámos menos de um terço, sem afinar nada para esta configuração.

## Slide 12 · Mudar o que o agente vê pesou mais do que mudar a recompensa ou o robô · orador B (0:40)

Em resumo: o que mais pesou foi mudar o que o agente vê. Sem velocidades não aprende a andar, e com memória curta recupera só uma parte. A penalização deu um andar mais económico sem perder velocidade, e o joelho fraco só atrasou a aprendizagem. Cada agente fica afinado para a dinâmica em que treinou. A principal limitação são as cinco seeds; com mais tempo, testaríamos mais seeds, outros valores das alterações e outros algoritmos. Obrigado.

## Slide 13 (reserva) · Afinação: as 7 configurações no Hopper original (3 seeds, 300 mil passos)

Só para responder a perguntas.

## Slide 14 (reserva) · Avaliação cruzada por seed: original_return e quedas do modelo final

Só para responder a perguntas.

## Slide 15 (reserva) · Custo computacional: 6 treinos de 1 thread em paralelo, sem GPU

Só para responder a perguntas.
