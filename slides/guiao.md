# Guião da apresentação (Hopper + SAC, TD3 e PPO, ISIA 2026/27, grupo PL2_WG09)

Gerado a partir das notas do orador de `apresentacao.pptx`: o texto de cada slide é o mesmo das notas. Os números vêm de `results/` e de `docs/plano.md`.

## Divisão e tempos

| Orador | Slides | Tempo alvo |
|---|---|---|
| **B** (Francisco) | 1 | 0:20 |
| **A** (Rodrigo) | 2 a 6 | 4:45 |
| **B** (Francisco) | 7 a 10 | 4:15 |
| | **Total** | **9:20** |

- As falas têm 1192 palavras; a cerca de 130 palavras por minuto, um ritmo calmo, dão 9:10. O resto do tempo alvo é para as passagens e para deixar correr os GIF (slides 4 e 5). O limite do enunciado são 10 minutos.
- A passagem do A para o B é no fim do slide 6 (algoritmos): o A apresenta o ambiente e o método, o B os resultados.
- Os números das tabelas não precisam de ser lidos todos: basta o que está no título de cada slide.
- Ensaiar duas vezes com cronómetro, os dois juntos. Se passar de 9:30, cortar primeiro a frase da afinação do SAC (slide 6) e a do custo por passo (slide 8), que estão nos slides de reserva 12 e 20.
- Os slides de reserva (11 a 20) só se usam para responder a perguntas. Perguntas prováveis e respostas em `perguntas-respostas.md`.

---

## Slide 1 · Hopper com três alterações, treinado com SAC, TD3 e PPO · orador B (0:20, 50 palavras)

Bom dia. Somos o grupo PL2_WG09, o Rodrigo Dias e o Francisco Machado. Pegámos no Hopper, um robô simulado do Gymnasium, alterámo-lo de três formas e treinámos agentes de três algoritmos em cada versão: SAC, TD3 e PPO. O Rodrigo apresenta o ambiente e o método, e eu os resultados. (passa ao Rodrigo)

## Slide 2 · O Hopper e o que o agente observa · orador A (0:50, 109 palavras)

O Hopper é um robô de uma perna, em duas dimensões, com tronco, coxa, perna e pé, ligados pela anca, pelo joelho e pelo tornozelo. O simulador descreve o estado com doze valores: seis posições e as seis velocidades correspondentes. O agente recebe onze. Das posições, vê a altura e o ângulo do tronco e os ângulos das três articulações; das velocidades, vê todas. Fica de fora a posição x, para a política não depender do sítio onde o robô está; a distância continua em info, e usamo-la como métrica. Como a posição x não influencia a dinâmica, a observação é Markov: o problema é um MDP totalmente observável.

## Slide 3 · Ações, recompensa e fim do episódio · orador A (0:50, 109 palavras)

O agente controla três motores, na anca, no joelho e no tornozelo, com um binário entre menos um e um em cada. A recompensa de cada passo tem três parcelas: a velocidade para a frente, um bónus de um por continuar de pé, e um custo de controlo muito pequeno. O episódio acaba quando o robô cai, isto é, quando o tronco desce abaixo de 0,7 metros ou inclina demasiado, ou ao fim de mil passos, oito segundos de simulação. O ambiente devolve as três parcelas em info. Com elas calculamos o original_return, a recompensa do Hopper original, que é a nossa métrica principal mesmo quando mudamos a recompensa.

## Slide 4 · Alterações ao ambiente: recompensa e observação · orador A (0:55, 123 palavras)

Fizemos uma alteração por categoria do enunciado, e cada variante tem só uma, para o efeito ter uma só causa. Todas são wrappers, como o professor recomendou. Na recompensa, a energy_penalty multiplica por cem o custo de controlo, que no original é tão pequeno que o agente o ignora. Com os motores no máximo tira 0,3 por passo, menos do que o bónus de estar de pé, por isso não compensa ficar parado. Esperamos um andar mais económico, talvez mais lento. No espaço de estados, a no_velocities tira as seis velocidades: o agente vê a pose, mas não sabe como se está a mover. O problema passa a POMDP, e as nossas redes são agentes reativos simples, sem memória: esperamos que aprenda pior.

## Slide 5 · Alterações às ações: joelho com metade da força · orador A (0:55, 127 palavras)

A terceira alteração mexe nas ações. Na weak_knee, o motor do joelho só aplica metade do binário que o agente pede. O espaço de ações continua igual e o agente não é avisado: é como um motor gasto. Em código é um ActionWrapper com uma linha de lógica, que multiplica a ação do joelho por 0,5 antes de chegar ao simulador. Esperamos que ande mais devagar e que compense com a anca e o tornozelo. No primeiro vídeo, um agente treinado com o joelho fraco anda os mil passos. No segundo, o agente do original, posto com o joelho fraco sem voltar a treinar, acaba por cair. Em termos do MDP, a mesma ação passa a ter outro efeito: muda a dinâmica, não o espaço de ações.

## Slide 6 · Algoritmos escolhidos: SAC, TD3 e PPO · orador A (1:15, 164 palavras)

As ações são contínuas, e para elas o SB3 só tem dois ramos; por isso há três algoritmos em dois ramos, todos actor-critic. O SAC e o TD3 são off-policy, como o Q-learning: guardam a experiência num replay buffer e reaproveitam-na. Diferem na política: a do SAC é estocástica e a do TD3 é determinística, com ruído para explorar. O PPO é on-policy, como o SARSA: usa cada lote de experiência em poucas atualizações e depois deita-o fora. O SAC é o algoritmo principal e o único afinado: testámos seis alternativas, um hiperparâmetro de cada vez, e ficou a base. No TD3 e no PPO, o que é comum fica igual ao SAC e o resto vem dos artigos. Cada treino tem um milhão de passos, com cinco seeds por variante nos três algoritmos. Daqui vêm três hipóteses: o SAC e o TD3 aprendem mais depressa do que o PPO, sem velocidades nenhum aprende, e as outras alterações atrasam os três da mesma forma. (passa ao Francisco)

## Slide 7 · SAC: só a no_velocities fica claramente pior · orador B (1:15, 136 palavras)

Começamos pelo SAC, com cinco seeds. A vermelho, a no_velocities nunca descola: o agente avança pouco mais de um metro e cai em todos os episódios. É a única variante claramente pior do que o original, com p abaixo de 0,001. A penalização e o joelho fraco aprendem a andar, mas mais tarde: aos 300 mil passos ainda caem em metade a três quartos dos episódios. Ao fim de um milhão ficam perto do original, cerca de 3100 contra 3300, e o teste de Welch não encontra diferença. Não significativo não quer dizer igual: com cinco seeds, uma diferença de 5 a 6 % precisaria de mais seeds. Na energia, a penalização faz o que esperávamos: gasta menos 27 % por episódio, com p de 0,012, e não fica mais lenta, ao contrário do que prevíamos.

## Slide 8 · SAC, TD3 e PPO: o PPO fica abaixo e cai mais · orador B (1:10, 143 palavras)

Agora os três algoritmos, com as mesmas cinco seeds e o mesmo número de passos. No original, o SAC vai à frente aos 300 mil passos e no fim. O TD3 arranca mais devagar, mas chega perto: três das cinco seeds ficam ao nível do SAC, e as outras duas caem em mais de metade dos episódios. O PPO é o único significativamente pior do que o SAC, com p de 0,005. Esperávamos isso por ser on-policy, mas a curva mostra outra coisa: até aos 250 mil passos sobe tão depressa como o SAC, e depois fica perto dos 2000, a oscilar, e no fim cai em três quartos dos episódios. Por isso a hipótese da eficiência de amostras só se confirma em parte. O custo vai no sentido contrário: por passo, o PPO é doze vezes mais rápido do que o SAC.

## Slide 9 · Sem velocidades, nenhum algoritmo anda sem cair · orador B (1:00, 121 palavras)

A pergunta seguinte é se o efeito de cada alteração depende do algoritmo. Medimos a retenção: o retorno na variante a dividir pelo retorno no original, com o mesmo algoritmo. Sem velocidades, nenhum dos três aprende a andar sem cair, como esperávamos, e a diferença para o original é significativa nos três. Mas o PPO chega mais longe, 708 contra 275 e 254, sem memória nenhuma, por isso a falta de memória não explica tudo. Na penalização e no joelho fraco esperávamos o mesmo atraso nos três, e não foi isso: o atraso muda de algoritmo para algoritmo, e no fim nenhum fica significativamente pior do que o seu original. A energia por metro desce com a penalização nos três algoritmos.

## Slide 10 · O que o agente observa foi o fator decisivo · orador B (0:50, 110 palavras)

Em resumo: o que mais pesou foi mudar o que o agente vê. Sem velocidades, o problema passa a POMDP, e nenhum dos três, sem memória, aprende a andar. A penalização deu um andar mais económico, e o joelho fraco só atrasou a aprendizagem. Entre algoritmos, o SAC e o TD3 chegam a valores parecidos e o PPO fica abaixo, mas é muito mais barato por passo. A principal limitação é que, com cinco seeds, só as diferenças grandes são significativas, e só afinámos o SAC. Como trabalho futuro, testaríamos o DQN com as ações discretizadas, afinação e mais seeds nos outros dois algoritmos, e outros valores das alterações. Obrigado.

## Slides de reserva

| Slide | Título | Para responder a |
|---|---|---|
| 11 | Métricas e protocolo estatístico | Como mediram? Porquê o original_return? Que testes estatísticos? |
| 12 | Afinação do SAC: nenhuma alternativa superou a base | Como afinaram o SAC? Porque ficou a configuração base? |
| 13 | Hiperparâmetros dos três algoritmos | Que hiperparâmetros usaram no TD3 e no PPO, e de onde vêm? |
| 14 | Energia: a penalização reduz a energia por metro | A penalização poupa energia com os três algoritmos? E a energia da weak_knee? |
| 15 | Vídeos dos agentes (seed mediana) | Podem mostrar os agentes? (todos os GIF, incluindo o TD3 e o PPO) |
| 16 | Avaliação cruzada (SAC): o agente não se adapta | Um agente treinado num ambiente aguenta o outro? |
| 17 | Avaliação cruzada por seed (SAC) | A avaliação cruzada é igual em todas as seeds? |
| 18 | Extensão (SAC): memória curta na no_velocities | Dar memória ao agente resolve a falta das velocidades? |
| 19 | Tabela completa: 4 variantes × 3 algoritmos | Quais são todos os valores e testes de cada algoritmo? |
| 20 | Custo computacional: PPO 12 vezes mais rápido por passo | Quanto custou treinar? Porque não usaram a GPU? |
