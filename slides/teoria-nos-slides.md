# Teoria das aulas nos slides: texto a copiar para o pptx

Nota de trabalho, para editar `apresentacao.pptx`. Não vai para o ZIP: apagar depois de passar o
texto para os slides e para as notas do orador, e voltar a gerar o `guiao.md` a partir delas.

Fontes da teoria: ISIA_2 (propriedades dos ambientes; agentes reativos simples e baseados em
modelo), ISIA_8 (estados e observabilidade, MDP, taxonomia, SARSA e Q-learning, DQN). A
justificação está em `docs/plano.md`, secções 2, 3, 11 e 13, e as respostas em
`perguntas-respostas.md`, secções 1 a 3.

Em cada slide, "Na fala" troca uma frase por outra, para o guião não crescer muito. No total, a
fala passa de 1146 para cerca de 1170 palavras (mais cerca de 11 s, para 9:00 de fala), ainda
dentro dos 10 minutos. Recontar depois de editar.

## Slide 2 · Ambiente I

**No slide**, na caixa azul ou numa linha por baixo das duas listas:

> Propriedades (ISIA_2): totalmente observável, um só agente, determinístico, sequencial,
> estático e contínuo. Sem a posição x, a observação continua a ser Markov: é um MDP.

**Na fala**, trocar (19 palavras, igual):

- sai: "Escolhemos o Hopper por ser o robô MuJoCo mais barato de treinar, o que nos deixa usar mais seeds."
- entra: "Como a posição x não influencia a dinâmica, a observação é Markov: o problema é um MDP totalmente observável."

O porquê do Hopper continua nas perguntas e respostas.

## Slide 4 · Alterações ao ambiente

**No slide**, por baixo do texto da `no_velocities`, antes da hipótese:

> MDP → POMDP. Uma política sem memória é um agente reativo simples (ISIA_2): decide só com a
> perceção atual, o que só funciona com observação total.

**Na fala**, trocar (+3 palavras no total):

- sai: "Como as redes não têm memória, esperamos que aprenda pior."
- entra: "O problema passa a POMDP, e as nossas redes são agentes reativos simples, sem memória: esperamos que aprenda pior."
- sai também: "No vídeo, este agente cai logo." (basta apontar para o GIF)

## Slide 5 · Alterações às ações do agente

**No slide**, por baixo de "joelho × 0,5":

> No MDP, muda a dinâmica p(s′ | s, a): a mesma ação passa a ter outro efeito.

**Na fala**, trocar (+8 palavras):

- sai: "Há testes que confirmam que cada wrapper só muda o que diz." (a frase já está escrita no slide)
- entra: "Em termos do MDP, a mesma ação passa a ter outro efeito: muda a dinâmica, não o espaço de ações."

## Slide 6 · Três algoritmos

**No slide**, a seguir à linha dos descartados:

> Com ações contínuas, o SB3 só cobre estes dois ramos: três algoritmos obrigam a repetir um.
> Pela classificação das aulas, os três são actor-critic. On-policy (PPO) contra off-policy (SAC,
> TD3) é a distinção entre SARSA e Q-learning; o replay buffer e as redes alvo vêm do DQN.

**Na fala**, trocar (+13 palavras no total):

- sai: "As ações são contínuas, por isso o DQN fica de fora. Escolhemos três algoritmos de dois ramos."
- entra: "As ações são contínuas, e para elas o SB3 só tem dois ramos; por isso há três algoritmos em dois ramos, todos actor-critic."
- "O SAC e o TD3 são off-policy:" passa a "O SAC e o TD3 são off-policy, como o Q-learning:"
- "O PPO é on-policy:" passa a "O PPO é on-policy, como o SARSA:"

## Slide 8 · Resultados II

**Título**: "o TD3 não difere do SAC" afirma mais do que os dados mostram (com 3 seeds, "não
significativo" não quer dizer "igual", como diz o slide 7). Proposta:

> Resultados II: com os mesmos passos, o PPO fica abaixo do SAC e cai mais; o TD3 fica perto do
> SAC, sem diferença significativa

## Slide 9 · Resultados III

As barras de retenção não mostram incerteza, e os 127 % e 126 % do TD3 vêm de uma seed do
original que cai em 97 % dos episódios (`plano.md`, secção 13). Acrescentar ao rodapé:

> Acima de 100 % no TD3: uma das 3 seeds do original fica em 1760 e cai em 97 % dos episódios
> (IC do original ±1938); a retenção herda essa incerteza.

Se os treinos das seeds 4 e 5 acabarem, refazer o gráfico com os valores novos.

## Slide 10 · Conclusões

**Em "O que observámos"**, primeiro ponto:

> Sem velocidades o problema é um POMDP: nenhum dos três, sem memória, aprende a andar sem cair

**E** "O TD3 não difere do SAC" passa a "O TD3 fica perto do SAC, sem diferença significativa".

**Na fala**, trocar (+6 palavras):

- sai: "Sem velocidades, nenhum dos três algoritmos aprende a andar."
- entra: "Sem velocidades, o problema passa a POMDP, e nenhum dos três, sem memória, aprende a andar."

## Slide 7 (verificar, não é teoria)

"aos 300 mil passos, a energy_penalty e a weak_knee ainda caíam em 52 % e 74 % dos episódios"
não está em nenhum ficheiro de `results/`. A secção 8 do plano dá 67 % e 68 % (3 seeds, de
`results/variants/`). Se os 52 % e 74 % vêm das 5 seeds de `runs/final/` aos 300 mil passos,
confirmar em `runs/` e escrever a fonte no rodapé; senão, usar 67 % e 68 % com "3 seeds".
