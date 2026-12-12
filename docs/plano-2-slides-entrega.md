# Plano 2: slides de acordo com o enunciado e preparação da entrega

Este plano começa quando o plano 1 ([plano-1-algoritmos.md](plano-1-algoritmos.md)) estiver
feito, porque os slides de resultados precisam de `results/algos/`, `results/ppo/` e
`results/td3/`. Os slides 1 a 6 e a maior parte dos de reserva não dependem dos resultados novos
e podem ser feitos enquanto o TD3 treina, no sábado à tarde e à noite. Os treinos de 1 M passos
devem acabar entre as 2h e as 5h30 de domingo; por volta das 23h de sábado já há os valores aos
300 mil passos, que servem de rascunho para os slides 8 e 9 (plano 1, secção 4).

**Concluído quando:** o PDF cumprir a estrutura e os limites do enunciado, o guião tiver sido
ensaiado dentro dos 10 minutos e o ZIP tiver sido testado numa pasta nova (lista no fim).

## 1. O que o enunciado exige

| Exigência | Estado atual | O que falta |
|---|---|---|
| Até 10 slides principais | 12 | cortar 2 |
| 1 slide de título com o ID do grupo | só nomes e números de estudante | acrescentar o ID do grupo: PL2_WG09 |
| 2 slides do ambiente: estados, perceções, ações, recompensas | 1 (slide 2) | dividir em dois |
| 3 slides do trabalho: alterações ao ambiente, alterações às ações do agente, algoritmos | 3 (slides 3 a 5), com outra divisão | separar a `weak_knee` e fazer o slide dos três algoritmos |
| 3 slides de resultados | 6 (slides 6 a 11) | juntar em 3 e passar o resto para reserva |
| 1 slide de conclusões, com análise crítica e trabalho futuro | 1 (slide 12) | atualizar com os três algoritmos |
| Vídeo curto (opcional) | GIF em `results/videos/` e no pptx | usar os GIF nos slides 4 e 5, sem gastar um slide só com vídeos |
| Até 10 slides de reserva | 3 | passar para 10 |
| Oral até 10 min, com guião e ensaio | guião para 12 slides | refazer e ensaiar |
| ZIP com o código documentado e o PDF | não existe | secção 5 |

## 2. Estrutura nova

### Slides principais

| # | Título (ideia) | Conteúdo | Vem do slide atual | Fonte dos números | Orador | Tempo |
|---|---|---|---|---|---|---|
| 1 | Hopper com três alterações, treinado com SAC, TD3 e PPO | ID do grupo (PL2_WG09), nomes, números de estudante, FCUP, data | 1 | | B | 0:20 |
| 2 | Ambiente I: o que o Hopper é e o que o agente percebe | Estado do simulador (6 posições e 6 velocidades das articulações). A observação tem 11 valores: fica de fora a posição x, para a política não depender do sítio onde o robô está. Imagem do Hopper e significado de cada valor | 2 | `hopper_v5.py` do Gymnasium | A | 0:50 |
| 3 | Ambiente II: ações, recompensa e fim do episódio | 3 binários em [−1, 1] (anca, joelho, tornozelo); recompensa por passo com as três parcelas (avanço, 1 por estar de pé, −0,001 × Σ binário²); condições de queda e limite de 1000 passos; as parcelas em `info` dão o `original_return` | 2 | `plano.md`, secção 2 | A | 0:50 |
| 4 | Alterações ao ambiente: recompensa e espaço de estados | `energy_penalty` e `no_velocities`, com hipóteses; GIF da `no_velocities`; uma linha sobre a extensão com `FrameStackObservation` (detalhe na reserva) | 3 | `plano.md`, secção 3 | A | 0:55 |
| 5 | Alterações às ações do agente: o joelho só aplica metade | `weak_knee` como `ActionWrapper` (código de 3 linhas); o agente pede binários em [−1, 1] sem saber que o joelho os corta; hipótese; GIF da `weak_knee` e do agente do original com o joelho fraco | 3 | `plano.md`, secção 3 | A | 0:50 |
| 6 | Três algoritmos de dois ramos: SAC, TD3 e PPO | Tabela do plano 1, secção 1.1 (ramo, política, on/off-policy, porquê); regra dos hiperparâmetros; afinação do SAC numa linha (6 alternativas, ficou a base; gráfico na reserva); orçamento (1 M passos para os três; 5 seeds no SAC e 3 no TD3 e no PPO; comparações nas seeds comuns) | 4 | `configs/`, `hiperparametros.md` | A | 1:00 |
| 7 | Resultados I: com o SAC, só a `no_velocities` fica claramente pior | Curvas de aprendizagem e `original_return` final das 4 variantes, valores p de Welch, energia −27 % na `energy_penalty` | 6, 7 e 8 | `results/final/` | B | 1:15 |
| 8 | Resultados II: os três algoritmos com o mesmo orçamento | Tabela algoritmo × variante aos 1 M passos (`original_return` e quedas), curvas no original com o valor aos 300 mil passos marcado (eficiência de amostras), passos/s de cada algoritmo; leitura de H1 | novo | `results/algos/1m/`, `results/algos/300k/`, `results/algos/speed.csv` | B | 1:15 |
| 9 | Resultados III: o efeito de cada alteração depende do algoritmo? | Retenção por algoritmo e variante (barras agrupadas), Welch contra o SAC, leitura de H2 e H3; uma linha sobre a avaliação cruzada e outra sobre a extensão, que só existem para o SAC | novo; resumo do 10 e do 11 | `results/algos/1m/`, `results/cross/`, `results/extension/` | B | 1:00 |
| 10 | Conclusões | O que observámos (ambiente e algoritmos), análise crítica (limitações) e trabalho futuro (DQN com ações discretizadas, 5 seeds no TD3 e no PPO, afinar o TD3 e o PPO, avarias aleatórias) | 12 | `plano.md`, secção 15 | B | 0:50 |

A soma dá 9:05. Sobram cerca de 55 s para passagens e para deixar correr os GIF.

### Slides de reserva (10, o máximo)

| # | Conteúdo | Vem de |
|---|---|---|
| R1 | Métricas e protocolo estatístico (seeds, 3 últimas avaliações, IC, Welch com Bonferroni) | slide 5 |
| R2 | Afinação do SAC: gráfico e tabela das 7 configurações | slides 4 e 13 |
| R3 | Hiperparâmetros dos três algoritmos, com a origem de cada valor | novo, a partir de `configs/*.toml` |
| R4 | Energia em detalhe e a ressalva da `weak_knee` (medida depois do corte do wrapper) | slide 8 |
| R5 | Vídeos: os GIF de todos os agentes (e do TD3 e do PPO, se forem gravados) | slide 9 |
| R6 | Avaliação cruzada: médias e IC | slide 10 |
| R7 | Avaliação cruzada por seed | slide 14 |
| R8 | Extensão `no_velocities_stack` | slide 11 |
| R9 | Tabela completa: as 4 variantes com cada algoritmo e os testes de Welch dentro de cada algoritmo | novo: `results/final/`, `results/td3/`, `results/ppo/`, indicando o número de seeds de cada um |
| R10 | Custo computacional, com os passos/s dos três algoritmos | slide 15 e `results/algos/speed.csv` |

## 3. Como fazer os slides

- Editar `slides/apresentacao.pptx` no PowerPoint. A versão atual fica no histórico do git, por isso não é preciso guardar uma cópia à parte.
- Manter o estilo atual: títulos que dizem a conclusão do slide, fonte de cada número no rodapé, cores por variante (original cinzento, `energy_penalty` verde, `weak_knee` laranja, `no_velocities` vermelho). Para os algoritmos, escolher três cores que não se confundam com as das variantes, porque os slides 8 e 9 os põem no mesmo gráfico.
- Gráficos novos como gráficos do PowerPoint, como os atuais, com os dados de `results/algos/1m/summary.csv` e `retention.csv` (e `results/algos/300k/` para a eficiência de amostras).
- Notas do orador em todos os slides principais. O `guiao.md` é gerado a partir delas, como agora.
- Exportar o PDF no PowerPoint (Ficheiro, Exportar, PDF). No PDF, os GIF aparecem parados no primeiro fotograma, por isso a legenda indica onde estão os vídeos (`results/videos/`). Na apresentação usamos o pptx, onde os GIF se mexem.
- Os slides de reserva mantêm "Backup" no cabeçalho e vêm depois das conclusões, no mesmo PDF.

## 4. Guião e perguntas

- Reescrever o `guiao.md` para os 10 slides. A 130 palavras por minuto, o limite são cerca de 1150 palavras (8:50 de fala). O orador A faz os slides 2 a 6; o B faz o 1 e os 7 a 10, como agora.
- Ensaiar duas vezes com cronómetro, os dois juntos. Se passar de 9:30, cortar primeiro nos slides 2 e 6.
- Atualizar o `perguntas-respostas.md`. Retirar a resposta "Não comparámos algoritmos" e preparar respostas para:
  - porquê estes três e não o DQN, e se o SAC e o TD3 contam como famílias diferentes;
  - porque não afinámos o TD3 nem o PPO;
  - porquê 3 seeds no TD3 e no PPO e 5 no SAC, e como isso afeta os testes;
  - o que mostra a comparação aos 300 mil passos que a de 1 M não mostra;
  - porque fica o PPO atrás (eficiência de amostras contra tempo de relógio);
  - porquê a mesma rede nos três;
  - o que mudaria com `VecNormalize` no PPO.

## 5. Verificação final e ZIP

### Conteúdo

- Contar as páginas do PDF: 10 principais e no máximo 10 de reserva; o slide 1 tem o ID do grupo (PL2_WG09).
- Conferir slide a slide que cada número coincide com o ficheiro de `results/` indicado no rodapé.
- Procurar texto que ainda fale de "um só algoritmo" ou de "treinado com SAC" nos slides, no README, no `plano.md` e no guião.
- Revisão do português (pt-PT) e das gralhas.

### Código

- `pytest` completo e `ruff check` sem erros.
- Docstrings em falta, que o guia de docstrings da UC pede para todos os métodos: `step`, `observation` e `action` em `wrappers.py`, `PeriodicEval._on_step` e as funções `main` dos scripts.
- README: título e comandos dos três algoritmos e do `compare_algorithms.py` (o ID do grupo já lá está).
- Instalação limpa: extrair o ZIP numa pasta nova, criar o venv e instalar como diz o README; correr `pytest -m "not slow"` e um treino de 20 mil passos com cada algoritmo. É a prova de que o ZIP chega para correr o projeto (cerca de 15 min, quase todos na instalação do PyTorch).

### Criar o ZIP

Com tudo em commit, o `git archive` junta só os ficheiros que estão no git. Entram o código,
`configs/`, `docs/`, `results/` e `slides/`. Ficam de fora, sem mais nada, o `.venv/`, o `runs/`
(252 MB) e as caches.

```powershell
git archive --format=zip --prefix=fcup_isia2/ -o ..\ISIA_TP2_PL2_WG09.zip HEAD
```

- Tamanho esperado: cerca de 70 MB (o pptx tem 33 MB e os GIF outros 33 MB). Confirmar o limite do Moodle. Se for apertado, deixar o pptx de fora, porque o enunciado pede o PDF (com `export-ignore` num `.gitattributes`).
- Ficheiros a decidir: estes dois planos são documentos internos de trabalho. O `CLAUDE.md` descreve como usámos o Claude Code; seguir a regra da UC sobre o uso de ferramentas de IA.
- Opcional: copiar para uma pasta `models/` os modelos da seed mediana de cada variante (`model.zip` e `config.json`, cerca de 3 MB cada) e fazer commit, para o docente poder ver os agentes com o `hopper_rl.watch` sem treinar.
- Extrair o ZIP numa pasta nova e confirmar a árvore de ficheiros e o PDF.
- Um dos dois submete o ZIP no Moodle.

## 6. Ordem de trabalho

| # | Passo | Tempo | Depende de |
|---|---|---|---|
| 1 | Slides 1 a 6 e reservas R1 a R4, R6 a R8 e R10 | 1 h 30 | nada; pode ser feito durante os treinos do TD3 |
| 2 | Slides 7 a 9 e reservas R5 e R9 | 1 h 30 | plano 1 concluído |
| 3 | Slide 10 (conclusões) | 20 min | passo 2 |
| 4 | Notas do orador, `guiao.md` e `perguntas-respostas.md` | 1 h | passo 3 |
| 5 | Exportar o PDF e verificar o conteúdo (secção 5) | 30 min | passo 4 |
| 6 | Ensaiar duas vezes | 30 min | passo 5; os dois elementos do grupo |
| 7 | Docstrings e README | 30 min | pode ser feito durante os treinos |
| 8 | Commit, ZIP e instalação limpa | 30 min | todos |

Cerca de 6 h no total, das quais cerca de 2 h 30 podem ser feitas enquanto o TD3 treina.

## Lista de conclusão

- [x] ID do grupo confirmado (PL2_WG09) e no README
- [ ] ID do grupo no slide 1
- [ ] PDF com 10 slides principais na ordem do enunciado e até 10 de reserva
- [ ] Todos os números conferidos com `results/`
- [ ] Nenhum texto fala ainda de um só algoritmo
- [ ] `guiao.md` com até cerca de 1150 palavras e dois ensaios abaixo de 10 min
- [ ] `perguntas-respostas.md` atualizado
- [ ] Docstrings em falta acrescentadas; `pytest` completo e `ruff check` sem erros
- [ ] ZIP criado, extraído numa pasta nova, instalado e testado
- [ ] ZIP submetido
