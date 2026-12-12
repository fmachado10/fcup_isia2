# Registo de hiperparâmetros

O enunciado pede que as alterações aos hiperparâmetros fiquem documentadas, com a razão
de cada uma. Cada linha é uma decisão; a justificação completa da afinação do SAC está em
[plano.md](plano.md), secção 5, e a dos hiperparâmetros do TD3 e do PPO na secção 13.

| Data | Alteração | Razão | Resultado |
|---|---|---|---|
| 2026-12-02 | Configuração base em `configs/sac.toml`: valores por omissão do SB3, com `learning_starts = 10000` | Ponto de partida conhecido, que segue o artigo do SAC e o RL Baselines3 Zoo | Treino de teste com 30 mil passos: o pipeline funciona e corre a ~64 passos/s |
| 2026-12-02 | `torch.set_num_threads(1)` em cada treino | Medido: 64 passos/s com 1 thread e 75 com 4; 6 treinos de 1 thread em paralelo rendem muito mais do que 1 de 4 | Aplicado em `train.py` e `run_experiments.py`. Com 6 em paralelo: ~41 passos/s cada, ~250 no total |
| 2026-12-02 | Afinação lançada: `learning_rate` (1e-4, 1e-3), `gamma` (0.98, 0.995), `net_arch` ([64, 64], [400, 300]), 3 seeds, 300 mil passos | Um hiperparâmetro de cada vez em relação à base (plano.md, secção 5) | A base teve o maior `original_return` (3149 ± 737) e a menor taxa de quedas (13 %). Nenhuma alternativa a superou (tabela abaixo) |
| 2026-12-03 | Mantém-se a configuração base para os treinos finais | Critério fixado antes da afinação: maior `original_return` médio | `configs/sac.toml` fica sem alterações |
| 2026-12-08 | A extensão `no_velocities_stack` (plano.md, secção 11) treina com a configuração base, sem nova afinação | A mesma regra das variantes: só o ambiente, ou aqui a entrada da política, muda entre treinos | `configs/sac.toml` fica sem alterações; a entrada da rede passa de 5 para 20 valores, e o resto da rede fica igual ([256, 256]) |
| 2026-12-12 | `configs/sac.toml` passa a ter `algo = "sac"` | Com três algoritmos, o ficheiro de configuração diz qual usar (`src/hopper_rl/algos.py`) | Nenhum hiperparâmetro do SAC muda. Regressão: um treino de 20 mil passos com a seed 1 deu um `eval.csv` igual ao de `runs/variants/original/s1` |
| 2026-12-12 | TD3 em `configs/td3.toml`. Iguais ao SAC: `learning_rate` 3e-4 (o SB3 usa 1e-3), `learning_starts` 10000 (o SB3 usa 100), rede [256, 256] (o SB3 usa [400, 300]), `buffer_size`, `batch_size`, `tau`, `gamma`, `train_freq` e `gradient_steps`. Do artigo: `policy_delay` 2, `target_policy_noise` 0,2, `target_noise_clip` 0,5 e ruído de exploração gaussiano com desvio padrão 0,1 (o SB3 não põe ruído) | O enunciado atualizado pede três algoritmos. Não há tempo para afinar; igualar o que é comum aos três deixa o algoritmo como única diferença, e o que é só do TD3 fica com os valores do artigo (plano.md, secção 13) | Sem afinação. Treino de teste de 20 mil passos: treina, avalia e volta a carregar o modelo |
| 2026-12-12 | PPO em `configs/ppo.toml`. Iguais ao SAC: `learning_rate` 3e-4 e `gamma` 0,99 (que também são os valores por omissão do PPO) e rede [256, 256] (o SB3 usa [64, 64]). Do artigo, para o MuJoCo: `n_steps` 2048, `batch_size` 64, `n_epochs` 10, `gae_lambda` 0,95, `clip_range` 0,2, `ent_coef` 0 e a ativação tanh (ReLU no SAC e no TD3) | A mesma regra | Sem afinação. Treino de teste de 20 mil passos: treina, avalia e volta a carregar o modelo |
| 2026-12-12 | Sem `VecNormalize` no PPO | Costuma ajudar o PPO no MuJoCo, mas o ambiente tem de ser igual nos três algoritmos, e a avaliação passaria a depender das estatísticas de normalização | Fica nas limitações (plano.md, secção 15) |

## Resultado da afinação

Hopper original, 300 mil passos, 3 seeds por configuração. Cada valor é a média das
3 últimas avaliações de cada treino, com intervalo de confiança a 95 % (t de Student).
Fonte: `results/tuning/summary.md` e as curvas em `results/tuning/`.

| Configuração | `original_return` | Distância (m) | Quedas |
|---|---|---|---|
| **base** | **3149 ± 737** | **17,6 ± 4,9** | **13 %** |
| lr_1e-3 | 2824 ± 1261 | 15,9 ± 6,3 | 39 % |
| net_400_300 | 2525 ± 1279 | 14,1 ± 7,3 | 42 % |
| gamma_0.995 | 2430 ± 1298 | 12,5 ± 7,5 | 32 % |
| net_64_64 | 1933 ± 3230 | 10,7 ± 18,2 | 57 % |
| lr_1e-4 | 1710 ± 2509 | 9,4 ± 13,8 | 76 % |
| gamma_0.98 | 763 ± 225 | 4,3 ± 1,3 | 100 % |

Leitura:

- Pelo critério, fica a base. A `lr_1e-3`, a `net_400_300` e a `gamma_0.995` têm intervalos que se sobrepõem ao da base, por isso não podemos dizer que sejam piores; com a regra de desempate, fica também a base. Nenhuma delas teve uma seed melhor do que a melhor seed da base (3447).
- A `gamma_0.98` é a única claramente pior: as 3 seeds caem em todos os episódios, ao fim de cerca de 200 passos. A explicação mais provável é o horizonte de ~50 passos: o agente dá pouco peso ao bónus de estar de pé que perde ao cair, e prefere avançar a equilibrar-se. Não o verificámos diretamente.
- A `lr_1e-4` e a `net_64_64` têm intervalos enormes porque uma das seeds quase não aprendeu (681 e 774). Mostra a variância entre seeds descrita por Henderson et al. (2018) e é a razão para usarmos 5 seeds nos treinos finais.
- Verificação de reprodutibilidade: os treinos `variants/original` repetem a configuração e as seeds de `tuning/base` e deram exatamente os mesmos números, o que confirma que, em CPU, a mesma seed reproduz o mesmo treino.
