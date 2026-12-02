# Registo de hiperparâmetros

O enunciado pede que as alterações aos hiperparâmetros fiquem documentadas, com a razão
de cada uma. Cada linha é uma decisão; a justificação completa da afinação está em
[plano.md](plano.md), secção 5.

| Data | Alteração | Razão | Resultado |
|---|---|---|---|
| 2026-12-02 | Configuração base em `configs/sac.toml`: valores por omissão do SB3, com `learning_starts = 10000` | Ponto de partida conhecido, que segue o artigo do SAC e o RL Baselines3 Zoo | Treino de teste com 30 mil passos: o pipeline funciona e corre a ~64 passos/s |
| 2026-12-02 | `torch.set_num_threads(1)` em cada treino | Medido: 64 passos/s com 1 thread e 75 com 4; 6 treinos de 1 thread em paralelo rendem muito mais do que 1 de 4 | Aplicado em `train.py` e `run_experiments.py`. Com 6 em paralelo: ~41 passos/s cada, ~250 no total |
| 2026-12-02 | Afinação lançada: `learning_rate` (1e-4, 1e-3), `gamma` (0.98, 0.995), `net_arch` ([64, 64], [400, 300]), 3 seeds, 300 mil passos | Um hiperparâmetro de cada vez em relação à base (plano.md, secção 5) | Por preencher, a partir de `results/tuning/summary.md` |
