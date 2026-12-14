| variant        | algo   | metric          |     mean |   baseline_mean |   difference |   p_value | significant   |
|:---------------|:-------|:----------------|---------:|----------------:|-------------:|----------:|:--------------|
| original       | td3    | original_return | 2645.36  |         3285.93 |    -640.571  |    0.1151 | False         |
| original       | ppo    | original_return | 1949.45  |         3285.93 |   -1336.48   |    0.0049 | True          |
| energy_penalty | td3    | original_return | 3191.31  |         3079.39 |     111.913  |    0.7319 | False         |
| energy_penalty | ppo    | original_return | 2298.29  |         3079.39 |    -781.099  |    0.0998 | False         |
| no_velocities  | td3    | original_return |  254.254 |          275.27 |     -21.0168 |    0.4563 | False         |
| no_velocities  | ppo    | original_return |  707.519 |          275.27 |     432.248  |    0.0503 | False         |
| weak_knee      | td3    | original_return | 3287.72  |         3111.37 |     176.345  |    0.265  | False         |
| weak_knee      | ppo    | original_return | 2054.73  |         3111.37 |   -1056.64   |    0.0599 | False         |