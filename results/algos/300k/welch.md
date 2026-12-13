| variant        | algo   | metric          |     mean |   baseline_mean |   difference |   p_value | significant   |
|:---------------|:-------|:----------------|---------:|----------------:|-------------:|----------:|:--------------|
| original       | td3    | original_return | 1768.55  |         3148.68 |   -1380.13   |    0.0232 | True          |
| original       | ppo    | original_return | 1546.19  |         3148.68 |   -1602.49   |    0.1141 | False         |
| energy_penalty | td3    | original_return | 2352.83  |         1999.42 |     353.405  |    0.3583 | False         |
| energy_penalty | ppo    | original_return | 1085.09  |         1999.42 |    -914.331  |    0.0064 | True          |
| no_velocities  | td3    | original_return |  241.217 |          261.69 |     -20.4729 |    0.7029 | False         |
| no_velocities  | ppo    | original_return |  423.964 |          261.69 |     162.274  |    0.3469 | False         |
| weak_knee      | td3    | original_return |  704.803 |         1840.66 |   -1135.85   |    0.0347 | False         |
| weak_knee      | ppo    | original_return | 2551.29  |         1840.66 |     710.63   |    0.04   | False         |