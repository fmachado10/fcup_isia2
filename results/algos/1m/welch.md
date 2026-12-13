| variant        | algo   | metric          |     mean |   baseline_mean |   difference |   p_value | significant   |
|:---------------|:-------|:----------------|---------:|----------------:|-------------:|----------:|:--------------|
| original       | td3    | original_return | 2657.44  |        3365.48  |    -708.035  |    0.2528 | False         |
| original       | ppo    | original_return | 1888.23  |        3365.48  |   -1477.25   |    0.0063 | True          |
| energy_penalty | td3    | original_return | 3373.63  |        2913.82  |     459.808  |    0.3913 | False         |
| energy_penalty | ppo    | original_return | 2146.08  |        2913.82  |    -767.744  |    0.3144 | False         |
| no_velocities  | td3    | original_return |  266.697 |         265.278 |       1.4192 |    0.9727 | False         |
| no_velocities  | ppo    | original_return |  808.688 |         265.278 |     543.41   |    0.1728 | False         |
| weak_knee      | td3    | original_return | 3340.43  |        2998.48  |     341.951  |    0.2398 | False         |
| weak_knee      | ppo    | original_return | 1945.47  |        2998.48  |   -1053.02   |    0.2878 | False         |