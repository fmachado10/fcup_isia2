| variant        | algo   | metric          |     mean |   baseline_mean |   difference |   p_value | significant   |
|:---------------|:-------|:----------------|---------:|----------------:|-------------:|----------:|:--------------|
| original       | td3    | original_return | 1496.71  |        3099.14  |   -1602.44   |    0.001  | True          |
| original       | ppo    | original_return | 1456.68  |        3099.14  |   -1642.47   |    0.0081 | True          |
| energy_penalty | td3    | original_return | 2387.63  |        2355.86  |      31.7724 |    0.9341 | False         |
| energy_penalty | ppo    | original_return | 1080.13  |        2355.86  |   -1275.73   |    0.0076 | True          |
| no_velocities  | td3    | original_return |  200.335 |         265.399 |     -65.0647 |    0.1404 | False         |
| no_velocities  | ppo    | original_return |  394.574 |         265.399 |     129.175  |    0.1618 | False         |
| weak_knee      | td3    | original_return |  813.628 |        1747.14  |    -933.511  |    0.0206 | True          |
| weak_knee      | ppo    | original_return | 2424.9   |        1747.14  |     677.758  |    0.0145 | True          |