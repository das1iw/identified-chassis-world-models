# Tire-temperature comparison: matched controllers in Assetto Corsa

This file summarizes `step8_eval.json`. The release group contains controllers trained in the release model; the ref
group contains controllers trained in the reference model with tire temperature. Each pair uses the same car, circuit,
and seed.

| drive | group | resets | flying-lap median (s) | gate (release + members finish) | member share | randomized share | release error 3 s (m) | reference error 3 s (m) |
|---|---|---|---|---|---|---|---|---|
| step8_ref_s801 | ref | 0 | 117.41 | pass | 1.00 | 1.00 | 1.751 | 1.873 |
| step8_ref_s802 | ref | 0 | 118.04 | pass | 1.00 | 1.00 | 1.272 | 1.245 |
| step8_ref_s803 | ref | 0 | 118.98 | pass | 1.00 | 1.00 | 1.495 | 1.397 |
| step8_ref_s804 | ref | 0 | 116.87 | pass | 1.00 | 1.00 | 1.333 | 1.257 |
| step8_ref_s805 | ref | 0 | 120.02 | pass | 1.00 | 1.00 | 1.203 | 1.236 |
| step8_release_s801 | release | 0 | 119.37 | pass | 1.00 | 1.00 | 1.694 | 1.370 |
| step8_release_s802 | release | 0 | 117.24 | pass | 1.00 | 1.00 | 1.335 | 1.338 |
| step8_release_s803 | release | 0 | 117.69 | fail | 0.75 | 1.00 | 1.246 | 1.228 |
| step8_release_s804 | release | 0 | 116.23 | pass | 1.00 | 1.00 | 1.280 | 1.249 |
| step8_release_s805 | release | 0 | 115.79 | fail | 0.88 | 1.00 | 1.358 | 1.302 |

| group | drives | share with a reset | mean resets | flying-lap median (s) | mean member share |
|---|---|---|---|---|---|
| ref | 5 | 0.00 | 0.00 | 118.04 | 1.00 |
| release | 5 | 0.00 | 0.00 | 117.24 | 0.93 |

Pairwise differences (reference minus release), matched by car, circuit, and seed:

| car | circuit | seed | resets | flying-lap median (s) |
|---|---|---|---|---|
| gt3 | monza | 801 | +0 | -1.96 |
| gt3 | monza | 802 | +0 | 0.80 |
| gt3 | monza | 803 | +0 | 1.29 |
| gt3 | monza | 804 | +0 | 0.64 |
| gt3 | monza | 805 | +0 | 4.23 |
