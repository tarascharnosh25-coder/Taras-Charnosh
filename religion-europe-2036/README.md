# Religion in the Netherlands, 2036

Sociology homework "Religion in Europe, 2036": who will believe, belong and practise?

**Country:** Netherlands (5 EVS waves: 1981, 1990, 1999, 2008, 2017).
**Data:** EVS Trend File 1981-2017, GESIS ZA7503 v3.0.0, https://doi.org/10.4232/1.14021
(not included here: download it from GESIS; it is released for academic research and teaching).

## Run
```
pip install -r requirements.txt
python analysis.py path/to/ZA7503_v3-0-0.sav
```
Outputs appear in `results/`.

## Definitions (all adults 18+, weighted with S017)
| Dimension | Variable | Coding |
|---|---|---|
| Believing | F050 | believes in God = yes |
| Belonging | F024 | belongs to a religious denomination = yes |
| Practice | F028 | attends religious services at least monthly (answers 1-3) |

Cohorts are birth decades (<=1929 ... 1990s); cells with n < 30 are hidden.

## The system
1. Weighted shares by wave and by birth cohort x wave (tables 1-2, figures 1-2).
2. For each dimension, a weighted logistic model: `logit(p) = a + b*birth year + c*survey year`.
3. Forecast for year Y: apply the model to the age structure of the last observed wave (people of the same ages, born Y - age). Two scenarios: **trend continues** (period term moves to Y) and **cohort replacement only** (period term frozen at the last wave). Central value = midpoint of the two.
4. Range = the wider of (a) the 90% bootstrap interval (300 resamples, both scenarios pooled) and (b) central +/- the mean absolute back-cast error of that dimension.
5. Back-casts (table 3, figure 4): train on 1981-1999 and predict 2008 and 2017; train on 1981-2008 and predict 2017. Compared with a naive "no change" guess.

## Results
- `results/table1_by_wave.csv`, `table2_by_cohort_wave.csv`, `table3_backcast.csv`, `table4_forecast_2036.csv`
- `results/fig1..fig4*.png`
- `scenario.md`: one-page scenario for a general reader
- `MY_FORECAST.md`: my own forecast (written last)
- `AI_log.md`: AI-use log

## Limitations
- Linear cohort and period terms; age effects are absorbed into them (age, period and cohort cannot be separated).
- The 2036 age structure is assumed equal to 2017; immigration, which is changing the Dutch population, is not modelled.
- Back-casts are mixed: the model misses the 2008 plateau and the sharp 2008-2017 fall, and under-predicts belonging. The range is widened for this reason.
- Only five waves, so the trend line rests on five points.
