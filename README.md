# Firm size and compensated occupational injury outcomes in South Korea, 2017-2024

Analysis code only. No microdata or result tables are distributed.

- `analysis.py` cohort definition, TMLE, causal forest, prediction models and audits
- `p7_causal_ml_utils.py` estimator functions
- `figures.py` figures from the result files

Data: Industrial Accident Statistics (Ministry of Employment and Labor, KOSHA), obtained
through Statistics Korea MDIS (https://mdis.kostat.go.kr) under its terms of use.

```
export MDIS_INJURY_PARQUET=/path/to/merged.parquet
python analysis.py
python figures.py
```

Requires Python 3 with numpy, pandas, pyarrow, scipy, statsmodels, scikit-learn and matplotlib. MIT licence.
