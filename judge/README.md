# judge

Grades predicted company fields against ground truth.

- `config.yaml` — The settings the grader reads: the US metro rules for headquarters, the model judge's name, effort and question for industry and headquarters, and whether an open band such as `10001+` holds larger counts.
- `grader.py` — Decides pass or fail for each field and computes 95% confidence intervals.
- `tiers.py` — Success rate per setup and statistical tiers from a paired bootstrap over the companies, read from a graded run.
- `places.json` — ISO country names and codes, and city names with their alternate spellings (every city above 15,000 people in [GeoNames](https://www.geonames.org), CC BY 4.0), so spelling variants of one city match.
- `metros.json` — US metro-area lookup built from US Census Bureau data (CBSA delineation, places by county, ACS population), so suburbs and core cities in the same metro match. Both files list the sources and sha256 of their inputs.
- `build_metros.py` — Rebuilds `metros.json` from its three Census files: `python -m judge.build_metros DIR`.
- `test_hq.py` — Offline checks of the headquarters grader: `python -m unittest judge.test_hq`.
