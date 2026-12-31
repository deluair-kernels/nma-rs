# Empirical inputs

Verified 2026-12-31. Counts exclude headers. SHA-256 covers the exact committed bytes.

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| data/cms_hcris_fy2024_sth.csv | 2977 | 18 | 610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3 |
| data/diabetes.csv | 101766 | 6 | e364f343ca51085bd54a292e57dbc90d81f17162913a28f834de072e05e582c5 |
| benchmarks/smoking.csv | 26 | 5 | 038020846e9538cf120ac0dcbed3f9b541a2644b2ac1f6c3d7a84a8792a5c7f2 |

## US hospital cost reports

VERIFIED against the supplied FY2024 extract in the staging directory (`sota-data/cms_hcris_fy2024_sth.csv`). Copied byte for byte. [CMS HCRIS hospital cost reports, form 2552-10](https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports/hospital-2552-2010-form) are the underlying series. The benchmark checks unique report numbers and recomputes `alos` as `ip_days / discharges` for each report. COULD NOT CONFIRM the original quarterly release, hospital selection or indicator construction from the supplied file. Results describe this extract alone and use the supplied indicator codes.

## Diabetes encounters

VERIFIED against Clore, Cios, DeShazo and Strack (2014), [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Source ZIP](https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip) SHA-256 `f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a`. The member `diabetic_data.csv` has 101,766 records, 50 fields and SHA-256 `0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97`.

The projection retains every encounter in file order. Replace `patient_nbr` with zero-based first-occurrence codes (`cluster`, 71,518 groups). Set `diabetes_med` to 1 for `diabetesMed=Yes` and 0 for No. Set `readmit_lt30` to 1 for `readmitted=<30` and 0 for >30 or NO. Copy `time_in_hospital` (days), `num_medications` and `number_inpatient` unchanged. Write the six fields in this order with LF line endings. No encounter ID or original patient number is included.

## Nicotine gum

VERIFIED against the repository input and [HSAUR variable definitions](https://vincentarelbundock.github.io/Rdatasets/doc/HSAUR/smoking.html). The [Rdatasets CSV](https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/HSAUR/smoking.csv) is attributed by HSAUR to Silagy (2003). Each row contains the study label, treated quitters and total, then control quitters and total. Follow-up is at least six months. The repository snapshot is unchanged.
