# Data dictionary

Statistics are computed on the training set only.

| feature | description | type | used | missing | unique | min | median | max | iqr_outliers |
|---|---|---|---|---|---|---|---|---|---|
| marital_status | Marital status code | code | True | 0 | 6 | 1.0 | 1.0 | 6.0 |  |
| application_mode | Admission route code | code | True | 0 | 18 | 1.0 | 17.0 | 57.0 |  |
| application_order | Preference order of this course (0 = first choice) | number | True | 0 | 8 | 0.0 | 1.0 | 9.0 | 428 |
| course | Degree programme code | code | True | 0 | 17 | 33.0 | 9238.0 | 9991.0 |  |
| daytime | 1 = daytime, 0 = evening | number | True | 0 | 2 | 0.0 | 1.0 | 1.0 |  |
| prev_qualification | Previous qualification code | code | True | 0 | 16 | 1.0 | 1.0 | 43.0 |  |
| prev_qualification_grade | Previous qualification grade, 0-200 | number | True | 0 | 98 | 95.0 | 133.1 | 190.0 | 132 |
| nationality | Nationality code | code | False | 0 | 19 | 1.0 | 1.0 | 109.0 |  |
| mother_qualification | Mother's qualification code | code | False | 0 | 27 | 1.0 | 19.0 | 44.0 |  |
| father_qualification | Father's qualification code | code | False | 0 | 31 | 1.0 | 19.0 | 44.0 |  |
| mother_occupation | Mother's occupation code | code | False | 0 | 31 | 0.0 | 5.0 | 194.0 |  |
| father_occupation | Father's occupation code | code | False | 0 | 43 | 0.0 | 7.0 | 195.0 |  |
| admission_grade | Admission grade, 0-200 | number | True | 0 | 588 | 95.0 | 126.0 | 190.0 | 109 |
| displaced | 1 = displaced student | number | True | 0 | 2 | 0.0 | 1.0 | 1.0 |  |
| special_needs | 1 = has special educational needs | number | True | 0 | 2 | 0.0 | 0.0 | 1.0 |  |
| debtor | 1 = has debts to the institution (recording date undocumented) | number | False | 0 | 2 | 0.0 | 0.0 | 1.0 |  |
| tuition_up_to_date | 1 = fees paid (recording date undocumented) | number | False | 0 | 2 | 0.0 | 1.0 | 1.0 |  |
| gender | 1 = male, 0 = female | number | False | 0 | 2 | 0.0 | 0.0 | 1.0 |  |
| scholarship | 1 = holds a scholarship | number | True | 0 | 2 | 0.0 | 0.0 | 1.0 |  |
| age | Age at enrolment | number | True | 0 | 45 | 17.0 | 20.0 | 62.0 | 340 |
| international | 1 = international student | number | False | 0 | 2 | 0.0 | 0.0 | 1.0 |  |
| s1_credited | Semester 1 units credited | number | True | 0 | 21 | 0.0 | 0.0 | 20.0 | 467 |
| s1_enrolled | Semester 1 units enrolled | number | True | 0 | 23 | 0.0 | 6.0 | 26.0 | 329 |
| s1_evaluations | Semester 1 number of evaluations | number | True | 0 | 35 | 0.0 | 8.0 | 45.0 | 123 |
| s1_approved | Semester 1 units passed | number | True | 0 | 23 | 0.0 | 5.0 | 26.0 | 134 |
| s1_grade | Semester 1 average grade, 0-20 | number | True | 0 | 685 | 0.0 | 12.333333333333334 | 18.0 | 592 |
| s1_no_evaluation | Semester 1 units without evaluation | number | True | 0 | 10 | 0.0 | 0.0 | 12.0 | 235 |
| s2_credited | Semester 2 units credited | number | False | 0 | 19 | 0.0 | 0.0 | 19.0 | 422 |
| s2_enrolled | Semester 2 units enrolled | number | False | 0 | 21 | 0.0 | 6.0 | 23.0 | 284 |
| s2_evaluations | Semester 2 number of evaluations | number | False | 0 | 30 | 0.0 | 8.0 | 33.0 | 88 |
| s2_approved | Semester 2 units passed | number | False | 0 | 20 | 0.0 | 5.0 | 20.0 | 35 |
| s2_grade | Semester 2 average grade, 0-20 | number | False | 0 | 667 | 0.0 | 12.221428571428572 | 18.571428571428573 | 710 |
| s2_no_evaluation | Semester 2 units without evaluation | number | False | 0 | 10 | 0.0 | 0.0 | 12.0 | 215 |
| unemployment | Unemployment rate, % | number | True | 0 | 10 | 7.6 | 11.1 | 16.2 | 0 |
| inflation | Inflation rate, % | number | True | 0 | 9 | -0.8 | 1.4 | 3.7 | 0 |
| gdp | GDP indicator | number | True | 0 | 10 | -4.06 | 0.32 | 3.51 | 0 |
