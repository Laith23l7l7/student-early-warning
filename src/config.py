"""All project-wide decisions live here, so they are easy to find and change."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "data.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

SEED = 42
TEST_SIZE = 0.20
N_SPLITS = 5

# Cost of errors (an ASSUMPTION, to be justified in the report):
# missing a student who drops out is 5x worse than one unnecessary meeting.
COST_FN = 5
COST_FP = 1

# Original CSV name -> (short name used in code, description)
COLUMNS = {
    "Marital status": ("marital_status", "Marital status code"),
    "Application mode": ("application_mode", "Admission route code"),
    "Application order": ("application_order", "Preference order of this course (0 = first choice)"),
    "Course": ("course", "Degree programme code"),
    "Daytime/evening attendance": ("daytime", "1 = daytime, 0 = evening"),
    "Previous qualification": ("prev_qualification", "Previous qualification code"),
    "Previous qualification (grade)": ("prev_qualification_grade", "Previous qualification grade, 0-200"),
    "Nacionality": ("nationality", "Nationality code"),
    "Mother's qualification": ("mother_qualification", "Mother's qualification code"),
    "Father's qualification": ("father_qualification", "Father's qualification code"),
    "Mother's occupation": ("mother_occupation", "Mother's occupation code"),
    "Father's occupation": ("father_occupation", "Father's occupation code"),
    "Admission grade": ("admission_grade", "Admission grade, 0-200"),
    "Displaced": ("displaced", "1 = displaced student"),
    "Educational special needs": ("special_needs", "1 = has special educational needs"),
    "Debtor": ("debtor", "1 = has debts to the institution (recording date undocumented)"),
    "Tuition fees up to date": ("tuition_up_to_date", "1 = fees paid (recording date undocumented)"),
    "Gender": ("gender", "1 = male, 0 = female"),
    "Scholarship holder": ("scholarship", "1 = holds a scholarship"),
    "Age at enrollment": ("age", "Age at enrolment"),
    "International": ("international", "1 = international student"),
    "Curricular units 1st sem (credited)": ("s1_credited", "Semester 1 units credited"),
    "Curricular units 1st sem (enrolled)": ("s1_enrolled", "Semester 1 units enrolled"),
    "Curricular units 1st sem (evaluations)": ("s1_evaluations", "Semester 1 number of evaluations"),
    "Curricular units 1st sem (approved)": ("s1_approved", "Semester 1 units passed"),
    "Curricular units 1st sem (grade)": ("s1_grade", "Semester 1 average grade, 0-20"),
    "Curricular units 1st sem (without evaluations)": ("s1_no_evaluation", "Semester 1 units without evaluation"),
    "Curricular units 2nd sem (credited)": ("s2_credited", "Semester 2 units credited"),
    "Curricular units 2nd sem (enrolled)": ("s2_enrolled", "Semester 2 units enrolled"),
    "Curricular units 2nd sem (evaluations)": ("s2_evaluations", "Semester 2 number of evaluations"),
    "Curricular units 2nd sem (approved)": ("s2_approved", "Semester 2 units passed"),
    "Curricular units 2nd sem (grade)": ("s2_grade", "Semester 2 average grade, 0-20"),
    "Curricular units 2nd sem (without evaluations)": ("s2_no_evaluation", "Semester 2 units without evaluation"),
    "Unemployment rate": ("unemployment", "Unemployment rate, %"),
    "Inflation rate": ("inflation", "Inflation rate, %"),
    "GDP": ("gdp", "GDP indicator"),
}

# The prediction is made at the END OF SEMESTER 1.
CATEGORICAL = ["marital_status", "application_mode", "course", "prev_qualification"]
NUMERIC = [
    "application_order", "daytime", "prev_qualification_grade", "admission_grade",
    "displaced", "special_needs", "scholarship", "age",
    "s1_credited", "s1_enrolled", "s1_evaluations", "s1_approved", "s1_grade", "s1_no_evaluation",
    "unemployment", "inflation", "gdp",
]
FEATURES = CATEGORICAL + NUMERIC

# Excluded groups. Experiment 0 measures what each exclusion costs.
SEMESTER2 = ["s2_credited", "s2_enrolled", "s2_evaluations", "s2_approved", "s2_grade", "s2_no_evaluation"]
FINANCE = ["debtor", "tuition_up_to_date"]
PERSONAL_NUM = ["gender", "international"]
PERSONAL_CAT = ["nationality", "mother_qualification", "father_qualification",
                "mother_occupation", "father_occupation"]
