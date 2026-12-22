"""Run with: python -m streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import COST_FN, COST_FP  # noqa: E402

COURSES = {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design", 8014: "Social Service (evening)",
           9003: "Agronomy", 9070: "Communication Design", 9085: "Veterinary Nursing", 9119: "Informatics Engineering",
           9130: "Equinculture", 9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
           9556: "Oral Hygiene", 9670: "Advertising and Marketing Management", 9773: "Journalism and Communication",
           9853: "Basic Education", 9991: "Management (evening)"}
MARITAL = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced", 5: "Facto union", 6: "Legally separated"}

st.set_page_config(page_title="Student early warning", layout="wide")
st.title("Student early-warning support")
st.write("Estimates dropout risk at the **end of semester 1**, to help an academic advisor decide whom to contact.")

path = ROOT / "models" / "final_model.joblib"
if not path.exists():
    st.error("No trained model found. Run: python -m src.final_eval")
    st.stop()
bundle = joblib.load(path)
threshold, base, codes = bundle["threshold"], bundle["defaults"], bundle["codes"]


def predict(df):
    p = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    return p, p >= threshold


one, many = st.tabs(["One student", "CSV file"])
with one:
    with st.form("student"):
        a, b, c = st.columns(3)
        v = dict(base)
        with a:
            st.subheader("Semester 1")
            v["s1_enrolled"] = st.number_input("Units enrolled", 0, 26, 6)
            v["s1_approved"] = st.number_input("Units passed", 0, 26, 5)
            v["s1_evaluations"] = st.number_input("Evaluations taken", 0, 45, 8)
            v["s1_grade"] = st.number_input("Average grade (0-20)", 0.0, 20.0, 12.0)
            v["s1_no_evaluation"] = st.number_input("Units without evaluation", 0, 26, 0)
            v["s1_credited"] = st.number_input("Units credited", 0, 26, 0)
        with b:
            st.subheader("Admission")
            v["course"] = st.selectbox("Course", codes["course"], format_func=lambda x: COURSES.get(x, str(x)))
            v["application_mode"] = st.selectbox("Application mode (code)", codes["application_mode"])
            v["application_order"] = st.number_input("Preference order (0 = first)", 0, 9, 1)
            v["admission_grade"] = st.number_input("Admission grade (0-200)", 0.0, 200.0, 126.0)
            v["prev_qualification"] = st.selectbox("Previous qualification (code)", codes["prev_qualification"])
            v["prev_qualification_grade"] = st.number_input("Previous qualification grade (0-200)", 0.0, 200.0, 133.0)
        with c:
            st.subheader("Student")
            v["age"] = st.number_input("Age at enrolment", 17, 80, 20)
            v["marital_status"] = st.selectbox("Marital status", codes["marital_status"], format_func=lambda x: MARITAL.get(x, str(x)))
            v["scholarship"] = int(st.checkbox("Scholarship holder"))
            v["displaced"] = int(st.checkbox("Displaced"))
            v["special_needs"] = int(st.checkbox("Special educational needs"))
            v["daytime"] = int(st.checkbox("Daytime attendance", value=True))
        submitted = st.form_submit_button("Estimate risk", type="primary")
    if submitted:
        if v["s1_approved"] > v["s1_enrolled"]:
            st.error("Units passed cannot be more than units enrolled.")
        else:
            p, flag = predict(pd.DataFrame([v]))
            st.metric("Estimated dropout risk", f"{p[0]:.0%}")
            if flag[0]:
                st.warning(f"Suggested action: contact the student (risk is at or above the {threshold:.0%} threshold).")
            else:
                st.success(f"No contact suggested (risk is below the {threshold:.0%} threshold).")
            outside = [f for f, (lo, hi) in bundle["ranges"].items() if not lo <= v[f] <= hi]
            if outside:
                st.info("Outside the range seen in training, so less reliable: " + ", ".join(outside))
    st.caption("Unemployment, inflation and GDP are set to the training median.")

with many:
    st.write("Upload a CSV with these columns. Empty cells are allowed, and are filled with typical values.")
    st.code(",".join(bundle["features"]))
    up = st.file_uploader("CSV file", type="csv")
    if up:
        try:
            df = pd.read_csv(up)
            missing = [f for f in bundle["features"] if f not in df]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                p, flag = predict(df)
                st.dataframe(df.assign(dropout_risk=p.round(3), contact=flag).sort_values("dropout_risk", ascending=False))
        except ValueError as e:
            st.error(f"Could not read this file: {e}")

with st.expander("Limitations", expanded=True):
    st.markdown(f"""
- The score was calibrated on students of one Portuguese institution. It is **not a reliable probability** for other universities.
- The low threshold ({threshold:.0%}) assumes a missed dropout costs {COST_FN / COST_FP:.0f}x an unnecessary contact, so false alarms are expected.
- Use it only to offer support, never to punish or exclude. A person makes the decision.
- It finds patterns, not causes. Model: {bundle['name']}.
""")
