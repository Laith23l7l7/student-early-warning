from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run(passed, grade):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    inputs = {n.label: n for n in at.number_input}
    inputs["Units passed"].set_value(passed)
    inputs["Average grade (0-20)"].set_value(grade)
    at.button[0].click().run()
    assert not at.exception
    return at


def test_failing_student_has_higher_risk():
    risk = [float(run(p, g).metric[0].value.strip("%")) for p, g in [(0, 0.0), (6, 15.0)]]
    assert risk[0] > risk[1]


def test_impossible_input_is_rejected():
    assert "cannot be more" in run(7, 12.0).error[0].value


def test_csv_upload():
    from src.config import FEATURES
    from src.data import load_train

    csv = load_train()[0][FEATURES].head(5)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.file_uploader[0].upload("students.csv", csv.to_csv(index=False).encode(), "text/csv").run()
    assert not at.exception and not at.error
    table = at.dataframe[0].value
    assert len(table) == 5 and table["dropout_risk"].between(0, 1).all()
    at.file_uploader[0].upload("bad.csv", b"age\n20\n", "text/csv").run()
    assert "Missing columns" in at.error[0].value
