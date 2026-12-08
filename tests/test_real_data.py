"""End-to-end check: load the real CSV, clean it, and compare every metric
with numbers counted by hand from data/employees.csv (30 employees, 13 leavers).

If the CSV is edited on purpose, update these expected numbers to match.
"""
from pathlib import Path

import pytest
from src.load_data import load_employee_data, clean_employee_data
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture(scope="module")
def employees():
    return clean_employee_data(load_employee_data(DATA_PATH))


def test_real_data_size(employees):
    assert len(employees) == 30
    assert (employees["attrition"] == "Yes").sum() == 13


def test_real_overall_rate(employees):
    # 13 of 30
    assert attrition_rate(employees) == 43.33


def test_real_department_rates(employees):
    result = attrition_by_department(employees).set_index("department")
    expected = {"Sales": 60.0, "Support": 60.0, "Operations": 40.0, "HR": 40.0, "IT": 40.0, "Finance": 20.0}
    assert result["attrition_rate"].to_dict() == expected
    assert (result["employees"] == 5).all()


def test_real_overtime_rates(employees):
    result = attrition_by_overtime(employees).set_index("overtime")
    assert result.loc["Yes", "employees"] == 13
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "employees"] == 17
    assert result.loc["No", "attrition_rate"] == 0.0


def test_real_income_by_attrition(employees):
    result = average_income_by_attrition(employees).set_index("attrition")
    # Leavers: 57,400 / 13.  Stayers: 107,300 / 17.
    assert result.loc["Yes", "avg_monthly_income"] == 4415.38
    assert result.loc["No", "avg_monthly_income"] == 6311.76


def test_real_satisfaction_rates(employees):
    result = satisfaction_summary(employees).set_index("job_satisfaction")
    assert result["total_employees"].to_dict() == {1: 2, 2: 11, 3: 9, 4: 8}
    assert result["attrition_rate"].to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}
