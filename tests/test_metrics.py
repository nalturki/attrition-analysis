import pandas as pd
import pytest
from src.metrics import attrition_rate, attrition_by_department, attrition_by_overtime, satisfaction_summary


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_satisfaction_rate_is_within_each_level():
    # Level 1: 2 of 2 left (100%). Level 4: 1 of 4 left (25%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0
    assert result.loc[4, "attrition_rate"] == 25.0


def test_satisfaction_with_no_leavers_shows_zero_not_blank():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2],
            "job_satisfaction": [3, 4],
            "attrition": ["No", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result["attrition_rate"]) == [0.0, 0.0]


def test_missing_employee_id_still_counts_in_headcount():
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3, 4],
            "department": ["Sales", "Sales", "Sales", "Sales"],
            "overtime": ["Yes", "Yes", "Yes", "Yes"],
            "attrition": ["Yes", "Yes", "No", "No"],
        }
    )
    dept = attrition_by_department(df)
    assert dept.loc[0, "employees"] == 4
    assert dept.loc[0, "attrition_rate"] == 50.0
    assert attrition_by_overtime(df).loc[0, "attrition_rate"] == 50.0


def test_attrition_rate_on_empty_data_gives_clear_error():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    with pytest.raises(ValueError, match="No employee records"):
        attrition_rate(df)
