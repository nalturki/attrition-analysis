import pandas as pd
import pytest
from src.load_data import clean_employee_data


def make_employees(attrition, overtime=None):
    count = len(attrition)
    return pd.DataFrame(
        {
            "employee_id": list(range(1, count + 1)),
            "department": ["HR"] * count,
            "age": [30] * count,
            "monthly_income": [5000] * count,
            "job_satisfaction": [3] * count,
            "overtime": overtime or ["No"] * count,
            "travel_frequency": ["Rarely"] * count,
            "years_at_company": [2] * count,
            "attrition": attrition,
        }
    )


def test_attrition_spellings_become_yes_or_no():
    df = make_employees([" yes", "Y", "NO", "n"])
    cleaned = clean_employee_data(df)
    assert list(cleaned["attrition"]) == ["Yes", "Yes", "No", "No"]


def test_blank_attrition_is_reported_not_counted_as_stayed():
    df = make_employees(["Yes", None, "No"])
    with pytest.raises(ValueError, match=r"employee_id\(s\): \[2\]"):
        clean_employee_data(df)


def test_unrecognized_attrition_is_reported():
    df = make_employees(["Yes", "Maybe"])
    with pytest.raises(ValueError, match=r"employee_id\(s\): \[2\]"):
        clean_employee_data(df)


def test_overtime_capitalization_is_standardized():
    df = make_employees(["Yes", "No", "No", "No"], overtime=["Yes", "yes", "NO", " no "])
    cleaned = clean_employee_data(df)
    assert sorted(cleaned["overtime"].unique()) == ["No", "Yes"]


def test_department_names_keep_their_capitalization():
    df = make_employees(["Yes", "No"])
    cleaned = clean_employee_data(df)
    assert list(cleaned["department"]) == ["HR", "HR"]


def test_missing_required_column_is_reported():
    df = make_employees(["Yes", "No"]).drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_blanks_are_filled_with_documented_defaults():
    df = make_employees(["Yes", "No", "No"])
    df["monthly_income"] = [1000, None, 5000]
    df.loc[0, "department"] = None
    df.loc[0, "overtime"] = None
    df.loc[0, "travel_frequency"] = None
    df.loc[0, "job_satisfaction"] = None
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Unknown"
    assert cleaned.loc[0, "overtime"] == "No"
    assert cleaned.loc[0, "travel_frequency"] == "Rarely"
    assert cleaned.loc[0, "job_satisfaction"] == 3
    assert cleaned.loc[1, "monthly_income"] == 3000  # median of 1000 and 5000


def test_cleaning_does_not_change_the_original_data():
    df = make_employees([" yes", "NO"])
    before = df.copy()
    clean_employee_data(df)
    pd.testing.assert_frame_equal(df, before)
