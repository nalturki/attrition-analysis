import pandas as pd
import pytest
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


def sample_employees():
    """Six employees, small enough to check every answer by hand.

    id  department  overtime  satisfaction  income  left?
    1   Sales       Yes       1             3000    Yes
    2   Sales       Yes       2             4000    Yes
    3   Sales       No        3             5000    No
    4   HR          No        4             7000    No
    5   HR          No        3             3500    Yes
    6   HR          Yes       4             9000    No

    Expected results:
    - Overall: 3 of 6 left = 50%
    - Sales: 2 of 3 = 66.67%   HR: 1 of 3 = 33.33%
    - Overtime Yes: 2 of 3 = 66.67%   Overtime No: 1 of 3 = 33.33%
    - Satisfaction 1: 1 of 1 = 100%   2: 1 of 1 = 100%
      3: 1 of 2 = 50%                 4: 0 of 2 = 0%
    - Average income: leavers (3000+4000+3500)/3 = 3500
                      stayers (5000+7000+9000)/3 = 7000
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR"],
            "overtime": ["Yes", "Yes", "No", "No", "No", "Yes"],
            "job_satisfaction": [1, 2, 3, 4, 3, 4],
            "monthly_income": [3000, 4000, 5000, 7000, 3500, 9000],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No"],
        }
    )


def employees_with_attrition(values):
    """A minimal table with only the columns attrition_rate needs."""
    return pd.DataFrame({"employee_id": range(1, len(values) + 1), "attrition": values})


# ---------------------------------------------------------------------------
# attrition_rate: percent of all employees who left
# ---------------------------------------------------------------------------

def test_attrition_rate_on_sample():
    assert attrition_rate(sample_employees()) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    # 1 of 3 = 33.333...%
    assert attrition_rate(employees_with_attrition(["Yes", "No", "No"])) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves():
    assert attrition_rate(employees_with_attrition(["No", "No"])) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    assert attrition_rate(employees_with_attrition(["Yes", "Yes"])) == 100.0


def test_attrition_rate_on_empty_data_gives_clear_error():
    with pytest.raises(ValueError, match="No employee records"):
        attrition_rate(employees_with_attrition([]))


# ---------------------------------------------------------------------------
# attrition_by_department: rate within each department
# ---------------------------------------------------------------------------

def test_department_columns():
    result = attrition_by_department(sample_employees())
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_department_counts_and_rates():
    result = attrition_by_department(sample_employees()).set_index("department")
    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 66.67
    assert result.loc["HR", "employees"] == 3
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 33.33


def test_department_sorted_highest_rate_first():
    result = attrition_by_department(sample_employees())
    assert list(result["department"]) == ["Sales", "HR"]


def test_missing_employee_id_still_counts_in_headcount():
    df = sample_employees()
    df.loc[0, "employee_id"] = None
    result = attrition_by_department(df).set_index("department")
    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "attrition_rate"] == 66.67


# ---------------------------------------------------------------------------
# attrition_by_overtime: rate for employees with and without overtime
# ---------------------------------------------------------------------------

def test_overtime_columns():
    result = attrition_by_overtime(sample_employees())
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_overtime_counts_and_rates():
    result = attrition_by_overtime(sample_employees()).set_index("overtime")
    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 2
    assert result.loc["Yes", "attrition_rate"] == 66.67
    assert result.loc["No", "employees"] == 3
    assert result.loc["No", "leavers"] == 1
    assert result.loc["No", "attrition_rate"] == 33.33


# ---------------------------------------------------------------------------
# average_income_by_attrition: average pay of leavers vs stayers
# ---------------------------------------------------------------------------

def test_income_columns():
    result = average_income_by_attrition(sample_employees())
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_income_averages():
    result = average_income_by_attrition(sample_employees()).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 3500.0
    assert result.loc["No", "avg_monthly_income"] == 7000.0


def test_income_average_rounds_to_two_decimals():
    df = pd.DataFrame({"attrition": ["Yes", "Yes", "Yes"], "monthly_income": [1000, 1000, 1001]})
    result = average_income_by_attrition(df)
    assert result.loc[0, "avg_monthly_income"] == 1000.33


# ---------------------------------------------------------------------------
# satisfaction_summary: rate within each job satisfaction level
# ---------------------------------------------------------------------------

def test_satisfaction_columns():
    result = satisfaction_summary(sample_employees())
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_rate_is_within_each_level():
    result = satisfaction_summary(sample_employees()).set_index("job_satisfaction")
    assert list(result["total_employees"]) == [1, 1, 2, 2]
    assert list(result["leavers"]) == [1, 1, 1, 0]
    assert list(result["attrition_rate"]) == [100.0, 100.0, 50.0, 0.0]


def test_satisfaction_sorted_lowest_to_highest():
    result = satisfaction_summary(sample_employees())
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


def test_satisfaction_with_no_leavers_shows_zero_not_blank():
    df = sample_employees().assign(attrition="No")
    result = satisfaction_summary(df)
    assert list(result["attrition_rate"]) == [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Checks that apply to every breakdown
# ---------------------------------------------------------------------------

BREAKDOWNS = [
    (attrition_by_department, "employees"),
    (attrition_by_overtime, "employees"),
    (satisfaction_summary, "total_employees"),
]


@pytest.mark.parametrize("breakdown, headcount_column", BREAKDOWNS)
def test_breakdown_groups_add_up_to_company_totals(breakdown, headcount_column):
    # Every employee belongs to exactly one group, so the groups must add up
    # to the whole company: 6 employees, 3 leavers.
    result = breakdown(sample_employees())
    assert result[headcount_column].sum() == 6
    assert result["leavers"].sum() == 3


@pytest.mark.parametrize("breakdown, headcount_column", BREAKDOWNS)
def test_breakdown_rates_match_their_own_counts(breakdown, headcount_column):
    # Each rate must equal leavers / employees in the same row, and be 0-100%.
    result = breakdown(sample_employees())
    expected = (result["leavers"] / result[headcount_column] * 100).round(2)
    assert list(result["attrition_rate"]) == list(expected)
    assert result["attrition_rate"].between(0, 100).all()


@pytest.mark.parametrize(
    "metric",
    [attrition_rate, attrition_by_department, attrition_by_overtime, average_income_by_attrition, satisfaction_summary],
)
def test_metrics_do_not_change_the_input_data(metric):
    df = sample_employees()
    before = df.copy()
    metric(df)
    pd.testing.assert_frame_equal(df, before)
