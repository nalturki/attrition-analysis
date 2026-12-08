import pandas as pd

# Headcounts use "size" (every row) rather than counting employee_id, so a row
# with a missing ID is still counted. Headcount and leavers then always come
# from the same rows, and a rate can never go above 100%.


def attrition_rate(df: pd.DataFrame) -> float:
    if len(df) == 0:
        raise ValueError("No employee records to analyze.")
    leavers = df[df["attrition"] == "Yes"]
    return round((len(leavers) / len(df)) * 100, 2)


def attrition_by_department(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("department").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.sort_values("attrition_rate", ascending=False).reset_index()


def attrition_by_overtime(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("overtime").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.reset_index()


def average_income_by_attrition(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("attrition")["monthly_income"]
        .mean()
        .round(2)
        .reset_index(name="avg_monthly_income")
    )


def satisfaction_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("job_satisfaction")
        .agg(total_employees=("attrition", "size"), leavers=("attrition", lambda s: (s == "Yes").sum()))
        .reset_index()
    )
    # Rate within each satisfaction level: leavers at that level / employees at that level.
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["total_employees"]) * 100, 2)
    return grouped.sort_values("job_satisfaction")
