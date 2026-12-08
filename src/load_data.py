import pandas as pd

REQUIRED_COLUMNS = [
    "employee_id",
    "department",
    "age",
    "monthly_income",
    "job_satisfaction",
    "overtime",
    "travel_frequency",
    "years_at_company",
    "attrition",
]

# Spellings of the attrition column that we accept, after trimming spaces and
# capitalizing (so "yes", " YES " and "Yes" all become "Yes").
ATTRITION_VALUES = {
    "Yes": "Yes",
    "Y": "Yes",
    "True": "Yes",
    "1": "Yes",
    "No": "No",
    "N": "No",
    "False": "No",
    "0": "No",
}


def load_employee_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_employee_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    cleaned = df.copy()
    cleaned["department"] = cleaned["department"].fillna("Unknown").str.strip()
    # .str.title() makes "yes", "YES" and "Yes" one group instead of three.
    # (Department is not title-cased, so names like "HR" and "IT" stay as they are.)
    cleaned["overtime"] = cleaned["overtime"].fillna("No").str.strip().str.title()
    cleaned["travel_frequency"] = cleaned["travel_frequency"].fillna("Rarely").str.strip().str.title()

    # Turn common spellings into "Yes"/"No". Anything else (including blanks) is
    # reported as an error instead of being silently counted as "stayed".
    attrition_text = cleaned["attrition"].astype("string").str.strip().str.title()
    cleaned["attrition"] = attrition_text.map(ATTRITION_VALUES)
    unrecognized = cleaned["attrition"].isna()
    if unrecognized.any():
        bad_ids = cleaned.loc[unrecognized, "employee_id"].tolist()
        raise ValueError(f"Missing or unrecognized attrition value for employee_id(s): {bad_ids}")

    cleaned["job_satisfaction"] = cleaned["job_satisfaction"].fillna(3)
    cleaned["monthly_income"] = cleaned["monthly_income"].fillna(cleaned["monthly_income"].median())
    return cleaned
