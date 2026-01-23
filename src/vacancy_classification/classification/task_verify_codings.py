"""Tasks for verifying vacancy coding outputs."""

import pandas as pd

from vacancy_classification.config import BLD


def _find_missing_values(df):
    """Identify cells with missing values.

    Args:
        df: DataFrame to check.

    Returns:
        List of (row_index, column_name) tuples for missing cells.

    """
    missing = []
    for col in df.columns:
        for idx, value in df[col].items():
            if pd.isna(value):
                missing.append((idx, col))
    return missing


def _find_invalid_values(df, valid_values):
    """Identify cells with values outside the valid set.

    Args:
        df: DataFrame to check.
        valid_values: Set of acceptable values.

    Returns:
        List of (row_index, column_name, value) tuples for invalid cells.

    """
    invalid = []
    for col in df.columns:
        for idx, value in df[col].items():
            if not pd.isna(value) and value not in valid_values:
                invalid.append((idx, col, value))
    return invalid


def _format_error_report(missing, invalid):
    """Format validation errors into a human-readable report.

    Args:
        missing: List of (row, col) tuples for missing values.
        invalid: List of (row, col, value) tuples for invalid values.

    Returns:
        String report of all errors, or success message if none.

    """
    errors = []
    for idx, col in missing:
        errors.append(f"Row {idx}, column '{col}': Missing value")
    for idx, col, value in invalid:
        errors.append(f"Row {idx}, column '{col}': Invalid value '{value}'")

    if errors:
        return "Issues found in vacancy codings:\n" + "\n".join(errors)
    return "All vacancy codings are valid."


def verify_codings(df, valid_values):
    """Verify all values in DataFrame are valid and non-missing.

    Args:
        df: DataFrame with coded values.
        valid_values: Set of acceptable values.

    Returns:
        String report of validation results.

    """
    missing = _find_missing_values(df)
    invalid = _find_invalid_values(df, valid_values)
    return _format_error_report(missing, invalid)


def task_verify_vacancy_codings(
    aggregated_codings_path=BLD / "final_output" / "vacancy_codings.arrow",
    produces=BLD / "checks" / "vacancy_codings_verification.txt",
):
    """Verify vacancy codings are valid and write report."""
    df = pd.read_feather(aggregated_codings_path)
    report = verify_codings(df, valid_values={0, 1})
    with open(produces, "w") as file:
        file.write(report)
