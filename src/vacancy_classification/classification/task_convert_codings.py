"""Tasks for aggregating and converting vacancy codings to dummies."""

import pandas as pd

from vacancy_classification.config import BLD
from vacancy_classification.classification.task_inference import BENEFITS, REQUIREMENTS


def _fail_if_invalid_coding(string, valid_values=("yes", "no")):
    """Raise ValueError if string does not contain a valid coding.

    Args:
        string: The coding string to validate.
        valid_values: Tuple of valid substrings to check for.

    Raises:
        ValueError: If no valid value is found in the string.

    """
    string_lower = string.lower()
    has_yes = "yes" in string_lower
    has_no = string_lower.startswith("no") or " no" in string_lower
    if not (has_yes or has_no):
        msg = f"No valid coding in string: {string}"
        raise ValueError(msg)


def _convert_single_coding_to_dummy(string):
    """Convert a single coding string to a binary dummy.

    Args:
        string: Coding string containing 'yes' or 'no'.

    Returns:
        1 if 'yes' in string, 0 if 'no' in string.

    """
    _fail_if_invalid_coding(string)
    string_lower = string.lower()
    if "yes" in string_lower:
        return 1
    return 0


def convert_codings_to_dummies(df, columns):
    """Convert coding columns to binary dummies.

    Args:
        df: DataFrame with coding columns.
        columns: List of column names to convert.

    Returns:
        DataFrame with specified columns converted to 0/1.

    """
    result = df.copy()
    for col in columns:
        result[col] = result[col].apply(_convert_single_coding_to_dummy)
    return result


def aggregate_vacancy_codings(coding_paths):
    """Read and concatenate multiple coding files.

    Args:
        coding_paths: List of paths to arrow files with codings.

    Returns:
        DataFrame with all codings merged column-wise.

    """
    codings = [pd.read_feather(path) for path in coding_paths]
    return pd.concat(codings, axis=1)


def task_aggregate_vacancy_codings(
    vacancy_codings_paths=[
        BLD / "coded_vacancies" / f"vacancy_codings_{benefit}.arrow"
        for benefit in BENEFITS
    ]
    + [
        BLD / "coded_vacancies" / f"vacancy_codings_{req}.arrow"
        for req in REQUIREMENTS
    ],
    produces=BLD / "final_output" / "vacancy_codings.arrow",
):
    """Aggregate all vacancy codings and convert to dummies."""
    merged_data = aggregate_vacancy_codings(vacancy_codings_paths)
    merged_data = convert_codings_to_dummies(merged_data, BENEFITS)
    merged_data = convert_codings_to_dummies(merged_data, REQUIREMENTS)
    merged_data.to_feather(produces)
