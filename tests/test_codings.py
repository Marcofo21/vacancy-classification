"""Tests for vacancy coding conversion functions."""

import pandas as pd
import pytest

from vacancy_classification.classification.task_convert_codings import (
    _convert_single_coding_to_dummy,
    _fail_if_invalid_coding,
    convert_codings_to_dummies,
)
from vacancy_classification.classification.task_verify_codings import (
    _find_invalid_values,
    _find_missing_values,
    verify_codings,
)


class TestConvertSingleCodingToDummy:

    def test_yes_returns_one(self):
        assert _convert_single_coding_to_dummy("Yes") == 1

    def test_no_returns_zero(self):
        assert _convert_single_coding_to_dummy("No") == 0

    def test_case_insensitive_yes(self):
        assert _convert_single_coding_to_dummy("YES") == 1
        assert _convert_single_coding_to_dummy("yes") == 1

    def test_yes_with_extra_text(self):
        assert _convert_single_coding_to_dummy("Yes, this job offers benefits") == 1

    def test_invalid_raises_value_error(self):
        with pytest.raises(ValueError, match="No valid coding"):
            _convert_single_coding_to_dummy("Maybe")


class TestFailIfInvalidCoding:

    def test_valid_yes_passes(self):
        _fail_if_invalid_coding("Yes")

    def test_valid_no_passes(self):
        _fail_if_invalid_coding("No")

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            _fail_if_invalid_coding("Unknown")


class TestConvertCodingsToDummies:

    def test_converts_multiple_columns(self):
        df = pd.DataFrame({"a": ["Yes", "No"], "b": ["No", "Yes"]})
        result = convert_codings_to_dummies(df, ["a", "b"])
        expected = pd.DataFrame({"a": [1, 0], "b": [0, 1]})
        pd.testing.assert_frame_equal(result, expected)

    def test_does_not_modify_input(self):
        df = pd.DataFrame({"a": ["Yes", "No"]})
        df_copy = df.copy()
        convert_codings_to_dummies(df, ["a"])
        pd.testing.assert_frame_equal(df, df_copy)


class TestFindMissingValues:

    def test_no_missing_returns_empty(self):
        df = pd.DataFrame({"a": [1, 0], "b": [0, 1]})
        assert _find_missing_values(df) == []

    def test_finds_missing(self):
        df = pd.DataFrame({"a": [1, pd.NA]})
        result = _find_missing_values(df)
        assert len(result) == 1
        assert result[0] == (1, "a")


class TestFindInvalidValues:

    def test_valid_values_returns_empty(self):
        df = pd.DataFrame({"a": [0, 1]})
        assert _find_invalid_values(df, {0, 1}) == []

    def test_finds_invalid(self):
        df = pd.DataFrame({"a": [0, 2]})
        result = _find_invalid_values(df, {0, 1})
        assert len(result) == 1
        assert result[0] == (1, "a", 2)


class TestVerifyCodings:

    def test_valid_data_returns_success(self):
        df = pd.DataFrame({"a": [0, 1], "b": [1, 0]})
        result = verify_codings(df, {0, 1})
        assert "valid" in result.lower()

    def test_invalid_data_returns_issues(self):
        df = pd.DataFrame({"a": [0, 2]})
        result = verify_codings(df, {0, 1})
        assert "Issues" in result
