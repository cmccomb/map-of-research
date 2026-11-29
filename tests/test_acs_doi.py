import pytest

from map_of_research.dataset import _doi
from map_of_research.doi import DOI_PATTERN


@pytest.mark.parametrize("ending", ["+", "%2B", "%2b"])
def test_complete_legacy_acs_plus_identifier_survives_url_extraction(ending) -> None:
    assert (
        _doi(f"https://doi.org/10.1021/JP053578{ending}?source=acs")
        == "10.1021/jp053578+"
    )
    assert _doi("10.1021/jp053578") == "10.1021/jp053578"
    assert _doi("10.1021/jp053578+and+another") == "10.1021/jp053578"


@pytest.mark.parametrize(
    "value",
    ["10.1021/+", "10.1021/jp053578++", "10.1021/jp053578%2b", "10.1000/paper+"],
)
def test_new_syntax_is_limited_to_a_literal_terminal_acs_plus(value) -> None:
    assert DOI_PATTERN.fullmatch(value) is None
