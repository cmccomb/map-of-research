"""DOI tokens recognized in reviewed and captured publication records."""

import re

# Legacy ACS identifiers can end in a literal plus, as in 10.1021/jp053578+.
# In a search URL, plus can also separate words. Require a complete ACS token.
_ACS_ID = r"10\.1021/[A-Z]{2}[0-9]{6}"
_TOKEN_END = r"""(?=$|[\s"'<>?#&,;.)\]])"""
DOI_PATTERN = re.compile(
    rf"{_ACS_ID}\+{_TOKEN_END}|10\.\d{{4,9}}/[-._;()/:A-Z0-9]+",
    re.IGNORECASE,
)
_ENCODED_ACS_PLUS = re.compile(rf"({_ACS_ID})%2b{_TOKEN_END}", re.IGNORECASE)


def decode_acs_plus(text: str) -> str:
    return _ENCODED_ACS_PLUS.sub(r"\1+", text)
