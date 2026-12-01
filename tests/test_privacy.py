import pytest

from agent_memory_search.privacy import Redactor


def test_multiline_private_key_and_label_preserve_line_numbers():
    delimiter = "-" * 5
    parts = ["Start", delimiter + "BEGIN " + "PRIVATE KEY" + delimiter, "fake-key-body",
             delimiter + "END " + "PRIVATE KEY" + delimiter, "keep this",
             "access" + "_token" + ":", "  fake-field-body", "finish"]
    actual = Redactor()("\n".join(parts)).splitlines()
    assert len(actual) == len(parts)
    assert actual[0] == "Start" and actual[4] == "keep this" and actual[7] == "finish"
    assert "fake-key-body" not in actual and "  fake-field-body" not in actual


@pytest.mark.parametrize("value", [
    "reader" + "@" + "mail" + ".invalid",
    "+" + "1" + " (" + "202" + ") " + "555" + "-" + "0137",
    "gh" + "p_" + "z" * 21,
    "Authorization" + ": Bearer " + "demo-shaped-secret",
    '"' + "client_secret" + '": "' + "fake field value" + '"',
    "DB_" + "PASSWORD" + "=" + "fake value",
    "SERVICE_" + "API_KEY" + "=" + "small value",
])
def test_sensitive_values_are_filtered(value):
    assert "[REDACTED]" in Redactor()(value)
    assert value not in Redactor()(value)


def test_invalid_custom_regex_is_a_configuration_error():
    with pytest.raises(ValueError, match="pattern 1"):
        Redactor(["("])
