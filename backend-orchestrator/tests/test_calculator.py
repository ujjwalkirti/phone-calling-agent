import pytest

from backend_orchestrator.tools.calculator import CALCULATOR_TOOL_SCHEMA, calculate


@pytest.mark.parametrize(
    ("op", "a", "b", "expected"),
    [
        ("add", 12, 30, "42"),
        ("sub", 10, 3.5, "6.5"),
        ("mul", 6, 7, "42"),
        ("div", 10, 4, "2.5"),
        ("pow", 2, 10, "1024"),
        ("mod", 17, 5, "2"),
        ("sqrt", 81, None, "9"),
    ],
)
def test_calculate_operations(op, a, b, expected):
    res = calculate(op=op, a=a, b=b)
    assert res["ok"] is True
    assert res["result"] == expected


def test_calculate_division_by_zero():
    res = calculate(op="div", a=10, b=0)
    assert res["ok"] is False
    assert "zero" in res["error"].lower()


def test_calculate_unsupported_op():
    res = calculate(op="integrate", a=1, b=2)
    assert res["ok"] is False
    assert "unsupported" in res["error"].lower()


def test_tool_schema_has_function_name():
    assert CALCULATOR_TOOL_SCHEMA["function"]["name"] == "calculate"


def test_calculate_div_caps_excessive_decimals_by_default():
    res = calculate(op="div", a=280, b=23)
    assert res["ok"] is True
    assert res["result"] == "12.173913"


def test_calculate_custom_precision():
    res = calculate(op="div", a=280, b=23, precision=5)
    assert res["ok"] is True
    assert res["result"] == "12.17391"
