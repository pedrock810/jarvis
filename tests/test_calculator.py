import time

import pytest

from actions.calculator import TOOL, calculate
from core.messages import ToolCall
from core.tools import ToolError, ToolRegistry


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("48213 * 7991", str(48213 * 7991)),
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("10 / 4", "2.5"),
        ("10 / 2", "5"),
        ("7 // 2", "3"),
        ("7 % 3", "1"),
        ("2 ** 10", "1024"),
        ("2 ^ 10", "1024"),
        ("-3 + +5", "2"),
        ("0.1 + 0.2", "0.3"),
        ("1 / 3", "0.333333333333"),
        ("2 ** -2", "0.25"),
        ("12 × 3 ÷ 4", "9"),
        ("10 ** 99", str(10**99)),
    ],
)
def test_arithmetic(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("1 / 0", "divisão por zero"),
        ("5 % 0", "divisão por zero"),
        ("2 +", "expressão inválida"),
        ("(-8) ** 0.5", "não é um número real"),
        ("9 ** 9 ** 9", "grande demais"),
        ("10 ** 101", "grande demais"),
        ("10.0 ** 400", "grande demais"),
        ("1" * 201, "longa demais"),
    ],
)
def test_rejected_expressions(expression, message):
    with pytest.raises(ToolError, match=message):
        calculate(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('calc')",
        "open('arquivo.txt')",
        "x + 1",
        "(1).real",
        "[1, 2]",
        "True + 1",
        "'a' * 3",
        "1 if 1 else 2",
        "1 < 2",
        "lambda: 1",
    ],
)
def test_anything_but_arithmetic_is_rejected(expression):
    with pytest.raises(ToolError):
        calculate(expression)


def test_huge_power_is_rejected_quickly():
    started = time.monotonic()
    with pytest.raises(ToolError):
        calculate("999999999 ** 999999999")
    assert time.monotonic() - started < 0.5


def test_registered_tool_reports_errors_as_text():
    registry = ToolRegistry([TOOL])

    assert registry.run(ToolCall("calculate", {"expression": "6 * 7"})) == "42"
    assert registry.run(ToolCall("calculate", {"expression": "1 / 0"})) == "Erro: divisão por zero."
    assert registry.run(ToolCall("calculate", {})).startswith("Erro: argumentos inválidos")


def test_schema_describes_the_expression_parameter():
    schema = TOOL.schema()

    assert schema["function"]["name"] == "calculate"
    assert schema["function"]["parameters"]["required"] == ["expression"]
