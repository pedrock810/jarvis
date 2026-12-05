"""Calculadora exata, para o modelo não errar contas.

A expressão é analisada como árvore sintática e só operações aritméticas são aceitas:
nada de nomes, chamadas de função ou atributos, então nenhum código é executado.
"""

import ast
import math
import operator

from core.tools import Tool, ToolError

MAX_EXPRESSION_LENGTH = 200
# Maior número aceito em qualquer passo da conta, em dígitos. Evita contas como 9**9**9,
# que travariam o computador.
MAX_DIGITS = 100

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression: str) -> str:
    expression = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolError(f"expressão longa demais (máximo de {MAX_EXPRESSION_LENGTH} caracteres).")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ToolError(f"expressão inválida: {expression}") from None
    return _format(_evaluate(tree.body))


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _checked(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _checked(_UNARY[type(node.op)](_evaluate(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            _check_power(left, right)
        try:
            result = _BINARY[type(node.op)](left, right)
        except ZeroDivisionError:
            raise ToolError("divisão por zero.") from None
        except OverflowError:
            raise ToolError("resultado grande demais.") from None
        if isinstance(result, complex):
            raise ToolError("o resultado não é um número real.")
        return _checked(result)
    raise ToolError("só são aceitos números, + - * / // % ** e parênteses.")


def _check_power(base: int | float, exponent: int | float) -> None:
    if abs(base) > 1 and exponent * math.log10(abs(base)) > MAX_DIGITS:
        raise ToolError("resultado grande demais.")


def _checked(value: int | float) -> int | float:
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolError("resultado grande demais.")
    if isinstance(value, int) and value.bit_length() > MAX_DIGITS * 3.33:
        raise ToolError("resultado grande demais.")
    return value


def _format(value: int | float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


TOOL = Tool(
    name="calculate",
    description=(
        "Calcula uma expressão aritmética com exatidão. Use sempre que precisar fazer uma conta. "
        "Aceita + - * / // % ** e parênteses. Use ponto como separador decimal e não use "
        "separador de milhar, por exemplo: 48213 * 7991 ou (2.5 + 1) ** 3."
    ),
    handler=calculate,
    parameters={
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "A expressão, por exemplo (12.5 + 3) * 4"}
        },
        "required": ["expression"],
    },
)
