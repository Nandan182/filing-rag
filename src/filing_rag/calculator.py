"""Pure-AST deterministic financial calculator using decimal.Decimal (never eval/exec)."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext

MAX_EXPR_CHARS = 200
MAX_AST_NODES = 50
MAX_AST_DEPTH = 12
MAX_ABS_EXPONENT = 10
MAX_OPERANDS = 32
_DECIMAL_PRECISION = 28
_OPERAND_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")


class UnsafeExpressionError(ValueError):
    """Raised when a formula violates AST, depth, operand, or arithmetic guardrails."""


@dataclass(frozen=True)
class CalculationResult:
    """Exact and financially rounded Decimal evaluation result."""

    formula: str
    exact_value: Decimal
    rounded_value: Decimal
    rounding_decimals: int

    @property
    def rounded_float(self) -> float:
        return float(self.rounded_value)


def _to_safe_decimal(val: object, *, label: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, (int, float, Decimal)):
        raise UnsafeExpressionError(
            f"Operand {label!r} must be numeric (got {type(val).__name__})."
        )
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val))
    except InvalidOperation as exc:
        raise UnsafeExpressionError(f"Operand {label!r} is not a valid decimal.") from exc
    if not dec.is_finite():
        raise UnsafeExpressionError(f"Operand {label!r} must be finite.")
    return dec


def round_financial(value: Decimal, decimals: int = 2) -> Decimal:
    """Round Decimal using standard financial ROUND_HALF_UP."""
    if isinstance(decimals, bool) or not isinstance(decimals, int) or not (0 <= decimals <= 10):
        raise UnsafeExpressionError("rounding_decimals must be an integer in [0, 10].")
    if not value.is_finite():
        raise UnsafeExpressionError("Cannot round non-finite value.")
    quant = Decimal(1) if decimals == 0 else Decimal(10) ** -decimals
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PRECISION
        return value.quantize(quant, rounding=ROUND_HALF_UP)


def _validate_operands(operands: Mapping[str, int | float | Decimal]) -> dict[str, Decimal]:
    if len(operands) > MAX_OPERANDS:
        raise UnsafeExpressionError(f"Too many operands ({len(operands)} > {MAX_OPERANDS}).")
    clean: dict[str, Decimal] = {}
    for raw_name, raw_val in operands.items():
        if not isinstance(raw_name, str) or not _OPERAND_NAME_RE.fullmatch(raw_name):
            raise UnsafeExpressionError(f"Invalid operand name: {raw_name!r}.")
        clean[raw_name] = _to_safe_decimal(raw_val, label=raw_name)
    return clean


def _eval_node(
    node: ast.AST,
    operands: Mapping[str, Decimal],
    *,
    depth: int,
    node_counter: list[int],
) -> Decimal:
    if depth > MAX_AST_DEPTH:
        raise UnsafeExpressionError(f"Expression exceeds max AST depth ({MAX_AST_DEPTH}).")
    node_counter[0] += 1
    if node_counter[0] > MAX_AST_NODES:
        raise UnsafeExpressionError(f"Expression exceeds max AST nodes ({MAX_AST_NODES}).")

    if isinstance(node, ast.Expression):
        return _eval_node(node.body, operands, depth=depth + 1, node_counter=node_counter)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError(f"Disallowed constant type: {type(node.value).__name__}.")
        return _to_safe_decimal(node.value, label="constant")

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise UnsafeExpressionError("Only loadable operand names are allowed.")
        if node.id not in operands:
            raise UnsafeExpressionError(f"Undeclared operand name: {node.id!r}.")
        return operands[node.id]

    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, operands, depth=depth + 1, node_counter=node_counter)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise UnsafeExpressionError(f"Disallowed unary operator: {type(node.op).__name__}.")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, operands, depth=depth + 1, node_counter=node_counter)
        right = _eval_node(node.right, operands, depth=depth + 1, node_counter=node_counter)
        try:
            if isinstance(node.op, ast.Add):
                out = left + right
            elif isinstance(node.op, ast.Sub):
                out = left - right
            elif isinstance(node.op, ast.Mult):
                out = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise UnsafeExpressionError("Division by zero.")
                out = left / right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > MAX_ABS_EXPONENT:
                    raise UnsafeExpressionError(
                        f"Exponent exceeds bound ({right} > {MAX_ABS_EXPONENT})."
                    )
                if right != right.to_integral_value():
                    raise UnsafeExpressionError("Only integer exponents are allowed.")
                out = left ** int(right)
            else:
                raise UnsafeExpressionError(
                    f"Disallowed binary operator: {type(node.op).__name__}."
                )
        except (InvalidOperation, OverflowError, ZeroDivisionError) as exc:
            raise UnsafeExpressionError(f"Arithmetic failure: {type(exc).__name__}.") from exc
        if not out.is_finite():
            raise UnsafeExpressionError("Formula produced non-finite value.")
        return out

    raise UnsafeExpressionError(f"Disallowed AST node: {type(node).__name__}.")


def evaluate_financial_formula(
    formula: str,
    operands: Mapping[str, int | float | Decimal],
    *,
    rounding_decimals: int = 2,
) -> CalculationResult:
    """Safely evaluate a bounded arithmetic expression with exact Decimal precision."""
    if not isinstance(formula, str):
        raise UnsafeExpressionError("Formula must be a string.")
    expr = formula.strip()
    if not expr:
        raise UnsafeExpressionError("Formula must not be empty.")
    if len(expr) > MAX_EXPR_CHARS:
        raise UnsafeExpressionError(f"Formula exceeds max length ({len(expr)} > {MAX_EXPR_CHARS}).")
    if "\x00" in expr:
        raise UnsafeExpressionError("Formula must not contain NUL bytes.")

    clean_ops = _validate_operands(operands)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid formula syntax: {exc.msg}") from exc

    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PRECISION
        exact = _eval_node(tree, clean_ops, depth=0, node_counter=[0])
        if not exact.is_finite():
            raise UnsafeExpressionError("Formula result is not finite.")
        rounded = round_financial(exact, rounding_decimals)

    return CalculationResult(
        formula=expr,
        exact_value=exact,
        rounded_value=rounded,
        rounding_decimals=rounding_decimals,
    )
