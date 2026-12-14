from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from lab1_analyzer import Lexer, SyntaxAnalyzerFSM, Token, TokenType, format_report


# =============================================================================
# 1. СТРУКТУРА АБСТРАКТНОГО СИНТАКСИЧНОГО ДЕРЕВА (AST)
# =============================================================================

class ASTNode:
    """Базовий вузол дерева арифметичного виразу."""

    def to_str(self, parent_prec: int = 0, is_right: bool = False) -> str:
        raise NotImplementedError

    def has_variables_or_funcs(self) -> bool:
        raise NotImplementedError

    def count_ops(self) -> int:
        raise NotImplementedError

    def evaluate(self) -> float:
        raise NotImplementedError


@dataclass
class NumNode(ASTNode):
    value: float
    level: int = 0
    op_id: Optional[int] = None

    def to_str(self, parent_prec: int = 0, is_right: bool = False) -> str:
        return format_number(self.value)

    def has_variables_or_funcs(self) -> bool:
        return False

    def count_ops(self) -> int:
        return 0

    def evaluate(self) -> float:
        return self.value


@dataclass
class VarNode(ASTNode):
    name: str
    level: int = 0
    op_id: Optional[int] = None

    def to_str(self, parent_prec: int = 0, is_right: bool = False) -> str:
        return self.name

    def has_variables_or_funcs(self) -> bool:
        return True

    def count_ops(self) -> int:
        return 0

    def evaluate(self) -> float:
        raise ValueError(f"Неможливо обчислити змінну '{self.name}'")


@dataclass
class FuncNode(ASTNode):
    name: str
    args: List[ASTNode]
    level: int = 0
    op_id: Optional[int] = None

    def to_str(self, parent_prec: int = 0, is_right: bool = False) -> str:
        args_str = ", ".join(arg.to_str() for arg in self.args)
        return f"{self.name}({args_str})"

    def has_variables_or_funcs(self) -> bool:
        return True

    def count_ops(self) -> int:
        return 1 + sum(arg.count_ops() for arg in self.args)

    def evaluate(self) -> float:
        raise ValueError(f"Неможливо чисельно обчислити функцію '{self.name}'")


@dataclass
class UnaryNode(ASTNode):
    op: str
    operand: ASTNode
    level: int = 0
    op_id: Optional[int] = None

    def to_str(self, parent_prec: int = 0, is_right: bool = False) -> str:
        inner = self.operand.to_str(parent_prec=3)
        res = f"{self.op}{inner}"
        if parent_prec >= 3:
            return f"({res})"
        return res

    def has_variables_or_funcs(self) -> bool:
        return self.operand.has_variables_or_funcs()

    def count_ops(self) -> int:
        return 1 + self.operand.count_ops()

    def evaluate(self) -> float:
        val = self.operand.evaluate()
        return -val if self.op == "-" else val


@dataclass
class BinOpNode(ASTNode):
    op: str
    left: ASTNode
    right: ASTNode
    level: int = 0
    op_id: Optional[int] = None

    def to_str(self, parent_prec: int = 0, is_right: bool = False) -> str:
        prec = 1 if self.op in ("+", "-") else 2
        left_s = self.left.to_str(prec, is_right=False)
        right_s = self.right.to_str(prec, is_right=True)
        res = f"{left_s} {self.op} {right_s}"
        # Явно зберігаємо дужки для демонстрації структури паралельного дерева
        if parent_prec > prec or (parent_prec == prec and is_right):
            return f"({res})"
        return res

    def to_explicit_parens(self) -> str:
        """Виводить вираз із повним розставленням дужок за структурою дерева."""
        l_s = (
            self.left.to_explicit_parens()
            if isinstance(self.left, BinOpNode)
            else self.left.to_str()
        )
        r_s = (
            self.right.to_explicit_parens()
            if isinstance(self.right, BinOpNode)
            else self.right.to_str()
        )
        return f"({l_s} {self.op} {r_s})"

    def has_variables_or_funcs(self) -> bool:
        return self.left.has_variables_or_funcs() or self.right.has_variables_or_funcs()

    def count_ops(self) -> int:
        return 1 + self.left.count_ops() + self.right.count_ops()

    def evaluate(self) -> float:
        l_val = self.left.evaluate()
        r_val = self.right.evaluate()
        if self.op == "+":
            return l_val + r_val
        if self.op == "-":
            return l_val - r_val
        if self.op == "*":
            return l_val * r_val
        if self.op == "/":
            return l_val / r_val
        raise ValueError(f"Невідома операція: {self.op}")


def format_number(val: float) -> str:
    """Акуратне форматування чисел (уникнення похибок виду -0.3999999999999999)."""
    rounded = round(val, 10)
    if abs(rounded) < 1e-12:
        return "0"
    if abs(rounded - round(rounded)) < 1e-10:
        return str(int(round(rounded)))
    return f"{rounded:g}"


# =============================================================================
# 2. ПАРСЕР РЕКУРСИВНОГО СПУСКУ (ТОКЕНИ -> AST)
# =============================================================================

class RecursiveDescentParser:
    """Будує базове дерево розбору з потоку токенів після перевірки ЛР №1."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def current(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> ASTNode:
        return self._parse_expr()

    def _parse_expr(self) -> ASTNode:
        node = self._parse_term()
        while self.current().type == TokenType.OP and self.current().value in ("+", "-"):
            op = self.advance().value
            right = self._parse_term()
            node = BinOpNode(op, node, right)
        return node

    def _parse_term(self) -> ASTNode:
        node = self._parse_unary()
        while self.current().type == TokenType.OP and self.current().value in ("*", "/"):
            op = self.advance().value
            right = self._parse_unary()
            node = BinOpNode(op, node, right)
        return node

    def _parse_unary(self) -> ASTNode:
        if self.current().type == TokenType.OP and self.current().value in ("+", "-"):
            op = self.advance().value
            operand = self._parse_unary()
            if op == "+":
                return operand
            return UnaryNode("-", operand)
        return self._parse_primary()

    def _parse_primary(self) -> ASTNode:
        tok = self.current()
        if tok.type == TokenType.NUMBER:
            self.advance()
            return NumNode(float(tok.value))
        if tok.type == TokenType.IDENT:
            self.advance()
            if self.current().type == TokenType.LPAREN:
                self.advance()  # '('
                args: List[ASTNode] = []
                if self.current().type != TokenType.RPAREN:
                    args.append(self._parse_expr())
                    while self.current().type == TokenType.COMMA:
                        self.advance()
                        args.append(self._parse_expr())
                self.advance()  # ')'
                return FuncNode(tok.value, args)
            return VarNode(tok.value)
        if tok.type == TokenType.LPAREN:
            self.advance()  # '('
            node = self._parse_expr()
            self.advance()  # ')'
            return node
        raise ValueError(f"Неочікуваний токен при побудові AST: {tok}")


# =============================================================================
# 3. АЛГЕБРАЇЧНЕ СПРОЩЕННЯ ТА ВИЯВЛЕННЯ ДІЛЕННЯ НА НУЛЬ
# =============================================================================

@dataclass
class ZeroDivIssue:
    term_index: int
    term_str: str
    divisor_str: str
    reason: str


def _flatten_add_raw(node: ASTNode, sign: int = 1) -> List[Tuple[int, ASTNode]]:
    """Розгортає ланцюжок +/- та розкриває дужки з + і -."""
    if isinstance(node, BinOpNode):
        if node.op == "+":
            return _flatten_add_raw(node.left, sign) + _flatten_add_raw(node.right, sign)
        if node.op == "-":
            return _flatten_add_raw(node.left, sign) + _flatten_add_raw(node.right, -sign)
    if isinstance(node, UnaryNode):
        if node.op == "+":
            return _flatten_add_raw(node.operand, sign)
        if node.op == "-":
            return _flatten_add_raw(node.operand, -sign)
    return [(sign, node)]


def _flatten_mul_raw(
    node: ASTNode, is_div: bool = False
) -> Tuple[int, List[Tuple[bool, ASTNode]]]:
    """Розгортає ланцюжок * і / із винесенням знака наверх."""
    if isinstance(node, BinOpNode):
        if node.op == "*":
            s1, f1 = _flatten_mul_raw(node.left, is_div)
            s2, f2 = _flatten_mul_raw(node.right, is_div)
            return s1 * s2, f1 + f2
        if node.op == "/":
            s1, f1 = _flatten_mul_raw(node.left, is_div)
            s2, f2 = _flatten_mul_raw(node.right, not is_div)
            return s1 * s2, f1 + f2
    if isinstance(node, UnaryNode):
        s, f = _flatten_mul_raw(node.operand, is_div)
        return (-s if node.op == "-" else s), f
    return 1, [(is_div, node)]


def _canonical_key(node: ASTNode) -> str:
    """Канонічний рядковий ключ вузла для зведення подібних доданків (напр. b і 1*b)."""
    if isinstance(node, NumNode):
        return format_number(node.value)
    if isinstance(node, VarNode):
        return node.name
    if isinstance(node, FuncNode):
        return f"{node.name}({','.join(_canonical_key(a) for a in node.args)})"
    if isinstance(node, UnaryNode):
        return f"({node.op}{_canonical_key(node.operand)})"
    if isinstance(node, BinOpNode):
        if node.op in ("+", "*"):
            parts = sorted([_canonical_key(node.left), _canonical_key(node.right)])
            return f"({parts[0]}{node.op}{parts[1]})"
        return f"({_canonical_key(node.left)}{node.op}{_canonical_key(node.right)})"
    return node.to_str()


def simplify_ast(node: ASTNode) -> ASTNode:
    """
    Виконує алгебраїчне спрощення вузла:
    - усуває подвійний унарний мінус;
    - скорочує нейтральні елементи (+0, -0, *1, /1);
    - обнуляє добутки з нулем (0 * X -> 0);
    - згортає числові константи;
    - зводить подібні символьні доданки (наприклад, b + b*0 - 1*b -> 0).
    """
    if isinstance(node, (NumNode, VarNode)):
        return node

    if isinstance(node, FuncNode):
        return FuncNode(node.name, [simplify_ast(a) for a in node.args])

    if isinstance(node, UnaryNode):
        # Якщо всередині сума/різниця — передаємо в адитивне спрощення
        return _simplify_additive(node)

    if isinstance(node, BinOpNode):
        if node.op in ("+", "-"):
            return _simplify_additive(node)
        if node.op in ("*", "/"):
            return _simplify_multiplicative(node)

    return node


def _simplify_multiplicative(node: ASTNode) -> ASTNode:
    sign, raw_factors = _flatten_mul_raw(node, is_div=False)
    num_const = 1.0
    den_const = 1.0
    sym_factors: List[Tuple[bool, ASTNode]] = []
    has_zero_den = False

    for is_div, factor in raw_factors:
        sf = simplify_ast(factor)
        # Якщо фактор після спрощення сам розкрився у добуток/частку
        if isinstance(sf, (BinOpNode, UnaryNode)) and (
            (isinstance(sf, BinOpNode) and sf.op in ("*", "/"))
            or isinstance(sf, UnaryNode)
        ):
            sub_s, sub_f = _flatten_mul_raw(sf, is_div)
            sign *= sub_s
            for d_flag, sub_node in sub_f:
                if isinstance(sub_node, NumNode):
                    if not d_flag:
                        if abs(sub_node.value) < 1e-12:
                            return NumNode(0.0)
                        num_const *= sub_node.value
                    else:
                        if abs(sub_node.value) < 1e-12:
                            has_zero_den = True
                            sym_factors.append((True, NumNode(0.0)))
                        else:
                            den_const *= sub_node.value
                else:
                    sym_factors.append((d_flag, sub_node))
            continue

        if isinstance(sf, NumNode):
            if not is_div:
                if abs(sf.value) < 1e-12:
                    return NumNode(0.0)
                num_const *= sf.value
            else:
                if abs(sf.value) < 1e-12:
                    has_zero_den = True
                    sym_factors.append((True, NumNode(0.0)))
                else:
                    den_const *= sf.value
        else:
            sym_factors.append((is_div, sf))

    # Винесення знака з числових коефіцієнтів
    if num_const < 0:
        sign = -sign
        num_const = -num_const
    if den_const < 0:
        sign = -sign
        den_const = -den_const

    # Якщо немає символьних множників і немає ділення на 0 -> згортаємо в число
    if not sym_factors and not has_zero_den:
        val = sign * (num_const / den_const)
        return NumNode(round(val, 10))

    # Збираємо спрощені фактори, прибираючи зайві 1
    result_factors: List[Tuple[bool, ASTNode]] = []
    if abs(num_const - 1.0) > 1e-12 or (
        not any(not d for d, _ in sym_factors)
    ):
        result_factors.append((False, NumNode(round(num_const, 10))))

    result_factors.extend(sym_factors)

    if abs(den_const - 1.0) > 1e-12:
        result_factors.append((True, NumNode(round(den_const, 10))))

    # Згортаємо фактори у базове AST
    acc_is_div, acc_node = result_factors[0]
    for is_div, f_node in result_factors[1:]:
        if not acc_is_div and not is_div:
            acc_node = BinOpNode("*", acc_node, f_node)
        elif not acc_is_div and is_div:
            acc_node = BinOpNode("/", acc_node, f_node)
        elif acc_is_div and not is_div:
            acc_node = BinOpNode("/", f_node, acc_node)
            acc_is_div = False
        else:
            acc_node = BinOpNode("*", acc_node, f_node)

    if acc_is_div:
        acc_node = BinOpNode("/", NumNode(1.0), acc_node)
    if sign < 0:
        return UnaryNode("-", acc_node)
    return acc_node


def _extract_linear_signature(
    sign: int, node: ASTNode
) -> Optional[Tuple[float, Tuple[Tuple[str, ...], Tuple[str, ...]], List[Tuple[bool, ASTNode]]]]:
    """
    Виділяє (числовий_коефіцієнт, канонічний_ключ_символів, список_символьних_факторів)
    для зведення подібних доданків (наприклад, +b та -1*b).
    """
    m_sign, factors = _flatten_mul_raw(node, is_div=False)
    total_sign = sign * m_sign
    num_c = 1.0
    den_c = 1.0
    sym_factors: List[Tuple[bool, ASTNode]] = []

    for is_div, f in factors:
        if isinstance(f, NumNode):
            if not is_div:
                num_c *= f.value
            else:
                if abs(f.value) < 1e-12:
                    return None  # Не чіпаємо вираз із діленням на 0
                den_c *= f.value
        else:
            sym_factors.append((is_div, f))

    if abs(num_c) < 1e-12:
        return 0.0, ((), ()), []

    coeff = total_sign * (num_c / den_c)
    num_keys = tuple(sorted(_canonical_key(f) for d, f in sym_factors if not d))
    den_keys = tuple(sorted(_canonical_key(f) for d, f in sym_factors if d))
    return coeff, (num_keys, den_keys), sym_factors


def _simplify_additive(node: ASTNode) -> ASTNode:
    raw_terms = _flatten_add_raw(node, sign=1)

    const_sum = 0.0
    # Групування подібних символьних доданків за ключем (num_keys, den_keys)
    # Значення: [сумарний_коеф, список_оригінальних_(sign, simplified_node), sym_factors]
    groups: Dict[
        Tuple[Tuple[str, ...], Tuple[str, ...]],
        List,
    ] = {}
    group_order: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
    unmerged_terms: List[Tuple[int, ASTNode]] = []

    for sign, term in raw_terms:
        st = simplify_ast(term)
        # Якщо після спрощення терм став сумою/різницею — розгортаємо додатково
        sub_terms = _flatten_add_raw(st, sign=sign)
        for sub_sign, sub_node in sub_terms:
            if isinstance(sub_node, NumNode):
                const_sum += sub_sign * sub_node.value
                continue

            sig = _extract_linear_signature(sub_sign, sub_node)
            if sig is None:
                unmerged_terms.append((sub_sign, sub_node))
                continue

            coeff, key, sym_factors = sig
            if abs(coeff) < 1e-12:
                continue
            if key == ((), ()):
                const_sum += coeff
                continue

            if key not in groups:
                groups[key] = [coeff, [(sub_sign, sub_node)], sym_factors]
                group_order.append(key)
            else:
                groups[key][0] += coeff
                groups[key][1].append((sub_sign, sub_node))

    final_terms: List[Tuple[int, ASTNode]] = []

    # Відновлюємо символьні терми
    for key in group_order:
        total_coeff, orig_list, sym_factors = groups[key]
        if abs(total_coeff) < 1e-12:
            # Подібні доданки взаємно знищилися (наприклад, b - 1*b = 0)
            continue
        if len(orig_list) == 1:
            # Терм не зливався з іншими — зберігаємо його акуратний спрощений запис (напр. e / 2)
            final_terms.append(orig_list[0])
        else:
            t_sign = 1 if total_coeff > 0 else -1
            abs_c = round(abs(total_coeff), 10)
            rebuilt_factors: List[Tuple[bool, ASTNode]] = []
            if abs(abs_c - 1.0) > 1e-12 or not any(not d for d, _ in sym_factors):
                rebuilt_factors.append((False, NumNode(abs_c)))
            rebuilt_factors.extend(sym_factors)
            acc_d, acc_n = rebuilt_factors[0]
            for d_f, fn in rebuilt_factors[1:]:
                if not acc_d and not d_f:
                    acc_n = BinOpNode("*", acc_n, fn)
                elif not acc_d and d_f:
                    acc_n = BinOpNode("/", acc_n, fn)
                elif acc_d and not d_f:
                    acc_n = BinOpNode("/", fn, acc_n)
                    acc_d = False
                else:
                    acc_n = BinOpNode("*", acc_n, fn)
            final_terms.append((t_sign, acc_n))

    final_terms.extend(unmerged_terms)

    if abs(const_sum) > 1e-12:
        c_sign = 1 if const_sum > 0 else -1
        final_terms.append((c_sign, NumNode(round(abs(const_sum), 10))))

    if not final_terms:
        return NumNode(0.0)

    # Збираємо в AST
    first_s, first_n = final_terms[0]
    acc: ASTNode = UnaryNode("-", first_n) if first_s < 0 else first_n
    for s, n in final_terms[1:]:
        acc = BinOpNode("+" if s > 0 else "-", acc, n)
    return acc


def detect_division_by_zero(root: ASTNode) -> List[ZeroDivIssue]:
    """
    Перевіряє кожен верхньорівневий терм виразу на наявність ділення на 0
    (як явного '/ 0', так і прихованого, де дільник алгебраїчно спрощується до 0).
    """
    issues: List[ZeroDivIssue] = []
    top_terms = _flatten_add_raw(root, sign=1)

    def _walk(node: ASTNode, term_idx: int, term_str: str) -> None:
        if isinstance(node, BinOpNode):
            _walk(node.left, term_idx, term_str)
            _walk(node.right, term_idx, term_str)
            if node.op == "/":
                simplified_div = simplify_ast(node.right)
                if isinstance(simplified_div, NumNode) and abs(simplified_div.value) < 1e-12:
                    div_text = node.right.to_str()
                    if isinstance(node.right, NumNode):
                        reason = "явне ділення на константу 0"
                    else:
                        reason = f"дільник '{div_text}' алгебраїчно спрощується до 0"
                    issues.append(
                        ZeroDivIssue(
                            term_index=term_idx,
                            term_str=term_str,
                            divisor_str=div_text,
                            reason=reason,
                        )
                    )
        elif isinstance(node, UnaryNode):
            _walk(node.operand, term_idx, term_str)
        elif isinstance(node, FuncNode):
            for arg in node.args:
                _walk(arg, term_idx, term_str)

    for idx, (sign, term_node) in enumerate(top_terms, start=1):
        prefix = "-" if sign < 0 else ""
        t_str = f"{prefix}{term_node.to_str()}"
        _walk(term_node, idx, t_str)

    return issues


# =============================================================================
# 4. ПОБУДОВА ОПТИМАЛЬНОГО ПАРАЛЕЛЬНОГО ДЕРЕВА (МІНІМАЛЬНА ВИСОТА, МАКС. ШИРИНА)
# =============================================================================

@dataclass
class _DPState:
    flag: int  # Для +/-: +1 або -1; для * і /: 0 (множення) або 1 (ділення)
    node: ASTNode
    height: int
    tier_counts: Dict[int, int]
    costly_ops: int

    @property
    def max_width(self) -> int:
        return max(self.tier_counts.values()) if self.tier_counts else 0

    @property
    def tier1_width(self) -> int:
        return self.tier_counts.get(1, 0)

    def score(self) -> Tuple[int, int, int, int]:
        """
        Критерії оптимізації (лексикографічно):
        1. Мінімальна висота дерева (кількість ярусів);
        2. Максимальна ширина дерева;
        3. Максимальна заповненість першого ярусу;
        4. Мінімальна кількість витратних операцій ('/' та '-').
        """
        return (self.height, -self.max_width, -self.tier1_width, self.costly_ops)


def _compute_metrics(node: ASTNode) -> Tuple[int, Dict[int, int], int]:
    """Обчислює висоту, кількість операцій по ярусах і кількість '-' та '/'."""
    if isinstance(node, (NumNode, VarNode)):
        return 0, {}, 0
    if isinstance(node, UnaryNode):
        h, tc, c = _compute_metrics(node.operand)
        new_h = h + 1
        new_tc = dict(tc)
        new_tc[new_h] = new_tc.get(new_h, 0) + 1
        return new_h, new_tc, c + (1 if node.op == "-" else 0)
    if isinstance(node, FuncNode):
        max_h = 0
        merged_tc: Dict[int, int] = {}
        total_c = 0
        for arg in node.args:
            ah, atc, ac = _compute_metrics(arg)
            max_h = max(max_h, ah)
            total_c += ac
            for lvl, cnt in atc.items():
                merged_tc[lvl] = merged_tc.get(lvl, 0) + cnt
        new_h = max_h + 1
        merged_tc[new_h] = merged_tc.get(new_h, 0) + 1
        return new_h, merged_tc, total_c
    if isinstance(node, BinOpNode):
        lh, ltc, lc = _compute_metrics(node.left)
        rh, rtc, rc = _compute_metrics(node.right)
        new_h = max(lh, rh) + 1
        merged_tc = dict(ltc)
        for lvl, cnt in rtc.items():
            merged_tc[lvl] = merged_tc.get(lvl, 0) + cnt
        merged_tc[new_h] = merged_tc.get(new_h, 0) + 1
        cost = lc + rc + (1 if node.op in ("-", "/") else 0)
        return new_h, merged_tc, cost
    return 0, {}, 0


def _merge_tier_counts(
    tc1: Dict[int, int], tc2: Dict[int, int], new_level: int
) -> Dict[int, int]:
    merged = dict(tc1)
    for lvl, cnt in tc2.items():
        merged[lvl] = merged.get(lvl, 0) + cnt
    merged[new_level] = merged.get(new_level, 0) + 1
    return merged


def _balance_chain_dp(
    items: List[Tuple[int, ASTNode]], mode: str
) -> Tuple[int, ASTNode]:
    """
    Інтервальне динамічне програмування для оптимального згортання ланцюжка
    без зміни порядку термів (без комутативності — це предмет ЛР №3):
    - mode == 'add': flag in {+1, -1}, замінює (-A) + (-B) на -(A + B);
    - mode == 'mul': flag in {0 (*), 1 (/)}, замінює (/A) / B на /(A * B).
    """
    k = len(items)
    dp: List[List[Optional[_DPState]]] = [[None] * k for _ in range(k)]

    for i in range(k):
        flag, node = items[i]
        h, tc, c = _compute_metrics(node)
        dp[i][i] = _DPState(flag=flag, node=node, height=h, tier_counts=tc, costly_ops=c)

    for length in range(2, k + 1):
        for i in range(k - length + 1):
            j = i + length - 1
            best_state: Optional[_DPState] = None

            for m in range(i, j):
                left = dp[i][m]
                right = dp[m + 1][j]
                assert left is not None and right is not None

                if mode == "add":
                    if left.flag == 1 and right.flag == 1:
                        res_flag, op, l_n, r_n, op_cost = 1, "+", left.node, right.node, 0
                    elif left.flag == 1 and right.flag == -1:
                        res_flag, op, l_n, r_n, op_cost = 1, "-", left.node, right.node, 1
                    elif left.flag == -1 and right.flag == 1:
                        res_flag, op, l_n, r_n, op_cost = 1, "-", right.node, left.node, 1
                    else:  # -1 та -1 -> -(A + B)
                        res_flag, op, l_n, r_n, op_cost = -1, "+", left.node, right.node, 0
                else:  # mode == "mul"
                    if left.flag == 0 and right.flag == 0:
                        res_flag, op, l_n, r_n, op_cost = 0, "*", left.node, right.node, 0
                    elif left.flag == 0 and right.flag == 1:
                        res_flag, op, l_n, r_n, op_cost = 0, "/", left.node, right.node, 1
                    elif left.flag == 1 and right.flag == 0:
                        res_flag, op, l_n, r_n, op_cost = 0, "/", right.node, left.node, 1
                    else:  # 1 та 1 -> /(A * B)
                        res_flag, op, l_n, r_n, op_cost = 1, "*", left.node, right.node, 0

                new_h = max(left.height, right.height) + 1
                new_tc = _merge_tier_counts(left.tier_counts, right.tier_counts, new_h)
                new_cost = left.costly_ops + right.costly_ops + op_cost
                cand = _DPState(
                    flag=res_flag,
                    node=BinOpNode(op, l_n, r_n),
                    height=new_h,
                    tier_counts=new_tc,
                    costly_ops=new_cost,
                )

                if best_state is None or cand.score() < best_state.score():
                    best_state = cand

            dp[i][j] = best_state

    final_state = dp[0][k - 1]
    assert final_state is not None
    return final_state.flag, final_state.node


def build_parallel_tree(node: ASTNode) -> ASTNode:
    """Рекурсивно перетворює AST у збалансоване дерево паралельної форми."""
    if isinstance(node, (NumNode, VarNode)):
        return node

    if isinstance(node, FuncNode):
        return FuncNode(node.name, [build_parallel_tree(arg) for arg in node.args])

    if isinstance(node, UnaryNode):
        # Передаємо через адитивне згортання (розкриває дужки типу -(a-b))
        terms = _flatten_add_raw(node, sign=1)
        balanced_terms = [(s, build_parallel_tree(t)) for s, t in terms]
        if len(balanced_terms) == 1:
            s, t = balanced_terms[0]
            return UnaryNode("-", t) if s < 0 else t
        res_sign, res_node = _balance_chain_dp(balanced_terms, mode="add")
        return UnaryNode("-", res_node) if res_sign < 0 else res_node

    if isinstance(node, BinOpNode):
        if node.op in ("+", "-"):
            terms = _flatten_add_raw(node, sign=1)
            balanced_terms: List[Tuple[int, ASTNode]] = []
            for s, t in terms:
                bt = build_parallel_tree(t)
                # Якщо після балансування добутку вийшов унарний мінус — враховуємо його знак
                if isinstance(bt, UnaryNode) and bt.op == "-":
                    balanced_terms.append((-s, bt.operand))
                else:
                    balanced_terms.append((s, bt))
            res_sign, res_node = _balance_chain_dp(balanced_terms, mode="add")
            return UnaryNode("-", res_node) if res_sign < 0 else res_node

        if node.op in ("*", "/"):
            sign, factors = _flatten_mul_raw(node, is_div=False)
            balanced_factors = [
                (1 if is_div else 0, build_parallel_tree(f)) for is_div, f in factors
            ]
            res_div, res_node = _balance_chain_dp(balanced_factors, mode="mul")
            if res_div == 1:
                res_node = BinOpNode("/", NumNode(1.0), res_node)
            return UnaryNode("-", res_node) if sign < 0 else res_node

    return node


def assign_tiers_and_ids(root: ASTNode) -> Dict[int, List[ASTNode]]:
    """
    Призначає кожній вершині номер ярусу (level) та наскрізний номер операції (#id)
    знизу вгору зліва направо, повертає словник {номер_ярусу: [вузли_операцій]}.
    """
    tiers: Dict[int, List[ASTNode]] = {}

    def _calc_levels(node: ASTNode) -> int:
        if isinstance(node, (NumNode, VarNode)):
            node.level = 0
            node.op_id = None
            return 0
        if isinstance(node, UnaryNode):
            node.level = _calc_levels(node.operand) + 1
            tiers.setdefault(node.level, []).append(node)
            return node.level
        if isinstance(node, FuncNode):
            arg_lvls = [_calc_levels(a) for a in node.args]
            node.level = (max(arg_lvls) if arg_lvls else 0) + 1
            tiers.setdefault(node.level, []).append(node)
            return node.level
        if isinstance(node, BinOpNode):
            l_lvl = _calc_levels(node.left)
            r_lvl = _calc_levels(node.right)
            node.level = max(l_lvl, r_lvl) + 1
            tiers.setdefault(node.level, []).append(node)
            return node.level
        return 0

    _calc_levels(root)

    op_counter = 1
    for lvl in sorted(tiers.keys()):
        for op_node in tiers[lvl]:
            op_node.op_id = op_counter
            op_counter += 1

    return tiers


# =============================================================================
# 5. ВІЗУАЛІЗАЦІЯ ДЕРЕВА ТА ЗВІТ ПРО РОЗПАРАЛЕЛЮВАННЯ
# =============================================================================

def format_tree_ascii(node: ASTNode, prefix: str = "", is_last: bool = True, is_root: bool = True) -> str:
    """Формує наочне текстове (Unicode) зображення дерева паралельної форми."""
    connector = "" if is_root else ("└── " if is_last else "├── ")

    if isinstance(node, NumNode):
        label = f"{format_number(node.value)}"
        children: List[ASTNode] = []
    elif isinstance(node, VarNode):
        label = f"{node.name}"
        children = []
    elif isinstance(node, UnaryNode):
        label = f"({node.op}) [Ярус {node.level}, #{node.op_id}]"
        children = [node.operand]
    elif isinstance(node, FuncNode):
        label = f"{node.name}() [Ярус {node.level}, #{node.op_id}]"
        children = node.args
    elif isinstance(node, BinOpNode):
        label = f"({node.op}) [Ярус {node.level}, #{node.op_id}]"
        children = [node.left, node.right]
    else:
        label = str(node)
        children = []

    lines = [f"{prefix}{connector}{label}"]
    child_prefix = "" if is_root else (prefix + ("    " if is_last else "│   "))

    for idx, child in enumerate(children):
        last_child = idx == len(children) - 1
        lines.append(format_tree_ascii(child, child_prefix, last_child, is_root=False))

    return "\n".join(lines)


def _node_short_ref(node: ASTNode) -> str:
    if isinstance(node, (NumNode, VarNode)):
        return node.to_str()
    return f"R{node.op_id}"


def format_tiers_summary(tiers: Dict[int, List[ASTNode]]) -> List[str]:
    """Повертає пошаровий опис операцій (ЯПФ)."""
    lines: List[str] = []
    for lvl in sorted(tiers.keys()):
        ops_desc: List[str] = []
        for n in tiers[lvl]:
            if isinstance(n, BinOpNode):
                ops_desc.append(
                    f"#{n.op_id}: {_node_short_ref(n.left)} {n.op} {_node_short_ref(n.right)}"
                )
            elif isinstance(n, UnaryNode):
                ops_desc.append(f"#{n.op_id}: {n.op}{_node_short_ref(n.operand)}")
            elif isinstance(n, FuncNode):
                a_s = ", ".join(_node_short_ref(a) for a in n.args)
                ops_desc.append(f"#{n.op_id}: {n.name}({a_s})")
        lines.append(f"  Ярус {lvl} (ширина {len(tiers[lvl])}): " + "  |  ".join(ops_desc))
    return lines


def process_expression(
    expr: str,
    enable_simplification: bool = True,
    fold_pure_numeric: bool = False,
) -> Optional[ASTNode]:
    """
    Повний цикл ЛР №2 для одного виразу:
    1. Лексико-синтаксична перевірка (ЛР №1).
    2. Парсинг в AST.
    3. Пошук ділень на нуль (явних і прихованих).
    4. Спрощення (за потреби) та побудова збалансованого дерева паралельної форми.
    5. Виведення дерева, ЯПФ, метрик та обчисленого значення (для числових тестів).
    """
    analyzer = SyntaxAnalyzerFSM()
    errors = analyzer.analyze(expr)
    if errors:
        print(format_report(expr, errors))
        return None

    tokens, _ = Lexer().tokenize(expr)
    raw_ast = RecursiveDescentParser(tokens).parse()

    # Крок 1: Перевірка на ділення на 0
    zero_issues = detect_division_by_zero(raw_ast)
    if zero_issues:
        print(f"Вираз: {expr}")
        print(f"ПОМИЛКА! Виявлено ділення на нуль ({len(zero_issues)} проблемних терм(ів)):")
        for issue in zero_issues:
            print(
                f"  - Терм #{issue.term_index} [{issue.term_str}]: {issue.reason}"
            )
        return None

    # Крок 2: Алгебраїчне спрощення (для виразів зі змінними або якщо увімкнено fold_pure_numeric)
    working_ast = raw_ast
    simplified_note = None
    if enable_simplification and (raw_ast.has_variables_or_funcs() or fold_pure_numeric):
        candidate = simplify_ast(raw_ast)
        if candidate.count_ops() < raw_ast.count_ops():
            working_ast = candidate
            simplified_note = working_ast.to_str()

    # Крок 3: Побудова дерева паралельної форми мінімальної висоти і макс. ширини
    parallel_tree = build_parallel_tree(working_ast)
    tiers = assign_tiers_and_ids(parallel_tree)

    height = max(tiers.keys(), default=0)
    max_width = max((len(v) for v in tiers.values()), default=0)
    total_ops = sum(len(v) for v in tiers.values())
    speedup = (total_ops / height) if height > 0 else 1.0

    parallel_form_str = (
        parallel_tree.to_explicit_parens()
        if isinstance(parallel_tree, BinOpNode)
        else parallel_tree.to_str()
    )

    print(f"Вхідний вираз:      {expr}")
    if simplified_note is not None:
        print(f"Після спрощення:    {simplified_note}")
    print(f"Паралельна форма:   {parallel_form_str}")
    print(
        f"Метрики дерева:     Висота (ярусів) = {height}, "
        f"Макс. ширина = {max_width}, Операцій = {total_ops}, "
        f"Прискорення S = {speedup:.2f}"
    )

    if not parallel_tree.has_variables_or_funcs():
        val = parallel_tree.evaluate()
        print(f"Обчислене значення: {format_number(val)}")

    print("\nЯрусно-паралельна форма (ЯПФ):")
    for line in format_tiers_summary(tiers):
        print(line)

    print("\nДерево паралельної форми:")
    print(format_tree_ascii(parallel_tree))
    return parallel_tree


def run_lab2_tests() -> None:
    tests = [
        ("Приклад із пам'ятки", "a+b*c + k - x - d - e - f/g/h/q"),
        ("Приклад із методички (Рис. 1)", "(A+B)+C/D+G*(K/L+M+N)"),
        ("M1 (Додавання)", "a+b+c+d+e+f+g+h"),
        ("M2 (Віднімання)", "a-b-c-d-e-f-g-h"),
        ("M3 (Ділення)", "a/b/c/d/e/f/g/h"),
        ("M4 (Пріоритетність)", "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j"),
        ("P1 (Дужки з '+')", "a+(b+c+d+(e+f)+g)+h"),
        ("P2 (Дужки з '-')", "a-((b-c-d)-(e-f)-g)-h"),
        ("E1 (Числовий = 0.125)", "5040/8/7/6/5/4/3/2"),
        ("E2 (Числовий = -35)", "10-9-8-7-6-5-4-3-2-1"),
        ("E3 (Числовий = 39)", "64-(32-16)-8-(4-2-1)"),
        ("S1 (Спрощення)", "-(-i)/1.0 + 0 - 0*k*h + 2 - 4.8/2 + 1*e/2"),
        ("S2 (Ділення на 0)", "a*2/0 + b/(b+b*0-1*b) - 1/(c*2*4.76*(1-2+1))"),
    ]

    for name, expr in tests:
        print("=" * 80)
        print(f"ТЕСТ: {name}")
        print("=" * 80)
        process_expression(expr)
        print()


if __name__ == "__main__":
    run_lab2_tests()
    print("=" * 80)
    print("Інтерактивний режим ЛР №2 (введіть порожній рядок для виходу):")
    while True:
        try:
            user_expr = input("\nВведіть вираз > ").strip()
        except EOFError:
            break
        if not user_expr:
            break
        process_expression(user_expr)
