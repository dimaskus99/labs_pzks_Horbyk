from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Tuple, Optional


class TokenType(Enum):
    """Типи лексем, що виділяються лексичним аналізатором."""
    NUMBER = auto()       # Цілі та дробові десяткові константи (125, 0.71)
    IDENT = auto()        # Ідентифікатори змінних або функцій (a, var_2, sin)
    OP = auto()           # Алгебраїчні операції (+, -, *, /)
    LPAREN = auto()       # Відкриваюча кругла дужка (
    RPAREN = auto()       # Закриваюча кругла дужка )
    COMMA = auto()        # Роздільник аргументів функції ,
    INVALID_NUM = auto()  # Некоректно записане число або ідентифікатор з цифри (2v, 0.72.3, .3)
    UNKNOWN = auto()      # Невідомий символ граматики ($, #, ^, [, ] тощо)
    EOF = auto()          # Кінець виразу


@dataclass
class Token:
    type: TokenType
    value: str
    pos: int


@dataclass
class AnalysisError:
    pos: int
    message: str
    category: str = "Синтаксична"  # "Лексична" або "Синтаксична"


class State(Enum):
    """Стани кінцевого автомата синтаксичного аналізатора."""
    S0_START = auto()             # Початок виразу
    S1_AFTER_UNARY = auto()       # Після унарного оператора (+ або -)
    S2_AFTER_BIN_OP = auto()      # Після бінарного оператора (+, -, *, /)
    S2_AFTER_UNKNOWN_OP = auto()  # Стан відновлення після невідомого символу
    S3_AFTER_IDENT = auto()       # Після ідентифікатора (змінна або ім'я функції)
    S4_AFTER_VALUE = auto()       # Після константи або закриваючої дужки ')'
    S5_PAREN_OPEN = auto()        # Одразу після '(' звичайного підвиразу
    S6_FUNC_OPEN = auto()         # Одразу після '(' виклику функції
    S7_AFTER_COMMA = auto()       # Одразу після ',' у списку аргументів функції
    S8_END = auto()               # Кінцевий стан


class Lexer:
    """Лексичний аналізатор арифметичного виразу."""

    OPERATORS = {"+", "-", "*", "/"}

    @staticmethod
    def _is_latin_letter(ch: str) -> bool:
        return ("a" <= ch <= "z") or ("A" <= ch <= "Z")

    @staticmethod
    def _is_digit(ch: str) -> bool:
        return "0" <= ch <= "9"

    def tokenize(self, expr: str) -> Tuple[List[Token], List[AnalysisError]]:
        tokens: List[Token] = []
        errors: List[AnalysisError] = []
        i = 0
        n = len(expr)

        while i < n:
            ch = expr[i]

            # Пропуск пробілів і символів табуляції
            if ch.isspace():
                i += 1
                continue

            # Алгебраїчні оператори
            if ch in self.OPERATORS:
                tokens.append(Token(TokenType.OP, ch, i))
                i += 1
                continue

            # Дужки та роздільник аргументів
            if ch == "(":
                tokens.append(Token(TokenType.LPAREN, ch, i))
                i += 1
                continue
            if ch == ")":
                tokens.append(Token(TokenType.RPAREN, ch, i))
                i += 1
                continue
            if ch == ",":
                tokens.append(Token(TokenType.COMMA, ch, i))
                i += 1
                continue

            # Ідентифікатор: починається з латинської літери або '_'
            if self._is_latin_letter(ch) or ch == "_":
                start = i
                while i < n and (
                    self._is_latin_letter(expr[i])
                    or self._is_digit(expr[i])
                    or expr[i] == "_"
                ):
                    i += 1
                tokens.append(Token(TokenType.IDENT, expr[start:i], start))
                continue

            # Числова константа або некоректний токен, що починається з цифри чи крапки
            if self._is_digit(ch) or ch == ".":
                start = i
                while i < n and (
                    self._is_latin_letter(expr[i])
                    or self._is_digit(expr[i])
                    or expr[i] in "_."
                ):
                    i += 1
                lexeme = expr[start:i]

                has_alpha_or_underscore = any(
                    self._is_latin_letter(c) or c == "_" for c in lexeme
                )
                dot_count = lexeme.count(".")

                if lexeme == ".":
                    errors.append(
                        AnalysisError(
                            start,
                            "Окрема крапка '.' не є коректною константою",
                            "Лексична",
                        )
                    )
                    tokens.append(Token(TokenType.UNKNOWN, lexeme, start))
                elif has_alpha_or_underscore:
                    if dot_count > 0:
                        msg = (
                            f"Некоректна дробова константа або ідентифікатор "
                            f"'{lexeme}'"
                        )
                    else:
                        msg = (
                            f"Некоректний ідентифікатор або константа '{lexeme}' "
                            f"(ідентифікатор не може починатися з цифри)"
                        )
                    errors.append(AnalysisError(start, msg, "Лексична"))
                    tokens.append(Token(TokenType.INVALID_NUM, lexeme, start))
                elif dot_count == 0:
                    tokens.append(Token(TokenType.NUMBER, lexeme, start))
                elif dot_count == 1:
                    if lexeme.startswith("."):
                        errors.append(
                            AnalysisError(
                                start,
                                f"Неповний формат дробового числа '{lexeme}' "
                                f"(відсутня ціла частина)",
                                "Лексична",
                            )
                        )
                        tokens.append(Token(TokenType.INVALID_NUM, lexeme, start))
                    elif lexeme.endswith("."):
                        errors.append(
                            AnalysisError(
                                start + len(lexeme) - 1,
                                f"Неповний формат дробового числа '{lexeme}' "
                                f"(відсутня дробова частина)",
                                "Лексична",
                            )
                        )
                        tokens.append(Token(TokenType.INVALID_NUM, lexeme, start))
                    else:
                        tokens.append(Token(TokenType.NUMBER, lexeme, start))
                else:
                    # Більше однієї десяткової крапки
                    first_dot = lexeme.find(".")
                    if lexeme.startswith("."):
                        errors.append(
                            AnalysisError(
                                start,
                                f"Неповний формат дробового числа '{lexeme}' "
                                f"(відсутня ціла частина)",
                                "Лексична",
                            )
                        )
                    for idx, c in enumerate(lexeme):
                        if c == "." and idx > first_dot:
                            errors.append(
                                AnalysisError(
                                    start + idx,
                                    f"Зайва десяткова крапка в дробовому числі "
                                    f"'{lexeme}'",
                                    "Лексична",
                                )
                            )
                    tokens.append(Token(TokenType.INVALID_NUM, lexeme, start))
                continue

            # Усі інші символи вважаються невідомими
            errors.append(
                AnalysisError(i, f"Невідомий символ '{ch}'", "Лексична")
            )
            tokens.append(Token(TokenType.UNKNOWN, ch, i))
            i += 1

        tokens.append(Token(TokenType.EOF, "", n))
        return tokens, errors


class SyntaxAnalyzerFSM:
    """
    Синтаксичний аналізатор арифметичного виразу на основі кінцевого автомата
    зі стеком контекстів дужок (звичайні дужки / виклик функції).
    """

    def __init__(self) -> None:
        self.lexer = Lexer()

    def analyze(self, expr: str) -> List[AnalysisError]:
        tokens, errors = self.lexer.tokenize(expr)

        state = State.S0_START
        # Стек відкритих дужок: кортеж (тип_контексту: "PAREN" | "FUNC", позиція)
        paren_stack: List[Tuple[str, int]] = []
        prev_token: Optional[Token] = None

        for tok in tokens:
            t = tok.type

            # --- Обробка невідомого символу (відновлення стану) ---
            if t == TokenType.UNKNOWN:
                if state in (State.S3_AFTER_IDENT, State.S4_AFTER_VALUE):
                    state = State.S2_AFTER_UNKNOWN_OP
                prev_token = tok
                continue

            # --- Кінець виразу (EOF) ---
            if t == TokenType.EOF:
                if state == State.S0_START:
                    if not errors:
                        errors.append(
                            AnalysisError(0, "Порожній арифметичний вираз")
                        )
                elif state in (State.S1_AFTER_UNARY, State.S2_AFTER_BIN_OP):
                    op_val = prev_token.value if prev_token else "?"
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            f"Неочікуваний кінець виразу після оператора '{op_val}'",
                        )
                    )
                elif state == State.S7_AFTER_COMMA:
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Неочікуваний кінець виразу після роздільника ','",
                        )
                    )
                elif state in (State.S5_PAREN_OPEN, State.S6_FUNC_OPEN):
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Неочікуваний кінець виразу після відкриваючої дужки '('",
                        )
                    )

                # Перевірка всіх незакритих відкриваючих дужок
                for ctx_type, open_pos in paren_stack:
                    kind = "функції" if ctx_type == "FUNC" else "підвиразу"
                    errors.append(
                        AnalysisError(
                            open_pos,
                            f"Відкриваюча дужка '(' ({kind}) не має парної закриваючої",
                        )
                    )
                state = State.S8_END
                break

            # --- Ідентифікатор (IDENT) ---
            if t == TokenType.IDENT:
                if state in (
                    State.S0_START,
                    State.S1_AFTER_UNARY,
                    State.S2_AFTER_BIN_OP,
                    State.S2_AFTER_UNKNOWN_OP,
                    State.S5_PAREN_OPEN,
                    State.S6_FUNC_OPEN,
                    State.S7_AFTER_COMMA,
                ):
                    state = State.S3_AFTER_IDENT
                elif state in (State.S3_AFTER_IDENT, State.S4_AFTER_VALUE):
                    prev_val = prev_token.value if prev_token else ""
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            f"Відсутній оператор між '{prev_val}' та '{tok.value}'",
                        )
                    )
                    state = State.S3_AFTER_IDENT
                prev_token = tok
                continue

            # --- Числова константа або лексично некоректний операнд ---
            if t in (TokenType.NUMBER, TokenType.INVALID_NUM):
                if state in (
                    State.S0_START,
                    State.S1_AFTER_UNARY,
                    State.S2_AFTER_BIN_OP,
                    State.S2_AFTER_UNKNOWN_OP,
                    State.S5_PAREN_OPEN,
                    State.S6_FUNC_OPEN,
                    State.S7_AFTER_COMMA,
                ):
                    state = State.S4_AFTER_VALUE
                elif state in (State.S3_AFTER_IDENT, State.S4_AFTER_VALUE):
                    prev_val = prev_token.value if prev_token else ""
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            f"Відсутній оператор між '{prev_val}' та '{tok.value}'",
                        )
                    )
                    state = State.S4_AFTER_VALUE
                prev_token = tok
                continue

            # --- Оператори (+, -, *, /) ---
            if t == TokenType.OP:
                if state in (State.S3_AFTER_IDENT, State.S4_AFTER_VALUE, State.S2_AFTER_UNKNOWN_OP):
                    # Коректний бінарний оператор
                    state = State.S2_AFTER_BIN_OP
                elif state in (
                    State.S0_START,
                    State.S5_PAREN_OPEN,
                    State.S6_FUNC_OPEN,
                    State.S7_AFTER_COMMA,
                ):
                    # Унарні '+' та '-' дозволені на початку виразу, після '(' та після ','
                    if tok.value in ("+", "-"):
                        state = State.S1_AFTER_UNARY
                    else:
                        if state == State.S0_START:
                            ctx_msg = "на початку виразу"
                        elif state == State.S7_AFTER_COMMA:
                            ctx_msg = "після ','"
                        else:
                            ctx_msg = "після '('"
                        errors.append(
                            AnalysisError(
                                tok.pos,
                                f"Неочікуваний оператор '{tok.value}' {ctx_msg}",
                            )
                        )
                        # Відновлення: ігноруємо зайвий оператор, стан не змінюємо
                elif state in (State.S1_AFTER_UNARY, State.S2_AFTER_BIN_OP):
                    prev_val = prev_token.value if prev_token else "?"
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            f"Неочікуваний оператор '{tok.value}' після оператора '{prev_val}'",
                        )
                    )
                    state = State.S2_AFTER_BIN_OP
                prev_token = tok
                continue

            # --- Відкриваюча дужка '(' ---
            if t == TokenType.LPAREN:
                if state == State.S3_AFTER_IDENT:
                    # Виклик функції: <ідентифікатор>(
                    paren_stack.append(("FUNC", tok.pos))
                    state = State.S6_FUNC_OPEN
                elif state in (
                    State.S0_START,
                    State.S1_AFTER_UNARY,
                    State.S2_AFTER_BIN_OP,
                    State.S2_AFTER_UNKNOWN_OP,
                    State.S5_PAREN_OPEN,
                    State.S6_FUNC_OPEN,
                    State.S7_AFTER_COMMA,
                ):
                    # Звичайна відкриваюча дужка підвиразу
                    paren_stack.append(("PAREN", tok.pos))
                    state = State.S5_PAREN_OPEN
                elif state == State.S4_AFTER_VALUE:
                    prev_val = prev_token.value if prev_token else ""
                    if prev_token and prev_token.type in (
                        TokenType.NUMBER,
                        TokenType.INVALID_NUM,
                    ):
                        msg = (
                            f"Відсутній оператор між '{prev_val}' та '(' "
                            f"(або некоректний ідентифікатор функції '{prev_val}')"
                        )
                    else:
                        msg = f"Відсутній оператор між '{prev_val}' та '('"
                    errors.append(AnalysisError(tok.pos, msg))
                    paren_stack.append(("PAREN", tok.pos))
                    state = State.S5_PAREN_OPEN
                prev_token = tok
                continue

            # --- Закриваюча дужка ')' ---
            if t == TokenType.RPAREN:
                if not paren_stack:
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Зайва закриваюча дужка ')' без парної відкриваючої",
                        )
                    )
                    # Відновлення: пропускаємо зайву дужку, стан не змінюємо
                    prev_token = tok
                    continue

                if state in (State.S3_AFTER_IDENT, State.S4_AFTER_VALUE, State.S2_AFTER_UNKNOWN_OP):
                    paren_stack.pop()
                    state = State.S4_AFTER_VALUE
                elif state == State.S6_FUNC_OPEN:
                    # Коректний виклик функції без аргументів, напр. g()
                    paren_stack.pop()
                    state = State.S4_AFTER_VALUE
                elif state == State.S5_PAREN_OPEN:
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Порожні дужки '()' не допускаються (окрім виклику функції)",
                        )
                    )
                    paren_stack.pop()
                    state = State.S4_AFTER_VALUE
                elif state == State.S7_AFTER_COMMA:
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Пропущено аргумент функції після ',', знайдено ')'",
                        )
                    )
                    paren_stack.pop()
                    state = State.S4_AFTER_VALUE
                elif state in (State.S1_AFTER_UNARY, State.S2_AFTER_BIN_OP):
                    prev_val = prev_token.value if prev_token else "?"
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            f"Неочікуваний токен ')' після оператора '{prev_val}'",
                        )
                    )
                    paren_stack.pop()
                    state = State.S4_AFTER_VALUE
                prev_token = tok
                continue

            # --- Кома ',' (роздільник аргументів функції) ---
            if t == TokenType.COMMA:
                in_func_top = bool(paren_stack and paren_stack[-1][0] == "FUNC")

                if state in (State.S3_AFTER_IDENT, State.S4_AFTER_VALUE, State.S2_AFTER_UNKNOWN_OP):
                    if in_func_top:
                        state = State.S7_AFTER_COMMA
                    else:
                        errors.append(
                            AnalysisError(
                                tok.pos,
                                "Роздільник ',' недопустимий поза списком аргументів функції",
                            )
                        )
                        state = State.S7_AFTER_COMMA
                elif state == State.S6_FUNC_OPEN:
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Пропущено перший аргумент функції перед ','",
                        )
                    )
                    state = State.S7_AFTER_COMMA
                elif state == State.S7_AFTER_COMMA:
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Пропущено аргумент функції між комами ','",
                        )
                    )
                    state = State.S7_AFTER_COMMA
                elif state in (State.S1_AFTER_UNARY, State.S2_AFTER_BIN_OP):
                    prev_val = prev_token.value if prev_token else "?"
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            f"Неочікуваний токен ',' після оператора '{prev_val}'",
                        )
                    )
                    state = State.S7_AFTER_COMMA
                else:
                    errors.append(
                        AnalysisError(
                            tok.pos,
                            "Неочікуваний роздільник ','",
                        )
                    )
                    state = State.S7_AFTER_COMMA
                prev_token = tok
                continue

        # Сортування помилок за позицією зліва направо
        errors.sort(key=lambda e: e.pos)
        return errors


def format_report(expr: str, errors: List[AnalysisError]) -> str:
    """Форматує результат аналізу з нумерацією позицій та вказівниками '^'."""
    max_pos = max((e.pos for e in errors), default=0)
    width = max(len(expr), max_pos + 1 if errors else len(expr))

    pos_line = "".join(str(i % 10) for i in range(width))
    pointer_chars = [" "] * width
    for err in errors:
        if 0 <= err.pos < width:
            pointer_chars[err.pos] = "^"
    pointer_line = "".join(pointer_chars)

    lines = [
        f"[pos]   {pos_line}",
        f"[expr]  {expr}",
        f"[point] {pointer_line}",
    ]

    if not errors:
        lines.append("Помилок не знайдено. Вираз коректний.")
    else:
        lines.append(f"Знайдено помилок: {len(errors)}")
        for idx, err in enumerate(errors, start=1):
            lines.append(
                f"  {idx}. [{err.category}] {err.message} (позиція {err.pos})"
            )
    return "\n".join(lines)


def run_test_suite() -> None:
    analyzer = SyntaxAnalyzerFSM()

    valid_tests = [
        ("Коректний 1", "a + b * (c - 4.5) / d"),
        ("Коректний 2", "-f2(t) + g() / func(-t / q, f(4 - t), -(x + 2) * (y - 2))"),
    ]

    memo_example = [
        ("Приклад із пам'ятки", "-a ++ b - 2v*func((t+2 -, sin(x/*2.01.2), )/8(-)**"),
    ]

    single_tests = [
        ("Одиночний 1", "*a + nb -"),
        ("Одиночний 2", "a ++ nb /* k -+/ g"),
        ("Одиночний 3", "a^b$c - d#h + q%t + !b&(z|t)"),
        ("Одиночний 4", "x + var1 + var_2 + _var_3 + var#4 + var!5 + 6var_ + $7 + ?8"),
        ("Одиночний 5", "125 + 2nb - 0xAB * 0x0R + 0b010 * 0b20 + ABh * 0Rh + 010b*20b"),
        ("Одиночний 6", "0.71/0.72.3 + .3 + 127.0.0.1*8. + 6.07ab - 9f.89hgt"),
        ("Одиночний 7", ")a+b( -(g+h)(g-k))*()) + (-b(t-2*x*(5) + A[7][2-x]"),
        ("Одиночний 8", "2(t) - f2(t) + g()/h(2, )*func(-t/q, f(4-t), -(x+2)*(y-2))"),
    ]

    general_tests = [
        ("Загальний 1", "/a*b**c + m)*a*b + a*c - a*smn(j*k/m + m"),
        ("Загальний 2", '-cos(-&t))/(*(*f)(127.0.0.1, "/dev/null", (t==0)?4more_errors:b^2) - .5'),
        ("Загальний 3", "//(*0)- an*0p(a+b)-1.000.5//6(*f(-b, 1.8-0*(2-6) %1 + (++a)/(6x^2+4x-1) + d/dt*(smn(at+q)/(4cos(at)-ht^2)"),
        ("Загальний 4", "-(-5x((int*)exp())/t - 3.14.15k/(2x^2-5x-1)*y - A[N*(i++)+j]"),
        ("Загальний 5", "-(-exp(3et/4.0.2, 2i-1)/L + )((void*)*f()) + ((i++) + (++i/(i--))/k//) + 6.000.500.5"),
        ("Загальний 6", "**f(*k, -p+1, ))2.1.1 + 1.8q((-5x ++ i)"),
        ("Загальний 7", "/.1(2x^2-5x+7)-(-i)+ (j++)/0 - )(*f)(2, 7-x, )/q + send(-(2x+7)/A[j, i], 127.0.0.1 ) + )/"),
        ("Загальний 8", "*101*1#(t-q)(t+q)//dt - (int*)f(8t, -(k/h)A[i+6.]), exp(), ))(t-k*8.00.1/.0"),
    ]

    def print_group(title: str, tests: List[Tuple[str, str]]) -> None:
        print("=" * 80)
        print(title)
        print("=" * 80)
        for name, expr in tests:
            print(f"\n--- {name} ---")
            errs = analyzer.analyze(expr)
            print(format_report(expr, errs))

    print_group("КОРЕКТНІ ВИРАЗИ", valid_tests)
    print_group("ПРИКЛАД ІЗ ПАМ'ЯТКИ", memo_example)
    print_group("ОДИНОЧНІ ТЕСТИ ЛР1", single_tests)
    print_group("ЗАГАЛЬНІ ТЕСТИ ЛР1", general_tests)


if __name__ == "__main__":
    run_test_suite()
    print("\n" + "=" * 80)
    print("Інтерактивний режим (введіть порожній рядок для виходу):")
    analyzer = SyntaxAnalyzerFSM()
    while True:
        try:
            user_expr = input("\nВведіть вираз > ").strip()
        except EOFError:
            break
        if not user_expr:
            break
        errs = analyzer.analyze(user_expr)
        print(format_report(user_expr, errs))
