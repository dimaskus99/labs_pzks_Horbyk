from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

from lab1_analyzer import Lexer, SyntaxAnalyzerFSM, format_report
from lab2_parallel_tree import (
    ASTNode,
    BinOpNode,
    FuncNode,
    NumNode,
    RecursiveDescentParser,
    UnaryNode,
    VarNode,
    _flatten_add_raw,
    _flatten_mul_raw,
    assign_tiers_and_ids,
    build_parallel_tree,
    format_number,
    format_tree_ascii,
)


# =============================================================================
# 1. ДОПОМІЖНІ ФУНКЦІЇ: ФОРМАТУВАННЯ, КАНОНІЧНІ КЛЮЧІ, ПЕРЕВІРКА ЕКВІВАЛЕНТНОСТІ
# =============================================================================

def pretty_expr(node: ASTNode) -> str:
    """Акуратне текстове представлення AST без зайвих дужок."""
    if isinstance(node, NumNode):
        return format_number(node.value)
    if isinstance(node, VarNode):
        return node.name
    if isinstance(node, FuncNode):
        return f"{node.name}({', '.join(pretty_expr(a) for a in node.args)})"
    if isinstance(node, UnaryNode):
        inner = pretty_expr(node.operand)
        if isinstance(node.operand, BinOpNode) and node.operand.op in ("+", "-"):
            return f"{node.op}({inner})"
        if isinstance(node.operand, UnaryNode):
            return f"{node.op}({inner})"
        return f"{node.op}{inner}"
    if isinstance(node, BinOpNode):
        prec = 1 if node.op in ("+", "-") else 2

        left_s = pretty_expr(node.left)
        if isinstance(node.left, BinOpNode):
            l_prec = 1 if node.left.op in ("+", "-") else 2
            if l_prec < prec:
                left_s = f"({left_s})"

        right_s = pretty_expr(node.right)
        if isinstance(node.right, UnaryNode):
            right_s = f"({right_s})"
        elif isinstance(node.right, BinOpNode):
            r_prec = 1 if node.right.op in ("+", "-") else 2
            if r_prec < prec or (r_prec == prec and node.op in ("-", "/")):
                right_s = f"({right_s})"

        if node.op in ("+", "-"):
            return f"{left_s} {node.op} {right_s}"
        return f"{left_s}{node.op}{right_s}"
    return node.to_str()


def split_mul_term(sign: int, node: ASTNode) -> Tuple[int, List[ASTNode], List[ASTNode]]:
    """Розбиває терм на (знак, список_множників_чисельника, список_дільників_знаменника)."""
    m_sign, raw_factors = _flatten_mul_raw(node, is_div=False)
    total_sign = sign * m_sign
    num_f: List[ASTNode] = []
    den_f: List[ASTNode] = []
    for is_div, f in raw_factors:
        if isinstance(f, NumNode):
            if f.value < 0:
                total_sign = -total_sign
                f = NumNode(abs(f.value))
            if abs(f.value - 1.0) < 1e-12:
                continue  # Нейтральний множник/дільник 1 опускаємо
        if is_div:
            den_f.append(f)
        else:
            num_f.append(f)
    return total_sign, num_f, den_f


def build_mul_term(num_f: List[ASTNode], den_f: List[ASTNode]) -> Tuple[int, ASTNode]:
    """Збирає мультиплікативний терм із чисельника та знаменника, виносячи унарні знаки."""
    sign = 1
    clean_num: List[ASTNode] = []
    clean_den: List[ASTNode] = []

    for f in num_f:
        if isinstance(f, UnaryNode) and f.op == "-":
            sign = -sign
            f = f.operand
        if isinstance(f, NumNode) and abs(f.value - 1.0) < 1e-12:
            continue
        clean_num.append(f)

    for f in den_f:
        if isinstance(f, UnaryNode) and f.op == "-":
            sign = -sign
            f = f.operand
        if isinstance(f, NumNode) and abs(f.value - 1.0) < 1e-12:
            continue
        clean_den.append(f)

    if not clean_num:
        acc: ASTNode = NumNode(1.0)
    else:
        acc = clean_num[0]
        for f in clean_num[1:]:
            acc = BinOpNode("*", acc, f)

    for f in clean_den:
        acc = BinOpNode("/", acc, f)

    return sign, acc


def build_sum_from_terms(terms: List[Tuple[int, ASTNode]]) -> ASTNode:
    """Збирає адитивний вираз із непорожнього списку (знак, вузол)."""
    if not terms:
        return NumNode(0.0)
    first_s, first_n = terms[0]
    acc: ASTNode = UnaryNode("-", first_n) if first_s < 0 else first_n
    for s, n in terms[1:]:
        acc = BinOpNode("+" if s > 0 else "-", acc, n)
    return acc


def negate_additive(node: ASTNode) -> ASTNode:
    """Інвертує знаки всіх доданків у адитивному виразі."""
    raw = _flatten_add_raw(node, sign=1)
    flipped = [(-s, t) for s, t in raw]
    return build_sum_from_terms(flipped)


def canonical_key(node: ASTNode) -> str:
    """
    Структурний канонічний ключ виразу (інваріантний до перестановки доданків
    та співмножників на одному рівні, але розрізняє винесені/розкриті дужки).
    """
    if isinstance(node, NumNode):
        return f"N:{format_number(node.value)}"
    if isinstance(node, VarNode):
        return f"V:{node.name}"
    if isinstance(node, FuncNode):
        args_k = ",".join(canonical_key(a) for a in node.args)
        return f"F:{node.name}({args_k})"

    if isinstance(node, BinOpNode) and node.op in ("+", "-"):
        terms = _flatten_add_raw(node, sign=1)
        term_keys: List[str] = []
        for s, t in terms:
            ts, nf, df = split_mul_term(s, t)
            nf_k = "*".join(sorted(canonical_key(x) for x in nf)) or "1"
            df_k = "*".join(sorted(canonical_key(x) for x in df))
            body = f"{nf_k}/{df_k}" if df_k else nf_k
            term_keys.append(f"{'+' if ts > 0 else '-'}{body}")
        term_keys.sort()
        return "ADD(" + ";".join(term_keys) + ")"

    if isinstance(node, UnaryNode):
        if isinstance(node.operand, BinOpNode) and node.operand.op in ("+", "-"):
            terms = _flatten_add_raw(node, sign=1)
            term_keys = []
            for s, t in terms:
                ts, nf, df = split_mul_term(s, t)
                nf_k = "*".join(sorted(canonical_key(x) for x in nf)) or "1"
                df_k = "*".join(sorted(canonical_key(x) for x in df))
                body = f"{nf_k}/{df_k}" if df_k else nf_k
                term_keys.append(f"{'+' if ts > 0 else '-'}{body}")
            term_keys.sort()
            return "ADD(" + ";".join(term_keys) + ")"
        ts, nf, df = split_mul_term(1, node)
        nf_k = "*".join(sorted(canonical_key(x) for x in nf)) or "1"
        df_k = "*".join(sorted(canonical_key(x) for x in df))
        body = f"{nf_k}/{df_k}" if df_k else nf_k
        return f"TERM({'+' if ts > 0 else '-'}{body})"

    if isinstance(node, BinOpNode) and node.op in ("*", "/"):
        ts, nf, df = split_mul_term(1, node)
        nf_k = "*".join(sorted(canonical_key(x) for x in nf)) or "1"
        df_k = "*".join(sorted(canonical_key(x) for x in df))
        body = f"{nf_k}/{df_k}" if df_k else nf_k
        return f"TERM({'+' if ts > 0 else '-'}{body})"

    return pretty_expr(node)


def collect_vars(node: ASTNode) -> Set[str]:
    if isinstance(node, VarNode):
        return {node.name}
    if isinstance(node, UnaryNode):
        return collect_vars(node.operand)
    if isinstance(node, BinOpNode):
        return collect_vars(node.left) | collect_vars(node.right)
    if isinstance(node, FuncNode):
        res: Set[str] = set()
        for a in node.args:
            res |= collect_vars(a)
        return res
    return set()


def eval_with_env(node: ASTNode, env: Dict[str, float]) -> float:
    if isinstance(node, NumNode):
        return node.value
    if isinstance(node, VarNode):
        return env[node.name]
    if isinstance(node, UnaryNode):
        v = eval_with_env(node.operand, env)
        return -v if node.op == "-" else v
    if isinstance(node, BinOpNode):
        lv = eval_with_env(node.left, env)
        rv = eval_with_env(node.right, env)
        if node.op == "+":
            return lv + rv
        if node.op == "-":
            return lv - rv
        if node.op == "*":
            return lv * rv
        if node.op == "/":
            return lv / rv
    if isinstance(node, FuncNode):
        vals = [eval_with_env(a, env) for a in node.args]
        if node.name == "sin" and vals:
            return math.sin(vals[0])
        if node.name == "cos" and vals:
            return math.cos(vals[0])
        if node.name == "exp" and vals:
            return math.exp(vals[0])
        if node.name == "log" and vals:
            return math.log(abs(vals[0]) + 1.0)
        return sum(vals) + 1.2345
    return 0.0


def verify_equivalence(orig: ASTNode, cand: ASTNode) -> bool:
    """Перевіряє математичну еквівалентність двох AST на тестових наборах значень."""
    var_names = sorted(collect_vars(orig) | collect_vars(cand))
    for seed in (1.37, 2.71, 4.19):
        env = {name: seed + 0.53 * (idx + 1) for idx, name in enumerate(var_names)}
        try:
            v1 = eval_with_env(orig, env)
            v2 = eval_with_env(cand, env)
        except ZeroDivisionError:
            continue
        tol = 1e-6 * max(1.0, abs(v1), abs(v2))
        if abs(v1 - v2) > tol:
            return False
    return True


# =============================================================================
# 2. РЕАЛІЗАЦІЯ АСОЦІАТИВНОГО ЗАКОНУ (ВИНЕСЕННЯ СПІЛЬНИХ МНОЖНИКІВ / ДІЛЬНИКІВ)
# =============================================================================

def _is_additive(node: ASTNode) -> bool:
    if isinstance(node, BinOpNode) and node.op in ("+", "-"):
        return True
    if isinstance(node, UnaryNode) and isinstance(node.operand, BinOpNode):
        return node.operand.op in ("+", "-")
    return False


def _find_factor_in_list(
    factors: List[ASTNode], target_key: str, target_neg_key: Optional[str]
) -> Optional[Tuple[int, int]]:
    """
    Шукає перший збіг фактора в списку (точний або з протилежним знаком для дужок).
    Повертає (індекс, множник_знаку: +1 або -1) або None.
    """
    for idx, f in enumerate(factors):
        fk = canonical_key(f)
        if fk == target_key:
            return idx, 1
        if target_neg_key is not None and fk == target_neg_key:
            return idx, -1
    return None


def _apply_factoring_subset(
    parsed_terms: List[Tuple[int, List[ASTNode], List[ASTNode]]],
    subset_indices: Tuple[int, ...],
    factor_node: ASTNode,
    is_divisor: bool,
) -> ASTNode:
    """Виносить factor_node (множник або дільник) за дужки для обраної підмножини термів."""
    target_key = canonical_key(factor_node)
    target_neg_key = (
        canonical_key(negate_additive(factor_node))
        if _is_additive(factor_node)
        else None
    )

    inner_terms: List[Tuple[int, ASTNode]] = []
    subset_set = set(subset_indices)

    for idx in subset_indices:
        t_sign, nf, df = parsed_terms[idx]
        nf_copy = list(nf)
        df_copy = list(df)
        lst = df_copy if is_divisor else nf_copy
        match = _find_factor_in_list(lst, target_key, target_neg_key)
        assert match is not None
        f_pos, sign_flip = match
        lst.pop(f_pos)

        rem_sign, rem_node = build_mul_term(nf_copy, df_copy)
        inner_terms.append((t_sign * sign_flip * rem_sign, rem_node))

    # Нормалізація знаку: робимо перший доданок усередині нової дужки додатним
    outer_sign = 1
    if inner_terms and inner_terms[0][0] < 0:
        outer_sign = -1
        inner_terms = [(-s, n) for s, n in inner_terms]

    bracket_node = build_sum_from_terms(inner_terms)

    if is_divisor:
        factored_sign, factored_node = build_mul_term([bracket_node], [factor_node])
    else:
        factored_sign, factored_node = build_mul_term([factor_node, bracket_node], [])
    factored_sign *= outer_sign

    # Вставляємо згрупований терм на позицію першого елемента підмножини
    first_pos = subset_indices[0]
    new_terms: List[Tuple[int, ASTNode]] = []
    for idx, (t_sign, nf, df) in enumerate(parsed_terms):
        if idx == first_pos:
            new_terms.append((factored_sign, factored_node))
        elif idx not in subset_set:
            orig_s, orig_n = build_mul_term(nf, df)
            new_terms.append((t_sign * orig_s, orig_n))

    return build_sum_from_terms(new_terms)


def generate_one_step_factorings(node: ASTNode) -> List[Tuple[ASTNode, str]]:
    """
    Генерує всі можливі однокрокові асоціативні перетворення (винесення спільного
    множника чи дільника за дужки) на поточному рівні та рекурсивно всередині підвиразів.
    """
    results: List[Tuple[ASTNode, str]] = []
    seen_local: Set[str] = set()

    def _add(cand: ASTNode, label: str) -> None:
        ck = canonical_key(cand)
        if ck not in seen_local:
            seen_local.add(ck)
            results.append((cand, label))

    # 1. Адитивний вузол: шукаємо спільні множники/дільники між термами
    if _is_additive(node):
        raw_terms = _flatten_add_raw(node, sign=1)
        parsed_terms = [split_mul_term(s, t) for s, t in raw_terms]
        num_terms = len(parsed_terms)

        # Збір кандидатів: окремо для чисельників (is_div=False) і знаменників (is_div=True)
        for is_div in (False, True):
            factor_reps: Dict[str, ASTNode] = {}
            factor_term_indices: Dict[str, List[int]] = {}

            for idx, (_, nf, df) in enumerate(parsed_terms):
                lst = df if is_div else nf
                seen_in_this_term: Set[str] = set()
                for f in lst:
                    fk = canonical_key(f)
                    # Урахування протилежного знаку для адитивних дужок
                    rep_key = fk
                    if _is_additive(f):
                        neg_k = canonical_key(negate_additive(f))
                        if neg_k in factor_reps:
                            rep_key = neg_k
                    if rep_key in seen_in_this_term:
                        continue
                    seen_in_this_term.add(rep_key)
                    if rep_key not in factor_reps:
                        factor_reps[rep_key] = f
                        factor_term_indices[rep_key] = []
                    factor_term_indices[rep_key].append(idx)

            for fk, idxs in factor_term_indices.items():
                if len(idxs) < 2:
                    continue
                f_node = factor_reps[fk]
                f_label = pretty_expr(f_node)
                op_prefix = "/" if is_div else ""

                # Максимальне групування всіх термів, що містять даний фактор
                full_subset = tuple(idxs)
                cand = _apply_factoring_subset(parsed_terms, full_subset, f_node, is_div)
                _add(cand, f"A({op_prefix}{f_label})")

                # Для компактних виразів (<= 4 терми) додатково генеруємо парні групування
                if num_terms <= 4 and len(idxs) >= 3:
                    for pair in combinations(idxs, 2):
                        cand_pair = _apply_factoring_subset(
                            parsed_terms, pair, f_node, is_div
                        )
                        _add(cand_pair, f"A({op_prefix}{f_label})[пара]")

        # Рекурсивне винесення всередині кожного окремого терму (напр. всередині b*(...))
        for idx, (t_sign, nf, df) in enumerate(parsed_terms):
            for f_i, f in enumerate(nf):
                for sub_cand, sub_label in generate_one_step_factorings(f):
                    new_nf = list(nf)
                    new_nf[f_i] = sub_cand
                    ns, nn = build_mul_term(new_nf, df)
                    rebuilt = []
                    for j, (ts2, nf2, df2) in enumerate(parsed_terms):
                        if j == idx:
                            rebuilt.append((t_sign * ns, nn))
                        else:
                            os2, on2 = build_mul_term(nf2, df2)
                            rebuilt.append((ts2 * os2, on2))
                    _add(build_sum_from_terms(rebuilt), sub_label)

            for d_i, d in enumerate(df):
                for sub_cand, sub_label in generate_one_step_factorings(d):
                    new_df = list(df)
                    new_df[d_i] = sub_cand
                    ns, nn = build_mul_term(nf, new_df)
                    rebuilt = []
                    for j, (ts2, nf2, df2) in enumerate(parsed_terms):
                        if j == idx:
                            rebuilt.append((t_sign * ns, nn))
                        else:
                            os2, on2 = build_mul_term(nf2, df2)
                            rebuilt.append((ts2 * os2, on2))
                    _add(build_sum_from_terms(rebuilt), sub_label)

        return results

    # 2. Мультиплікативний вузол
    if isinstance(node, BinOpNode) and node.op in ("*", "/"):
        t_sign, nf, df = split_mul_term(1, node)
        for f_i, f in enumerate(nf):
            for sub_cand, sub_label in generate_one_step_factorings(f):
                new_nf = list(nf)
                new_nf[f_i] = sub_cand
                ns, nn = build_mul_term(new_nf, df)
                res_node = UnaryNode("-", nn) if (t_sign * ns) < 0 else nn
                _add(res_node, sub_label)
        for d_i, d in enumerate(df):
            for sub_cand, sub_label in generate_one_step_factorings(d):
                new_df = list(df)
                new_df[d_i] = sub_cand
                ns, nn = build_mul_term(nf, new_df)
                res_node = UnaryNode("-", nn) if (t_sign * ns) < 0 else nn
                _add(res_node, sub_label)
        return results

    # 3. Унарний вузол
    if isinstance(node, UnaryNode):
        for sub_cand, sub_label in generate_one_step_factorings(node.operand):
            _add(UnaryNode(node.op, sub_cand), sub_label)
        return results

    # 4. Виклик функції
    if isinstance(node, FuncNode):
        for a_i, arg in enumerate(node.args):
            for sub_cand, sub_label in generate_one_step_factorings(arg):
                new_args = list(node.args)
                new_args[a_i] = sub_cand
                _add(FuncNode(node.name, new_args), sub_label)
        return results

    return results


@dataclass
class EquivalentForm:
    form_id: int
    node: ASTNode
    expr_str: str
    path_code: str
    height: int
    max_width: int
    ops: int
    speedup: float
    is_valid: bool


def evaluate_parallel_metrics(node: ASTNode) -> Tuple[int, int, int, float]:
    """Будує паралельне дерево (ЛР №2) та повертає (height, max_width, ops, speedup)."""
    ptree = build_parallel_tree(node)
    tiers = assign_tiers_and_ids(ptree)
    h = max(tiers.keys(), default=0)
    w = max((len(v) for v in tiers.values()), default=0)
    ops = sum(len(v) for v in tiers.values())
    s = (ops / h) if h > 0 else 1.0
    return h, w, ops, s


def find_associative_forms(
    root: ASTNode, max_bfs_states: int = 20, max_best_first_states: int = 40
) -> List[EquivalentForm]:
    """
    Двофазний пошук множини еквівалентних форм за асоціативним законом:
    - Фаза 1 (BFS): формує покрокові перетворення перших рівнів графа;
    - Фаза 2 (Best-First): гарантовано знаходить максимально згорнуті (глибокі) форми.
    """
    visited: Dict[str, Tuple[ASTNode, str]] = {}
    ordered_keys: List[str] = []

    root_key = canonical_key(root)
    visited[root_key] = (root, "0: Вхідний вираз")
    ordered_keys.append(root_key)

    # Фаза 1: BFS (пошук у ширину)
    queue: deque[Tuple[ASTNode, List[str]]] = deque([(root, [])])
    while queue and len(visited) < max_bfs_states:
        cur_node, path = queue.popleft()
        for next_node, step_label in generate_one_step_factorings(cur_node):
            nk = canonical_key(next_node)
            if nk not in visited:
                new_path = path + [step_label]
                code = f"{len(new_path)}: " + " -> ".join(new_path)
                visited[nk] = (next_node, code)
                ordered_keys.append(nk)
                queue.append((next_node, new_path))
                if len(visited) >= max_bfs_states:
                    break

    # Фаза 2: Best-First Search (пошук мінімальної кількості операцій / глибокої факторизації)
    counter = 0
    heap: List[Tuple[int, int, int, ASTNode, List[str]]] = [
        (root.count_ops(), 0, counter, root, [])
    ]
    bf_seen: Set[str] = {root_key}
    bf_expanded = 0

    while heap and bf_expanded < max_best_first_states:
        _, depth, _, cur_node, path = heapq.heappop(heap)
        bf_expanded += 1
        for next_node, step_label in generate_one_step_factorings(cur_node):
            nk = canonical_key(next_node)
            if nk in bf_seen:
                continue
            bf_seen.add(nk)
            new_path = path + [step_label]
            counter += 1
            heapq.heappush(
                heap, (next_node.count_ops(), depth + 1, counter, next_node, new_path)
            )
            if nk not in visited:
                code = f"{len(new_path)}: " + " -> ".join(new_path)
                visited[nk] = (next_node, code)
                ordered_keys.append(nk)

    forms: List[EquivalentForm] = []
    for idx, key in enumerate(ordered_keys):
        node, path_code = visited[key]
        h, w, ops, s = evaluate_parallel_metrics(node)
        is_ok = verify_equivalence(root, node)
        forms.append(
            EquivalentForm(
                form_id=idx,
                node=node,
                expr_str=pretty_expr(node),
                path_code=path_code,
                height=h,
                max_width=w,
                ops=ops,
                speedup=s,
                is_valid=is_ok,
            )
        )

    return forms


def process_lab3_expression(expr: str, show_best_tree: bool = False) -> List[EquivalentForm]:
    analyzer = SyntaxAnalyzerFSM()
    errors = analyzer.analyze(expr)
    if errors:
        print(format_report(expr, errors))
        return []

    tokens, _ = Lexer().tokenize(expr)
    root = RecursiveDescentParser(tokens).parse()

    forms = find_associative_forms(root)
    # Вибір найоптимальнішої форми за (кількість операцій, висота дерева)
    best_by_ops = min(forms, key=lambda f: (f.ops, f.height, -f.max_width))
    best_by_height = min(forms, key=lambda f: (f.height, f.ops, -f.max_width))

    print(f"Вхідний вираз: {expr}")
    print(f"Знайдено унікальних еквівалентних форм: {len(forms)}\n")

    # Виводимо всі форми (для великих виразів — перші 12 + найкращі, щоб не засмічувати консоль)
    display_ids = set(range(min(len(forms), 12)))
    display_ids.add(best_by_ops.form_id)
    display_ids.add(best_by_height.form_id)
    display_ids.add(forms[-1].form_id)

    for f in forms:
        if f.form_id not in display_ids:
            continue
        mark = ""
        if f.form_id == best_by_ops.form_id:
            mark += " [MIN ОПЕРАЦІЙ]"
        if f.form_id == best_by_height.form_id and f.form_id != best_by_ops.form_id:
            mark += " [MIN ВИСОТА]"
        valid_str = "OK" if f.is_valid else "ПОМИЛКА!"
        print(f"  [{f.form_id:2d}] {f.expr_str}")
        print(
            f"       Шлях: {f.path_code} | "
            f"H={f.height}, W={f.max_width}, N={f.ops}, S={f.speedup:.2f} | "
            f"Еквівалентність: {valid_str}{mark}"
        )

    if len(forms) > len(display_ids):
        print(
            f"  ... (показано {len(display_ids)} із {len(forms)} знайдених форм, "
            f"включно з оптимальними)"
        )

    print(
        f"\nОптимальна форма (мін. операцій):   {best_by_ops.expr_str} "
        f"(H={best_by_ops.height}, W={best_by_ops.max_width}, N={best_by_ops.ops})"
    )
    if best_by_height.form_id != best_by_ops.form_id:
        print(
            f"Оптимальна форма (мін. висота ЯПФ): {best_by_height.expr_str} "
            f"(H={best_by_height.height}, W={best_by_height.max_width}, N={best_by_height.ops})"
        )

    if show_best_tree:
        ptree = build_parallel_tree(best_by_ops.node)
        assign_tiers_and_ids(ptree)
        print("\nДерево паралельної форми для оптимального результату:")
        print(format_tree_ascii(ptree))

    return forms


def run_lab3_tests() -> None:
    tests = [
        ("A1", "a*b+a*c+b*c"),
        ("A2", "a*(b-2)+c*(b-2)"),
        ("A3", "a*b-2*a+b*c-c*2"),
        ("A4", "a/b-c/b+2/b"),
        ("A5", "a/(b-1)-c/(b-1)+2/(b-1)-t"),
        ("A6", "a-b*k+b*t-f*f*5.9+f*q+g*f*5.9-g*q-f/(d+q-w)-g/(d+q-w)"),
        (
            "A7",
            "a-b*k+b*t-b*f*f*5.9+b*f*q+b*g*f*5.9-b*g*q-b*w/p+b*y*m/p-b*y/p"
            "-x*x/(d+q-w)+3*x/(d+q-w)+3*x/(d+q-w)+3*3/(d+q-w)",
        ),
    ]

    for name, expr in tests:
        print("=" * 85)
        print(f"ТЕСТ ЛР №3 (АСОЦІАТИВНИЙ ЗАКОН): {name}")
        print("=" * 85)
        process_lab3_expression(expr, show_best_tree=(name in ("A3", "A6")))
        print()


if __name__ == "__main__":
    run_lab3_tests()
    print("=" * 85)
    print("Інтерактивний режим ЛР №3 (введіть порожній рядок для виходу):")
    while True:
        try:
            user_expr = input("\nВведіть вираз > ").strip()
        except EOFError:
            break
        if not user_expr:
            break
        process_lab3_expression(user_expr, show_best_tree=True)
