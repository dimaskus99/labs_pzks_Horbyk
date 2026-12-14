from __future__ import annotations

import heapq
from collections import deque
from typing import Dict, List, Set, Tuple

from lab1_analyzer import Lexer, SyntaxAnalyzerFSM, format_report
from lab2_parallel_tree import (
    ASTNode,
    BinOpNode,
    FuncNode,
    NumNode,
    RecursiveDescentParser,
    UnaryNode,
    _flatten_add_raw,
    assign_tiers_and_ids,
    build_parallel_tree,
    format_tree_ascii,
)
from lab3_associative import (
    EquivalentForm,
    _is_additive,
    build_mul_term,
    build_sum_from_terms,
    canonical_key,
    evaluate_parallel_metrics,
    pretty_expr,
    split_mul_term,
    verify_equivalence,
)


# =============================================================================
# 1. РЕАЛІЗАЦІЯ ДИСТРИБУТИВНОГО ЗАКОНУ (РОЗКРИТТЯ ДУЖОК)
# =============================================================================

def _multiply_two_additives(left_add: ASTNode, right_add: ASTNode) -> ASTNode:
    """Перемножує дві дужки виду (A + B + ...) * (C + D + ...)."""
    terms_l = _flatten_add_raw(left_add, sign=1)
    terms_r = _flatten_add_raw(right_add, sign=1)
    out_terms: List[Tuple[int, ASTNode]] = []

    for sl, nl in terms_l:
        sl_m, nf_l, df_l = split_mul_term(sl, nl)
        for sr, nr in terms_r:
            sr_m, nf_r, df_r = split_mul_term(sr, nr)
            prod_s, prod_n = build_mul_term(nf_l + nf_r, df_l + df_r)
            out_terms.append((sl_m * sr_m * prod_s, prod_n))

    return build_sum_from_terms(out_terms)


def _distribute_factor_into_additive(
    add_node: ASTNode, factor: ASTNode, factor_on_left: bool
) -> ASTNode:
    """Вносить множник factor у дужку (A + B + ...), зберігаючи порядок множників."""
    terms = _flatten_add_raw(add_node, sign=1)
    f_sign, f_nf, f_df = split_mul_term(1, factor)
    out_terms: List[Tuple[int, ASTNode]] = []

    for s, n in terms:
        t_s, t_nf, t_df = split_mul_term(s, n)
        if factor_on_left:
            comb_nf = f_nf + t_nf
            comb_df = f_df + t_df
        else:
            comb_nf = t_nf + f_nf
            comb_df = t_df + f_df
        ps, pn = build_mul_term(comb_nf, comb_df)
        out_terms.append((t_s * f_sign * ps, pn))

    return build_sum_from_terms(out_terms)


def _distribute_divisors_over_additive(
    add_node: ASTNode, den_factors: List[ASTNode]
) -> ASTNode:
    """Розкриває ділення дужки в чисельнику на знаменник(и): (A + B) / D -> A/D + B/D."""
    terms = _flatten_add_raw(add_node, sign=1)
    out_terms: List[Tuple[int, ASTNode]] = []

    for s, n in terms:
        t_s, t_nf, t_df = split_mul_term(s, n)
        ps, pn = build_mul_term(t_nf, t_df + list(den_factors))
        out_terms.append((t_s * ps, pn))

    return build_sum_from_terms(out_terms)


def count_expandable_brackets(node: ASTNode) -> int:
    """Оцінює кількість дужок, які ще можна розкрити дистрибутивним законом."""
    if _is_additive(node):
        total = 0
        for s, t in _flatten_add_raw(node, sign=1):
            _, nf, df = split_mul_term(s, t)
            add_in_nf = sum(1 for f in nf if _is_additive(f))
            add_in_df = sum(1 for d in df if _is_additive(d))
            if add_in_nf > 0 and (len(nf) > 1 or len(df) > 0):
                total += add_in_nf + (len(nf) - 1) + (1 if df else 0)
            if add_in_df > 0 and len(df) >= 2:
                total += add_in_df
            for f in nf:
                total += count_expandable_brackets(f)
            for d in df:
                total += count_expandable_brackets(d)
        return total

    if isinstance(node, BinOpNode) and node.op in ("*", "/"):
        _, nf, df = split_mul_term(1, node)
        total = 0
        add_in_nf = sum(1 for f in nf if _is_additive(f))
        add_in_df = sum(1 for d in df if _is_additive(d))
        if add_in_nf > 0 and (len(nf) > 1 or len(df) > 0):
            total += add_in_nf + (len(nf) - 1) + (1 if df else 0)
        if add_in_df > 0 and len(df) >= 2:
            total += add_in_df
        for f in nf:
            total += count_expandable_brackets(f)
        for d in df:
            total += count_expandable_brackets(d)
        return total

    if isinstance(node, UnaryNode):
        return count_expandable_brackets(node.operand)
    if isinstance(node, FuncNode):
        return sum(count_expandable_brackets(a) for a in node.args)
    return 0


def _expand_single_term_steps(
    t_sign: int, nf: List[ASTNode], df: List[ASTNode]
) -> List[Tuple[ASTNode, str]]:
    """
    Генерує однокрокові дистрибутивні розкриття для одного мультиплікативного терму:
    - D1: () * () — перемноження двох дужок;
    - D2: X * () або () * X — внесення множника у дужку;
    - D3: () / D — почленне ділення дужки чисельника на знаменник(и);
    - D4: X / () / D -> X / (() * D) — заміна ланцюжкового ділення на множення в знаменнику;
    - D5: рекурсивне розкриття вкладених дужок.
    """
    steps: List[Tuple[ASTNode, str]] = []
    add_nf_indices = [i for i, f in enumerate(nf) if _is_additive(f)]
    add_df_indices = [i for i, d in enumerate(df) if _is_additive(d)]

    def _wrap_term(new_nf: List[ASTNode], new_df: List[ASTNode]) -> ASTNode:
        ns, nn = build_mul_term(new_nf, new_df)
        total_s = t_sign * ns
        if total_s < 0:
            if _is_additive(nn):
                return build_sum_from_terms([(-s, x) for s, x in _flatten_add_raw(nn, 1)])
            return UnaryNode("-", nn)
        return nn

    # D1: () * () — перемноження пари дужок у чисельнику
    if len(add_nf_indices) >= 2:
        for idx_a_pos in range(len(add_nf_indices)):
            for idx_b_pos in range(idx_a_pos + 1, len(add_nf_indices)):
                i_a = add_nf_indices[idx_a_pos]
                i_b = add_nf_indices[idx_b_pos]
                prod_sum = _multiply_two_additives(nf[i_a], nf[i_b])
                new_nf = [
                    prod_sum if idx == i_a else f
                    for idx, f in enumerate(nf)
                    if idx != i_b
                ]
                label = f"D(({pretty_expr(nf[i_a])})*({pretty_expr(nf[i_b])}))"
                steps.append((_wrap_term(new_nf, df), label))

    # D2: X * () або () * X — внесення неадитивного множника у дужку
    non_add_nf_indices = [i for i, f in enumerate(nf) if not _is_additive(f)]
    for i_add in add_nf_indices:
        for i_oth in non_add_nf_indices:
            on_left = i_oth < i_add
            expanded_add = _distribute_factor_into_additive(
                nf[i_add], nf[i_oth], factor_on_left=on_left
            )
            keep_pos = min(i_add, i_oth)
            drop_pos = max(i_add, i_oth)
            new_nf = [
                expanded_add if idx == keep_pos else f
                for idx, f in enumerate(nf)
                if idx != drop_pos
            ]
            label = f"D({pretty_expr(nf[i_oth])} -> ({pretty_expr(nf[i_add])}))"
            steps.append((_wrap_term(new_nf, df), label))

    # D3: () / D — почленне ділення дужки чисельника на знаменник (коли дужка єдина в чисельнику)
    if len(nf) == 1 and len(add_nf_indices) == 1 and len(df) >= 1:
        expanded_div = _distribute_divisors_over_additive(nf[0], df)
        res_node = (
            build_sum_from_terms([(-s, x) for s, x in _flatten_add_raw(expanded_div, 1)])
            if t_sign < 0
            else expanded_div
        )
        den_str = "/".join(
            f"({pretty_expr(d)})" if _is_additive(d) else pretty_expr(d) for d in df
        )
        label = f"D(({pretty_expr(nf[0])})/{den_str})"
        steps.append((res_node, label))

    # D4: X / () / D -> X / (() * D) — розкриття ланцюжкового ділення в знаменнику (як у Д3)
    if len(df) >= 2 and len(add_df_indices) >= 1:
        for i_add in add_df_indices:
            for i_oth in range(len(df)):
                if i_oth == i_add:
                    continue
                if _is_additive(df[i_oth]):
                    if i_oth < i_add:
                        continue
                    combined_den = _multiply_two_additives(df[i_add], df[i_oth])
                    label = (
                        f"D_den(({pretty_expr(df[i_add])})*({pretty_expr(df[i_oth])}))"
                    )
                else:
                    combined_den = _distribute_factor_into_additive(
                        df[i_add], df[i_oth], factor_on_left=(i_oth < i_add)
                    )
                    label = (
                        f"D_den({pretty_expr(df[i_oth])} -> ({pretty_expr(df[i_add])}))"
                    )
                keep_pos = min(i_add, i_oth)
                drop_pos = max(i_add, i_oth)
                new_df = [
                    combined_den if idx == keep_pos else d
                    for idx, d in enumerate(df)
                    if idx != drop_pos
                ]
                steps.append((_wrap_term(nf, new_df), label))

    # D5: Рекурсивне розкриття дужок усередині кожного фактора
    for f_i, f in enumerate(nf):
        for sub_cand, sub_label in generate_one_step_expansions(f):
            new_nf = list(nf)
            new_nf[f_i] = sub_cand
            steps.append((_wrap_term(new_nf, df), sub_label))

    for d_i, d in enumerate(df):
        for sub_cand, sub_label in generate_one_step_expansions(d):
            new_df = list(df)
            new_df[d_i] = sub_cand
            steps.append((_wrap_term(nf, new_df), sub_label))

    return steps


def generate_one_step_expansions(node: ASTNode) -> List[Tuple[ASTNode, str]]:
    """Генерує всі однокрокові дистрибутивні розкриття дужок для вузла AST."""
    results: List[Tuple[ASTNode, str]] = []
    seen_local: Set[str] = set()

    def _add(cand: ASTNode, label: str) -> None:
        ck = canonical_key(cand)
        if ck not in seen_local:
            seen_local.add(ck)
            results.append((cand, label))

    if _is_additive(node):
        raw_terms = _flatten_add_raw(node, sign=1)
        parsed = [split_mul_term(s, t) for s, t in raw_terms]

        for idx, (t_sign, nf, df) in enumerate(parsed):
            for expanded_term, label in _expand_single_term_steps(t_sign, nf, df):
                # Вставляємо розкритий терм і розгортаємо його доданки в спільну суму
                new_terms: List[Tuple[int, ASTNode]] = []
                for j, (ts2, nf2, df2) in enumerate(parsed):
                    if j == idx:
                        for es, en in _flatten_add_raw(expanded_term, sign=1):
                            new_terms.append((es, en))
                    else:
                        os2, on2 = build_mul_term(nf2, df2)
                        new_terms.append((ts2 * os2, on2))
                _add(build_sum_from_terms(new_terms), label)
        return results

    if isinstance(node, BinOpNode) and node.op in ("*", "/"):
        t_sign, nf, df = split_mul_term(1, node)
        for cand, label in _expand_single_term_steps(t_sign, nf, df):
            _add(cand, label)
        return results

    if isinstance(node, UnaryNode):
        t_sign, nf, df = split_mul_term(1, node)
        for cand, label in _expand_single_term_steps(t_sign, nf, df):
            _add(cand, label)
        return results

    if isinstance(node, FuncNode):
        for a_i, arg in enumerate(node.args):
            for sub_cand, sub_label in generate_one_step_expansions(arg):
                new_args = list(node.args)
                new_args[a_i] = sub_cand
                _add(FuncNode(node.name, new_args), sub_label)
        return results

    return results


def find_distributive_forms(
    root: ASTNode, max_bfs_states: int = 20, max_best_first_states: int = 40
) -> List[EquivalentForm]:
    """
    Двофазний пошук множини еквівалентних форм за дистрибутивним законом:
    - Фаза 1 (BFS): знаходить покрокові проміжні розкриття дужок;
    - Фаза 2 (Best-First): гарантовано доходить до повністю розкритої форми
      (мінімальна кількість нерозкритих дужок).
    """
    visited: Dict[str, Tuple[ASTNode, str]] = {}
    ordered_keys: List[str] = []

    root_key = canonical_key(root)
    visited[root_key] = (root, "0: Вхідний вираз")
    ordered_keys.append(root_key)

    # Фаза 1: BFS
    queue: deque[Tuple[ASTNode, List[str]]] = deque([(root, [])])
    while queue and len(visited) < max_bfs_states:
        cur_node, path = queue.popleft()
        for next_node, step_label in generate_one_step_expansions(cur_node):
            nk = canonical_key(next_node)
            if nk not in visited:
                new_path = path + [step_label]
                code = f"{len(new_path)}: " + " -> ".join(new_path)
                visited[nk] = (next_node, code)
                ordered_keys.append(nk)
                queue.append((next_node, new_path))
                if len(visited) >= max_bfs_states:
                    break

    # Фаза 2: Best-First Search до повного розкриття всіх дужок
    counter = 0
    heap: List[Tuple[int, int, int, ASTNode, List[str]]] = [
        (count_expandable_brackets(root), 0, counter, root, [])
    ]
    bf_seen: Set[str] = {root_key}
    bf_expanded = 0

    while heap and bf_expanded < max_best_first_states:
        rem_brackets, depth, _, cur_node, path = heapq.heappop(heap)
        bf_expanded += 1
        if rem_brackets == 0:
            continue
        for next_node, step_label in generate_one_step_expansions(cur_node):
            nk = canonical_key(next_node)
            if nk in bf_seen:
                continue
            bf_seen.add(nk)
            new_path = path + [step_label]
            new_rem = count_expandable_brackets(next_node)
            counter += 1
            heapq.heappush(heap, (new_rem, depth + 1, counter, next_node, new_path))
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


def process_lab4_expression(expr: str, show_expanded_tree: bool = False) -> List[EquivalentForm]:
    analyzer = SyntaxAnalyzerFSM()
    errors = analyzer.analyze(expr)
    if errors:
        print(format_report(expr, errors))
        return []

    tokens, _ = Lexer().tokenize(expr)
    root = RecursiveDescentParser(tokens).parse()

    forms = find_distributive_forms(root)
    fully_expanded = min(
        forms,
        key=lambda f: (count_expandable_brackets(f.node), f.height, f.ops),
    )
    best_by_height = min(forms, key=lambda f: (f.height, f.ops, -f.max_width))

    print(f"Вхідний вираз: {expr}")
    print(f"Знайдено унікальних еквівалентних форм: {len(forms)}\n")

    display_ids = set(range(min(len(forms), 12)))
    display_ids.add(fully_expanded.form_id)
    display_ids.add(best_by_height.form_id)

    for f in forms:
        if f.form_id not in display_ids:
            continue
        mark = ""
        if f.form_id == fully_expanded.form_id:
            mark += " [ПОВНЕ РОЗКРИТТЯ]"
        if f.form_id == best_by_height.form_id:
            mark += " [MIN ВИСОТА ЯПФ]"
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
            f"включно з повністю розкритою та оптимальною за висотою)"
        )

    print(
        f"\nПовністю розкрита форма:      {fully_expanded.expr_str} "
        f"(H={fully_expanded.height}, W={fully_expanded.max_width}, N={fully_expanded.ops})"
    )
    if best_by_height.form_id != fully_expanded.form_id:
        print(
            f"Оптимальна форма (мін. H):    {best_by_height.expr_str} "
            f"(H={best_by_height.height}, W={best_by_height.max_width}, N={best_by_height.ops})"
        )

    if show_expanded_tree:
        ptree = build_parallel_tree(fully_expanded.node)
        assign_tiers_and_ids(ptree)
        print("\nДерево паралельної форми для повністю розкритого виразу:")
        print(format_tree_ascii(ptree))

    return forms


def run_lab4_tests() -> None:
    tests = [
        ("Приклад із пам'ятки", "(a-c)*k + (b-c)*t - (a-t)*x"),
        ("Д1", "a*(b+c-1)*d"),
        ("Д2", "(a-c)*(b-k+1)"),
        ("Д3", "(1-d)/(a+b-2)/e"),
        ("Д4 (приклад методички)", "a-b*(k-t)-(f-g)*(f*5.9-q)-(f+g)/(d+q-w)"),
        (
            "Д5",
            "a-b*(k-t+(f-g)*(f*5.9-q)+(w-y*(m-1))/p)-(x-3)*(x+3)/(d+q-w)",
        ),
    ]

    for name, expr in tests:
        print("=" * 85)
        print(f"ТЕСТ ЛР №4 (ДИСТРИБУТИВНИЙ ЗАКОН): {name}")
        print("=" * 85)
        process_lab4_expression(expr, show_expanded_tree=(name in ("Д1", "Д3")))
        print()


if __name__ == "__main__":
    run_lab4_tests()
    print("=" * 85)
    print("Інтерактивний режим ЛР №4 (введіть порожній рядок для виходу):")
    while True:
        try:
            user_expr = input("\nВведіть вираз > ").strip()
        except EOFError:
            break
        if not user_expr:
            break
        process_lab4_expression(user_expr, show_expanded_tree=True)
