from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Set, Tuple

from lab1_analyzer import Lexer, SyntaxAnalyzerFSM, format_report
from lab2_parallel_tree import (
    ASTNode,
    RecursiveDescentParser,
    assign_tiers_and_ids,
    build_parallel_tree,
    detect_division_by_zero,
    format_tree_ascii,
)
from lab3_associative import (
    canonical_key,
    find_associative_forms,
    generate_one_step_factorings,
    pretty_expr,
    verify_equivalence,
)
from lab4_distributive import (
    find_distributive_forms,
    generate_one_step_expansions,
)
from lab5_dynamic_pipeline import (
    DynamicPipelineSimulator,
    PipelineConfig,
    SimulationResult,
    format_frac,
    format_gantt_table,
)


# =============================================================================
# 1. СТРУКТУРИ РЕЗУЛЬТАТІВ ОПТИМІЗАЦІЇ ТА ОЦІНЮВАННЯ ФОРМ
# =============================================================================

@dataclass
class EvaluatedForm:
    """Еквівалентна форма АВ разом із результатами моделювання на динамічному конвеєрі."""
    form_id: int
    source: str                 # "ЛР2 (Базова)", "ЛР3 (Асоц.)", "ЛР4 (Дистр.)", "Направлений"
    path_code: str
    expr_str: str
    node: ASTNode
    parallel_tree: ASTNode
    sim: SimulationResult
    is_valid: bool

    @property
    def div_count(self) -> int:
        return self.sim.op_counts.get("/", 0)

    @property
    def mul_count(self) -> int:
        return self.sim.op_counts.get("*", 0)

    def optimality_key(self) -> Tuple[Fraction, float, int, int, int]:
        """
        Критерій оптимальності для 6-шарового динамічного конвеєра:
        1. Мінімальний час виконання Tp (головний критерій оптимізації);
        2. Максимальна ефективність Ke (еквівалентно макс. завантаженню при рівному Tp);
        3. Мінімальна кількість повільних операцій ділення '/';
        4. Мінімальна висота дерева ЯПФ H;
        5. Мінімальна загальна кількість операцій N.
        """
        return (
            self.sim.tp,
            -self.sim.efficiency,
            self.div_count,
            self.sim.tree_height,
            len(self.sim.tasks),
        )


@dataclass
class DirectedSearchReport:
    """Результати дослідження направленого пошуку, адекватного архітектурі ПКС."""
    initial_form: EvaluatedForm
    best_form: EvaluatedForm
    evaluated_count: int
    depth_reached: int
    trace: List[Tuple[int, str, Fraction, float, str]]  # (крок, крок_шляху, Tp, Ke, вираз)


# =============================================================================
# 2. МОДУЛЬ ОПТИМІЗАЦІЇ ТА НАПРАВЛЕНОГО ПОШУКУ (ЛР №6)
# =============================================================================

class ParallelExpressionOptimizer:
    """
    Виконує:
    1) моделювання всіх еквівалентних форм із ЛР №2–4 на 6-шаровому динамічному конвеєрі;
    2) направлений архітектурно-орієнтований пошук (Beam Search) у комбінованому
       просторі асоціативних і дистрибутивних перетворень.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig(stages=6, memory_model="Спільна пам'ять")
        self.simulator = DynamicPipelineSimulator(self.config)

    def _evaluate_candidate(
        self,
        form_id: int,
        source: str,
        path_code: str,
        node: ASTNode,
        root_ref: ASTNode,
    ) -> EvaluatedForm:
        expr_str = pretty_expr(node)
        ptree = build_parallel_tree(node)
        assign_tiers_and_ids(ptree)
        sim_res = self.simulator.simulate(expr_str, ptree)
        is_ok = verify_equivalence(root_ref, node)
        return EvaluatedForm(
            form_id=form_id,
            source=source,
            path_code=path_code,
            expr_str=expr_str,
            node=node,
            parallel_tree=ptree,
            sim=sim_res,
            is_valid=is_ok,
        )

    def collect_and_simulate_lab2_to_4(
        self, root: ASTNode, max_per_law: int = 25
    ) -> List[EvaluatedForm]:
        """
        Завдання 1 ЛР №6: збирає множину еквівалентних форм із ЛР №2 (базова),
        ЛР №3 (асоціативний закон) та ЛР №4 (дистрибутивний закон), видаляє дублікати
        та моделює кожен граф паралельної форми на заданій ПКС.
        """
        pool: Dict[str, Tuple[str, str, ASTNode]] = {}
        ordered_keys: List[str] = []

        def _register(node: ASTNode, source: str, path_code: str) -> None:
            ck = canonical_key(node)
            if ck not in pool:
                pool[ck] = (source, path_code, node)
                ordered_keys.append(ck)

        # 1. Базова форма (ЛР №2)
        _register(root, "ЛР2 (Базова)", "0: Вхідний вираз")

        # 2. Множина еквівалентних форм за асоціативним законом (ЛР №3)
        assoc_forms = find_associative_forms(
            root, max_bfs_states=max_per_law, max_best_first_states=max_per_law
        )
        for f in assoc_forms[1:]:
            _register(f.node, "ЛР3 (Асоц.)", f.path_code)

        # 3. Множина еквівалентних форм за дистрибутивним законом (ЛР №4)
        distr_forms = find_distributive_forms(
            root, max_bfs_states=max_per_law, max_best_first_states=max_per_law
        )
        for f in distr_forms[1:]:
            _register(f.node, "ЛР4 (Дистр.)", f.path_code)

        evaluated: List[EvaluatedForm] = []
        for idx, ck in enumerate(ordered_keys):
            src, pcode, node = pool[ck]
            ev = self._evaluate_candidate(idx, src, pcode, node, root)
            if ev.is_valid:
                evaluated.append(ev)

        return evaluated

    def architecture_heuristic(self, ev: EvaluatedForm) -> Tuple[float, float, int, int]:
        """
        Архітектурно-адекватна цільова функція для направленого пошуку на
        6-шаровому динамічному конвеєрі зі спільною пам'яттю:
        - безпосередній модельований час Tp (головна метрика);
        - штраф за операції ділення (кожна '/' гальмує всі 6 шарів до 4/6 такту);
        - заохочення високої завантаженості шарів (менше «бульбашок» простою);
        - менша висота критичного шляху дерева H.
        """
        tp_val = float(ev.sim.tp)
        # Комбінована оцінка для ранжування кандидатів у промені:
        # основна вага — час Tp, малий тай-брейкер — штраф за зайві ділення та простої
        score = tp_val + 0.05 * ev.div_count - 0.15 * ev.sim.stage_occupancy
        return (score, tp_val, ev.div_count, ev.sim.tree_height)

    def directed_architecture_search(
        self,
        root: ASTNode,
        beam_width: int = 4,
        max_depth: int = 5,
        max_evaluations: int = 45,
    ) -> DirectedSearchReport:
        """
        Завдання 2 ЛР №6: направлений променевий пошук (Beam Search) у комбінованому
        просторі перетворень (асоціативний + дистрибутивний закони), орієнтований
        на мінімізацію часу виконання на 6-шаровому динамічному конвеєрі.
        """
        initial_ev = self._evaluate_candidate(
            0, "ЛР2 (Базова)", "0: Вхідний вираз", root, root
        )
        visited: Set[str] = {canonical_key(root)}
        best_ev = initial_ev
        eval_count = 1
        depth_reached = 0

        # Елементи променя: (EvaluatedForm, шлях_перетворень)
        beam: List[Tuple[EvaluatedForm, List[str]]] = [(initial_ev, [])]
        trace: List[Tuple[int, str, Fraction, float, str]] = [
            (0, "Вхідний вираз", initial_ev.sim.tp, initial_ev.sim.efficiency, initial_ev.expr_str)
        ]

        for depth in range(1, max_depth + 1):
            if not beam or eval_count >= max_evaluations:
                break

            next_level_candidates: List[Tuple[EvaluatedForm, List[str]]] = []

            for cur_ev, path in beam:
                if eval_count >= max_evaluations:
                    break

                # Генеруємо сусідів за обома законами (ЛР3 + ЛР4)
                neighbors: List[Tuple[ASTNode, str, str]] = []
                for cand_node, label in generate_one_step_factorings(cur_ev.node):
                    neighbors.append((cand_node, f"A:{label}", "Направлений (Асоц.)"))
                for cand_node, label in generate_one_step_expansions(cur_ev.node):
                    neighbors.append((cand_node, f"D:{label}", "Направлений (Дистр.)"))

                for cand_node, step_tag, src_name in neighbors:
                    if eval_count >= max_evaluations:
                        break
                    ck = canonical_key(cand_node)
                    if ck in visited:
                        continue
                    visited.add(ck)

                    new_path = path + [step_tag]
                    pcode = f"{depth}: " + " -> ".join(new_path)
                    ev = self._evaluate_candidate(
                        eval_count, src_name, pcode, cand_node, root
                    )
                    eval_count += 1

                    if not ev.is_valid:
                        continue

                    next_level_candidates.append((ev, new_path))
                    if ev.optimality_key() < best_ev.optimality_key():
                        best_ev = ev
                        trace.append(
                            (depth, pcode, ev.sim.tp, ev.sim.efficiency, ev.expr_str)
                        )

            if not next_level_candidates:
                break

            depth_reached = depth
            # Залишаємо у промені лише beam_width найбільш перспективних для 6-шарового конвеєра форм
            next_level_candidates.sort(key=lambda item: self.architecture_heuristic(item[0]))
            beam = next_level_candidates[:beam_width]

        return DirectedSearchReport(
            initial_form=initial_ev,
            best_form=best_ev,
            evaluated_count=eval_count,
            depth_reached=depth_reached,
            trace=trace,
        )


# =============================================================================
# 3. ФОРМАТУВАННЯ ПОРІВНЯЛЬНИХ ТАБЛИЦЬ ТА ЗВІТІВ ЛР №6
# =============================================================================

def format_forms_table(
    forms: List[EvaluatedForm], optimal_id: int, max_rows: int = 16
) -> str:
    """Формує таблицю результатів моделювання еквівалентних форм АВ на заданій ПКС."""
    # Сортуємо за оптимальністю (найкращі — зверху), але завжди показуємо базову форму
    sorted_forms = sorted(forms, key=lambda f: f.optimality_key())
    selected = sorted_forms[:max_rows]
    base_form = next((f for f in forms if f.form_id == 0), None)
    if base_form is not None and all(f.form_id != 0 for f in selected):
        selected[-1] = base_form

    header = (
        f"{'ID':>3} | {'Джерело':<13} | {'N':>2} | {'/':>1} | {'H':>2} | {'W':>2} | "
        f"{'K':>2} | {'T1':>5} | {'Tp':>6} | {'Kп':>5} | {'Kе':>6} | {'Еквівалентна форма АВ'}"
    )
    sep = "-" * max(len(header) + 22, 118)
    lines = [header, sep]

    for f in selected:
        mark = " ★ ОПТ" if f.form_id == optimal_id else (" [БАЗ]" if f.form_id == 0 else "")
        short_expr = f.expr_str if len(f.expr_str) <= 44 else f.expr_str[:41] + "..."
        lines.append(
            f"{f.form_id:>3} | {f.source:<13} | {len(f.sim.tasks):>2} | {f.div_count:>1} | "
            f"{f.sim.tree_height:>2} | {f.sim.tree_max_width:>2} | {len(f.sim.steps):>2} | "
            f"{float(f.sim.t1):>5.1f} | {float(f.sim.tp):>6.3f} | {f.sim.speedup:>5.3f} | "
            f"{f.sim.efficiency * 100:>5.1f}% | {short_expr}{mark}"
        )

    if len(forms) > len(selected):
        lines.append(
            f"  ... (показано топ-{len(selected)} із {len(forms)} промодельованих унікальних форм)"
        )
    return "\n".join(lines)


def analyze_expression_lab6(
    name: str,
    expr: str,
    optimizer: ParallelExpressionOptimizer,
    show_gantt: bool = False,
) -> Optional[Tuple[EvaluatedForm, EvaluatedForm, DirectedSearchReport, int]]:
    analyzer = SyntaxAnalyzerFSM()
    errors = analyzer.analyze(expr)
    if errors:
        print(format_report(expr, errors))
        return None

    tokens, _ = Lexer().tokenize(expr)
    root = RecursiveDescentParser(tokens).parse()

    zero_issues = detect_division_by_zero(root)
    if zero_issues:
        print(f"Помилка ділення на нуль у виразі: {expr}")
        return None

    print("=" * 118)
    print(f"ДОСЛІДЖЕННЯ ЛР №6 — {name}")
    print(f"Вхідний вираз: {expr}")
    print(
        f"Архітектура ПКС: Динамічний конвеєр, P = {optimizer.config.stages} шарів, "
        f"{optimizer.config.memory_model}"
    )
    print("=" * 118)

    # --- Завдання 1: моделювання множини графів із ЛР №2–4 ---
    forms = optimizer.collect_and_simulate_lab2_to_4(root)
    base_form = forms[0]
    best_enum = min(forms, key=lambda f: f.optimality_key())

    print(f"\n[Завдання 1] Моделювання множини еквівалентних форм ЛР №2–4 (усього унікальних: {len(forms)}):")
    print(format_forms_table(forms, optimal_id=best_enum.form_id))

    gain_enum = (
        float((base_form.sim.tp - best_enum.sim.tp) / base_form.sim.tp) * 100.0
        if base_form.sim.tp > 0
        else 0.0
    )
    print(
        f"\n  Базова форма (ЛР №2):        {base_form.expr_str}\n"
        f"    -> Tp = {format_frac(base_form.sim.tp)}, Kп = {base_form.sim.speedup:.3f}, "
        f"Kе = {base_form.sim.efficiency * 100:.1f}%, N = {len(base_form.sim.tasks)}, "
        f"ділень = {base_form.div_count}"
    )
    print(
        f"  Оптимальна форма (ЛР №2–4):  {best_enum.expr_str} [{best_enum.source}]\n"
        f"    -> Tp = {format_frac(best_enum.sim.tp)}, Kп = {best_enum.sim.speedup:.3f}, "
        f"Kе = {best_enum.sim.efficiency * 100:.1f}%, N = {len(best_enum.sim.tasks)}, "
        f"ділень = {best_enum.div_count} | Скорочення Tp: {gain_enum:+.1f}%"
    )

    # --- Завдання 2: направлений пошук графів, адекватних архітектурі ПКС ---
    directed = optimizer.directed_architecture_search(
        root, beam_width=4, max_depth=5, max_evaluations=45
    )
    best_dir = directed.best_form
    gain_dir = (
        float((base_form.sim.tp - best_dir.sim.tp) / base_form.sim.tp) * 100.0
        if base_form.sim.tp > 0
        else 0.0
    )

    print(
        f"\n[Завдання 2] Направлений променевий пошук (Beam Search, ширина променя = 4, "
        f"глибина = {directed.depth_reached}):"
    )
    print(f"  Оцінено станів: {directed.evaluated_count} (проти {len(forms)} у повному пулі ЛР2–4)")
    print("  Траєкторія покращень цільового часу Tp:")
    for step_d, pcode, tp_v, ke_v, e_str in directed.trace:
        print(
            f"    Крок {step_d}: Tp = {format_frac(tp_v)}, Kе = {ke_v * 100:5.1f}% | "
            f"{e_str}  ({pcode})"
        )
    print(
        f"  Найкраща знайдена форма (направлений пошук): {best_dir.expr_str}\n"
        f"    -> Tp = {format_frac(best_dir.sim.tp)} "
        f"({best_dir.sim.tp.numerator}/{best_dir.sim.tp.denominator}), "
        f"Kп = {best_dir.sim.speedup:.3f}, Kе = {best_dir.sim.efficiency * 100:.1f}% | "
        f"Скорочення Tp: {gain_dir:+.1f}%"
    )

    # Обираємо абсолютного переможця між Завданням 1 та Завданням 2
    winner = best_dir if best_dir.optimality_key() < best_enum.optimality_key() else best_enum

    if show_gantt:
        print("\nДерево паралельної форми оптимального графа АВ:")
        print(format_tree_ascii(winner.parallel_tree))
        print("\nПотактова діаграма Ганта оптимального графа на 6-шаровому динамічному конвеєрі:")
        print(format_gantt_table(winner.sim))

    print()
    return base_form, winner, directed, len(forms)


def run_lab6_experiments() -> None:
    config = PipelineConfig(stages=6, memory_model="Спільна пам'ять")
    optimizer = ParallelExpressionOptimizer(config)

    experiments = [
        ("Тест 1 (Приклад ЛР3–4: комбінований)", "(a-c)*k + (b-c)*t - (a-t)*x", True),
        ("Тест 2 (A4: спільний дільник)", "a/b - c/b + 2/b", True),
        ("Тест 3 (A3: асоціативне групування)", "a*b - 2*a + b*c - c*2", False),
        ("Тест 4 (Д1: дистрибутивне розкриття)", "a*(b+c-1)*d", False),
        (
            "Тест 5 (Д4/A6: складний змішаний вираз)",
            "a - b*(k-t) - (f-g)*(f*5.9-q) - (f+g)/(d+q-w)",
            True,
        ),
    ]

    summary: List[Tuple[str, EvaluatedForm, EvaluatedForm, DirectedSearchReport, int]] = []
    for name, expr, show_gantt in experiments:
        res = analyze_expression_lab6(name, expr, optimizer, show_gantt=show_gantt)
        if res is not None:
            summary.append((name, *res))

    # Фінальна зведена таблиця всіх досліджень для звіту
    print("=" * 118)
    print("ПІДСУМКОВА ТАБЛИЦЯ ОПТИМІЗАЦІЇ ДЛЯ 6-ШАРОВОГО ДИНАМІЧНОГО КОНВЕЄРА (СПІЛЬНА ПАМ'ЯТЬ)")
    print("=" * 118)
    print(
        f"{'Тест':<38} | {'Tp_баз':>6} | {'Tp_опт':>6} | {'ΔTp':>7} | "
        f"{'Kп_опт':>6} | {'Kе_опт':>6} | {'Пул':>3} | {'Пош.':>4} | {'Оптимальна форма'}"
    )
    print("-" * 118)
    for name, base_f, win_f, dir_rep, pool_sz in summary:
        delta = (
            float((base_f.sim.tp - win_f.sim.tp) / base_f.sim.tp) * 100.0
            if base_f.sim.tp > 0
            else 0.0
        )
        short_win = win_f.expr_str if len(win_f.expr_str) <= 28 else win_f.expr_str[:25] + "..."
        print(
            f"{name:<38} | {float(base_f.sim.tp):>6.3f} | {float(win_f.sim.tp):>6.3f} | "
            f"{delta:>+6.1f}% | {win_f.sim.speedup:>6.3f} | {win_f.sim.efficiency * 100:>5.1f}% | "
            f"{pool_sz:>3} | {dir_rep.evaluated_count:>4} | {short_win}"
        )


if __name__ == "__main__":
    run_lab6_experiments()
    print("\n" + "=" * 118)
    print("Інтерактивний режим ЛР №6 (введіть порожній рядок для виходу):")
    opt = ParallelExpressionOptimizer(PipelineConfig(stages=6, memory_model="Спільна пам'ять"))
    while True:
        try:
            user_expr = input("\nВведіть вираз > ").strip()
        except EOFError:
            break
        if not user_expr:
            break
        analyze_expression_lab6("Користувацький вираз", user_expr, opt, show_gantt=True)
