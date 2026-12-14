from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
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
    assign_tiers_and_ids,
    build_parallel_tree,
    detect_division_by_zero,
    format_tree_ascii,
    simplify_ast,
)


# =============================================================================
# 1. КОНФІГУРАЦІЯ ДИНАМІЧНОГО КОНВЕЄРА (P = 6, СПІЛЬНА ПАМ'ЯТЬ)
# =============================================================================

@dataclass
class PipelineConfig:
    """Параметри конвеєрної ПКС із динамічною перебудовою такту."""
    stages: int = 6
    memory_model: str = "Спільна пам'ять"
    # Тривалість виконання кожної операції на одному послідовному процесорі (у базових одиницях часу)
    op_times: Dict[str, Fraction] = field(
        default_factory=lambda: {
            "+": Fraction(1),
            "-": Fraction(1),
            "*": Fraction(2),
            "/": Fraction(4),
            "u-": Fraction(1),
            "u+": Fraction(1),
            "func": Fraction(5),
        }
    )

    def get_op_time(self, op_type: str) -> Fraction:
        return self.op_times.get(op_type, Fraction(1))

    def get_stage_time(self, op_type: str) -> Fraction:
        """Тривалість одного шару конвеєра для операції заданого типу: tau(op) = t(op) / P."""
        return self.get_op_time(op_type) / self.stages

    def get_max_basic_stage_time(self) -> Fraction:
        """Тривалість такту конвеєра з постійним тактом (за найскладнішою алгебраїчною операцією '/')."""
        return max(self.op_times[op] for op in ("+", "-", "*", "/")) / self.stages


@dataclass
class TaskNode:
    """Вершина графа задач (окрема операція дерева паралельної форми)."""
    op_id: int
    op_type: str
    label: str
    tier: int
    exec_time: Fraction
    stage_time: Fraction
    predecessors: List[int] = field(default_factory=list)
    successors: List[int] = field(default_factory=list)
    cp_to_end: Fraction = Fraction(0)  # Критичний шлях за часом до кінця (кореня) графа


@dataclass
class PipelineStep:
    """Стан усіх P шарів конвеєра на окремому такті."""
    step_num: int
    stages: List[Optional[int]]  # [S1, S2, ..., SP] -> op_id або None (простій шару)
    delta_t: Fraction            # Динамічна тривалість поточного такту
    cum_time: Fraction           # Накопичений час на кінець такту
    dominant_op: str             # Тип операції, що визначив тривалість такту


@dataclass
class SimulationResult:
    """Повні результати моделювання виконання АВ на динамічному конвеєрі."""
    expr: str
    config: PipelineConfig
    tasks: Dict[int, TaskNode]
    steps: List[PipelineStep]
    t1: Fraction                 # Час послідовного виконання (1 процесор)
    tp: Fraction                 # Час виконання на динамічному конвеєрі
    t_const_pipeline: Fraction   # Для порівняння: час на конвеєрі з постійним тактом
    speedup: float               # Коефіцієнт прискорення Kп = T1 / Tp
    efficiency: float            # Коефіцієнт ефективності Kе = Kп / P
    stage_occupancy: float       # Середнє завантаження шарів конвеєра (частка зайнятих слотів)
    tree_height: int
    tree_max_width: int
    op_counts: Dict[str, int]
    start_step: Dict[int, int]
    end_step: Dict[int, int]


# =============================================================================
# 2. ПОБУДОВА ГРАФА ЗАДАЧ ІЗ ДЕРЕВА ЯПФ (ЛР №2)
# =============================================================================

def _short_ref(node: ASTNode) -> str:
    if isinstance(node, (NumNode, VarNode)):
        return node.to_str()
    return f"R{node.op_id}"


def extract_task_graph(root: ASTNode, config: PipelineConfig) -> Dict[int, TaskNode]:
    """
    Перетворює дерево паралельної форми (результат ЛР №2) на орієнтований ациклічний
    граф задач із вагами вершин та обчислює критичний шлях кожної вершини до кореня.
    """
    tiers = assign_tiers_and_ids(root)
    tasks: Dict[int, TaskNode] = {}

    for lvl in sorted(tiers.keys()):
        for node in tiers[lvl]:
            assert node.op_id is not None
            preds: List[int] = []

            if isinstance(node, BinOpNode):
                op_type = node.op
                label = f"{_short_ref(node.left)}{node.op}{_short_ref(node.right)}"
                if node.left.op_id is not None:
                    preds.append(node.left.op_id)
                if node.right.op_id is not None:
                    preds.append(node.right.op_id)
            elif isinstance(node, UnaryNode):
                op_type = f"u{node.op}"
                label = f"{node.op}{_short_ref(node.operand)}"
                if node.operand.op_id is not None:
                    preds.append(node.operand.op_id)
            elif isinstance(node, FuncNode):
                op_type = "func"
                args_s = ",".join(_short_ref(a) for a in node.args)
                label = f"{node.name}({args_s})"
                for a in node.args:
                    if a.op_id is not None:
                        preds.append(a.op_id)
            else:
                continue

            tasks[node.op_id] = TaskNode(
                op_id=node.op_id,
                op_type=op_type,
                label=label,
                tier=lvl,
                exec_time=config.get_op_time(op_type),
                stage_time=config.get_stage_time(op_type),
                predecessors=preds,
            )

    # Заповнення списків наступників (successors)
    for tid, task in tasks.items():
        for pid in task.predecessors:
            tasks[pid].successors.append(tid)

    # Обчислення критичного шляху за часом до кінця графа (T_кр.к)
    cp_cache: Dict[int, Fraction] = {}

    def _calc_cp(tid: int) -> Fraction:
        if tid in cp_cache:
            return cp_cache[tid]
        t = tasks[tid]
        if not t.successors:
            val = t.exec_time
        else:
            val = t.exec_time + max(_calc_cp(s) for s in t.successors)
        cp_cache[tid] = val
        return val

    for tid in tasks:
        tasks[tid].cp_to_end = _calc_cp(tid)

    return tasks


# =============================================================================
# 3. МОДЕЛЬ РОБОТИ ДИНАМІЧНОГО КОНВЕЄРА
# =============================================================================

class DynamicPipelineSimulator:
    """
    Програмна модель багатофункціональної конвеєрної ПКС із динамічною перебудовою
    такту, P шарами та спільною пам'яттю.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()

    def simulate(self, expr: str, parallel_tree: ASTNode) -> SimulationResult:
        tiers = assign_tiers_and_ids(parallel_tree)
        tasks = extract_task_graph(parallel_tree, self.config)

        tree_height = max(tiers.keys(), default=0)
        tree_max_width = max((len(v) for v in tiers.values()), default=0)

        op_counts: Dict[str, int] = {}
        for t in tasks.values():
            op_counts[t.op_type] = op_counts.get(t.op_type, 0) + 1

        # Випадок виродженого виразу без операцій (одна змінна або константа)
        if not tasks:
            return SimulationResult(
                expr=expr,
                config=self.config,
                tasks={},
                steps=[],
                t1=Fraction(0),
                tp=Fraction(0),
                t_const_pipeline=Fraction(0),
                speedup=1.0,
                efficiency=0.0,
                stage_occupancy=0.0,
                tree_height=0,
                tree_max_width=0,
                op_counts={},
                start_step={},
                end_step={},
            )

        p = self.config.stages
        stages: List[Optional[int]] = [None] * p
        completed: Set[int] = set()
        dispatched: Set[int] = set()
        steps_log: List[PipelineStep] = []
        start_step: Dict[int, int] = {}
        end_step: Dict[int, int] = {}

        total_time = Fraction(0)
        step_num = 0
        last_dispatched_op: Optional[str] = None

        while len(completed) < len(tasks):
            step_num += 1

            # 1. Формування черги готових операцій (усі операнди вже записані в спільну пам'ять)
            ready = [
                tid
                for tid, task in tasks.items()
                if tid not in dispatched and all(pr in completed for pr in task.predecessors)
            ]

            # Списковий пріоритет:
            # 1) найбільший критичний шлях до кінця графа (T_кр.к);
            # 2) групування однотипних операцій для зменшення «гальмування» такту;
            # 3) більша трудомісткість операції;
            # 4) номер операції.
            ready.sort(
                key=lambda tid: (
                    -tasks[tid].cp_to_end,
                    0 if tasks[tid].op_type == last_dispatched_op else 1,
                    -tasks[tid].exec_time,
                    tid,
                )
            )

            # 2. Зсув операцій по шарах конвеєра S1 -> S2 -> ... -> SP
            stages = [None] + stages[:-1]

            # 3. Завантаження першої за пріоритетом готової операції на вхід конвеєра (S1)
            if ready:
                chosen = ready[0]
                stages[0] = chosen
                dispatched.add(chosen)
                last_dispatched_op = tasks[chosen].op_type
                start_step[chosen] = step_num

            # 4. Динамічна перебудова такту:
            # тривалість такту = max тривалості шару серед усіх активних у конвеєрі операцій
            active_ids = [tid for tid in stages if tid is not None]
            dominant_id = max(active_ids, key=lambda tid: tasks[tid].stage_time)
            delta_t = tasks[dominant_id].stage_time
            total_time += delta_t

            steps_log.append(
                PipelineStep(
                    step_num=step_num,
                    stages=list(stages),
                    delta_t=delta_t,
                    cum_time=total_time,
                    dominant_op=tasks[dominant_id].op_type,
                )
            )

            # 5. Наприкінці такту операція в останньому шарі SP завершується та записує результат у спільну ОП
            finishing_id = stages[p - 1]
            if finishing_id is not None:
                completed.add(finishing_id)
                end_step[finishing_id] = step_num

        t1 = sum((t.exec_time for t in tasks.values()), Fraction(0))
        tp = total_time
        t_const = len(steps_log) * self.config.get_max_basic_stage_time()

        speedup = float(t1 / tp) if tp > 0 else 1.0
        efficiency = speedup / p
        stage_occupancy = len(tasks) / len(steps_log) if steps_log else 0.0

        return SimulationResult(
            expr=expr,
            config=self.config,
            tasks=tasks,
            steps=steps_log,
            t1=t1,
            tp=tp,
            t_const_pipeline=t_const,
            speedup=speedup,
            efficiency=efficiency,
            stage_occupancy=stage_occupancy,
            tree_height=tree_height,
            tree_max_width=tree_max_width,
            op_counts=op_counts,
            start_step=start_step,
            end_step=end_step,
        )


# =============================================================================
# 4. ФОРМАТУВАННЯ ТАБЛИЦІ РОБОТИ КОНВЕЄРА (ДІАГРАМА ГАНТА) І ЗВІТУ
# =============================================================================

def format_frac(val: Fraction) -> str:
    if val.denominator == 1:
        return f"{val.numerator}.000"
    return f"{float(val):.3f}"


def format_gantt_table(res: SimulationResult) -> str:
    """Формує потактову діаграму Ганта за шарами S1..SP динамічного конвеєра."""
    p = res.config.stages
    header_stages = " | ".join(f"{'S' + str(i + 1):^8}" for i in range(p))
    header = f"{'Такт':>4} | {header_stages} | {'Δt (дріб)':>10} | {'Δt':>6} | {'Σt':>7}"
    sep = "-" * len(header)
    lines = [header, sep]

    for st in res.steps:
        cells = []
        for tid in st.stages:
            if tid is None:
                cells.append(f"{'---':^8}")
            else:
                t = res.tasks[tid]
                cells.append(f"{f'#{t.op_id}({t.op_type})':^8}")
        frac_str = f"{st.delta_t.numerator}/{st.delta_t.denominator}"
        lines.append(
            f"{st.step_num:>4} | {' | '.join(cells)} | "
            f"{frac_str:>10} | {float(st.delta_t):>6.3f} | {float(st.cum_time):>7.3f}"
        )
    return "\n".join(lines)


def format_task_queue_info(res: SimulationResult) -> str:
    """Таблиця операцій графа із зазначенням ярусу, ваги, критичного шляху та тактів виконання."""
    lines = [
        f"{'ID':>3} | {'Операція':<14} | {'Тип':^4} | {'Ярус':>4} | "
        f"{'t_op':>4} | {'T_кр.к':>6} | {'Залежить від':<14} | {'Такти (S1..S6)':<14}"
    ]
    lines.append("-" * len(lines[0]))
    for tid in sorted(res.tasks.keys()):
        t = res.tasks[tid]
        preds = ", ".join(f"#{p}" for p in t.predecessors) if t.predecessors else "—"
        span = f"{res.start_step[tid]} .. {res.end_step[tid]}"
        lines.append(
            f"#{t.op_id:<2} | {t.label:<14} | {t.op_type:^4} | {t.tier:>4} | "
            f"{float(t.exec_time):>4.1f} | {float(t.cp_to_end):>6.1f} | {preds:<14} | {span:<14}"
        )
    return "\n".join(lines)


def print_simulation_report(res: SimulationResult, show_gantt: bool = True) -> None:
    cfg = res.config
    op_summary = ", ".join(
        f"'{k}': {v}" for k, v in sorted(res.op_counts.items())
    )
    print(f"Вхідний вираз:             {res.expr}")
    print(
        f"Параметри ПКС:             Динамічний конвеєр, P = {cfg.stages} шарів, {cfg.memory_model}"
    )
    print(
        f"Тривалість операцій:       +:{cfg.op_times['+']}, -:{cfg.op_times['-']}, "
        f"*:{cfg.op_times['*']}, /:{cfg.op_times['/']} "
        f"(шар = t_op / {cfg.stages})"
    )
    print(
        f"Характеристики дерева ЯПФ: Висота H = {res.tree_height}, "
        f"Макс. ширина W = {res.tree_max_width}, Операцій N = {len(res.tasks)} ({op_summary})"
    )
    print("\nТаблиця операцій та критичних шляхів (T_кр.к):")
    print(format_task_queue_info(res))

    if show_gantt:
        print("\nПотактова модель роботи динамічного конвеєра (Діаграма Ганта):")
        print(format_gantt_table(res))

    print("\nПоказники ефективності виконання:")
    print(f"  Кількість тактів конвеєра (K):        {len(res.steps)}")
    print(f"  Послідовний час виконання (T1):       {format_frac(res.t1)} ум. од.")
    print(
        f"  Час на динамічному конвеєрі (Tp):     {format_frac(res.tp)} ум. од. "
        f"(точний дріб: {res.tp.numerator}/{res.tp.denominator})"
    )
    print(
        f"  [Порівняння] Постійний такт (T_пост): {format_frac(res.t_const_pipeline)} ум. од. "
        f"(виграш динамічного такту: {float(res.t_const_pipeline / res.tp):.2f}x)"
    )
    print(f"  Коефіцієнт прискорення (Kп = T1/Tp):  {res.speedup:.3f}")
    print(
        f"  Коефіцієнт ефективності (Kе = Kп/P):  {res.efficiency:.3f} "
        f"({res.efficiency * 100:.1f}%)"
    )
    print(
        f"  Середнє завантаження шарів (N / K):   {res.stage_occupancy:.3f} "
        f"({res.stage_occupancy * 100:.1f}%)"
    )


def simulate_expression(
    expr: str,
    config: Optional[PipelineConfig] = None,
    show_tree: bool = False,
    show_gantt: bool = True,
) -> Optional[SimulationResult]:
    """Повний конвеєр ЛР №1 -> ЛР №2 -> ЛР №5 для заданого арифметичного виразу."""
    analyzer = SyntaxAnalyzerFSM()
    errors = analyzer.analyze(expr)
    if errors:
        print(format_report(expr, errors))
        return None

    tokens, _ = Lexer().tokenize(expr)
    raw_ast = RecursiveDescentParser(tokens).parse()

    zero_issues = detect_division_by_zero(raw_ast)
    if zero_issues:
        print(f"Помилка ділення на нуль у виразі: {expr}")
        for issue in zero_issues:
            print(f"  - Терм #{issue.term_index} [{issue.term_str}]: {issue.reason}")
        return None

    working_ast = raw_ast
    if raw_ast.has_variables_or_funcs():
        cand = simplify_ast(raw_ast)
        if cand.count_ops() < raw_ast.count_ops():
            working_ast = cand

    parallel_tree = build_parallel_tree(working_ast)
    assign_tiers_and_ids(parallel_tree)

    if show_tree:
        print("Дерево паралельної форми (ЛР №2):")
        print(format_tree_ascii(parallel_tree))
        print()

    sim = DynamicPipelineSimulator(config or PipelineConfig())
    result = sim.simulate(expr, parallel_tree)
    print_simulation_report(result, show_gantt=show_gantt)
    return result


def run_lab5_tests() -> None:
    config = PipelineConfig(stages=6, memory_model="Спільна пам'ять")
    tests = [
        ("Приклад із методички (Рис. 1)", "(A+B)+C/D+G*(K/L+M+N)", True),
        ("Приклад із пам'ятки ЛР2", "a+b*c + k - x - d - e - f/g/h/q", True),
        ("M1 (Однорідне додавання)", "a+b+c+d+e+f+g+h", True),
        ("M3 (Розпаралелене ділення)", "a/b/c/d/e/f/g/h", True),
        (
            "M4 (Складний змішаний вираз)",
            "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j",
            True,
        ),
    ]

    summary_rows: List[Tuple[str, SimulationResult]] = []

    for name, expr, show_gantt in tests:
        print("=" * 96)
        print(f"ТЕСТ ЛР №5: {name}")
        print("=" * 96)
        res = simulate_expression(
            expr,
            config=config,
            show_tree=(name == "Приклад із методички (Рис. 1)"),
            show_gantt=show_gantt,
        )
        if res is not None:
            summary_rows.append((name, res))
        print()

    # Зведена таблиця для зручного перенесення у звіт
    print("=" * 96)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ МОДЕЛЮВАННЯ (Динамічний конвеєр, P = 6, спільна пам'ять)")
    print("=" * 96)
    print(
        f"{'Тест':<32} | {'N':>2} | {'H':>2} | {'K':>3} | "
        f"{'T1':>6} | {'Tp':>6} | {'T_пост':>6} | {'Kп':>5} | {'Kе':>6}"
    )
    print("-" * 96)
    for name, r in summary_rows:
        print(
            f"{name:<32} | {len(r.tasks):>2} | {r.tree_height:>2} | {len(r.steps):>3} | "
            f"{float(r.t1):>6.2f} | {float(r.tp):>6.3f} | {float(r.t_const_pipeline):>6.3f} | "
            f"{r.speedup:>5.3f} | {r.efficiency * 100:>5.1f}%"
        )


if __name__ == "__main__":
    run_lab5_tests()
    print("\n" + "=" * 96)
    print("Інтерактивний режим ЛР №5 (введіть порожній рядок для виходу):")
    default_cfg = PipelineConfig(stages=6, memory_model="Спільна пам'ять")
    while True:
        try:
            user_expr = input("\nВведіть вираз > ").strip()
        except EOFError:
            break
        if not user_expr:
            break
        simulate_expression(user_expr, config=default_cfg, show_tree=True, show_gantt=True)
