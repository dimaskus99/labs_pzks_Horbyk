from __future__ import annotations

import os
import sys
from dataclasses import dataclass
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
    _flatten_add_raw,
    _flatten_mul_raw,
    assign_tiers_and_ids,
    build_parallel_tree,
    detect_division_by_zero,
    format_number,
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
)


# =============================================================================
# 1. КЛОНУВАННЯ AST ТА ПОБУДОВА ДЕРЕВА ЗА КРИТЕРІЄМ МІНІМАЛЬНОГО ЧАСУ («ЧАС»)
# =============================================================================

def clone_ast(node: ASTNode) -> ASTNode:
    """Створює глибоку копію AST, щоб нумерація ярусів не впливала на інші дерева."""
    if isinstance(node, NumNode):
        return NumNode(node.value)
    if isinstance(node, VarNode):
        return VarNode(node.name)
    if isinstance(node, UnaryNode):
        return UnaryNode(node.op, clone_ast(node.operand))
    if isinstance(node, BinOpNode):
        return BinOpNode(node.op, clone_ast(node.left), clone_ast(node.right))
    if isinstance(node, FuncNode):
        return FuncNode(node.name, [clone_ast(a) for a in node.args])
    return node


@dataclass
class _TimeDPState:
    flag: int
    node: ASTNode
    crit_time: Fraction
    height: int
    costly_ops: int

    def score(self) -> Tuple[Fraction, int, int]:
        return (self.crit_time, self.height, self.costly_ops)


def _node_crit_time_and_height(
    node: ASTNode, cfg: PipelineConfig
) -> Tuple[Fraction, int, int]:
    """Обчислює критичний час виконання (при необмежених ресурсах), висоту й число '-'/'/'."""
    if isinstance(node, (NumNode, VarNode)):
        return Fraction(0), 0, 0
    if isinstance(node, UnaryNode):
        ct, h, c = _node_crit_time_and_height(node.operand, cfg)
        return ct + cfg.get_op_time(f"u{node.op}"), h + 1, c + (1 if node.op == "-" else 0)
    if isinstance(node, FuncNode):
        sub = [_node_crit_time_and_height(a, cfg) for a in node.args]
        max_ct = max((x[0] for x in sub), default=Fraction(0))
        max_h = max((x[1] for x in sub), default=0)
        tot_c = sum(x[2] for x in sub)
        return max_ct + cfg.get_op_time("func"), max_h + 1, tot_c
    if isinstance(node, BinOpNode):
        lct, lh, lc = _node_crit_time_and_height(node.left, cfg)
        rct, rh, rc = _node_crit_time_and_height(node.right, cfg)
        op_t = cfg.get_op_time(node.op)
        cost = lc + rc + (1 if node.op in ("-", "/") else 0)
        return max(lct, rct) + op_t, max(lh, rh) + 1, cost
    return Fraction(0), 0, 0


def _balance_chain_time_dp(
    items: List[Tuple[int, ASTNode]], mode: str, cfg: PipelineConfig
) -> Tuple[int, ASTNode]:
    """Інтервальне ДП для побудови дерева мінімального часу («час») з урахуванням ваг операцій."""
    k = len(items)
    dp: List[List[Optional[_TimeDPState]]] = [[None] * k for _ in range(k)]

    for i in range(k):
        flag, node = items[i]
        ct, h, c = _node_crit_time_and_height(node, cfg)
        dp[i][i] = _TimeDPState(flag=flag, node=node, crit_time=ct, height=h, costly_ops=c)

    for length in range(2, k + 1):
        for i in range(k - length + 1):
            j = i + length - 1
            best: Optional[_TimeDPState] = None

            for m in range(i, j):
                left = dp[i][m]
                right = dp[m + 1][j]
                assert left is not None and right is not None

                if mode == "add":
                    if left.flag == 1 and right.flag == 1:
                        res_f, op, ln, rn, oc = 1, "+", left.node, right.node, 0
                    elif left.flag == 1 and right.flag == -1:
                        res_f, op, ln, rn, oc = 1, "-", left.node, right.node, 1
                    elif left.flag == -1 and right.flag == 1:
                        res_f, op, ln, rn, oc = 1, "-", right.node, left.node, 1
                    else:
                        res_f, op, ln, rn, oc = -1, "+", left.node, right.node, 0
                else:
                    if left.flag == 0 and right.flag == 0:
                        res_f, op, ln, rn, oc = 0, "*", left.node, right.node, 0
                    elif left.flag == 0 and right.flag == 1:
                        res_f, op, ln, rn, oc = 0, "/", left.node, right.node, 1
                    elif left.flag == 1 and right.flag == 0:
                        res_f, op, ln, rn, oc = 0, "/", right.node, left.node, 1
                    else:
                        res_f, op, ln, rn, oc = 1, "*", left.node, right.node, 0

                new_ct = max(left.crit_time, right.crit_time) + cfg.get_op_time(op)
                new_h = max(left.height, right.height) + 1
                cand = _TimeDPState(
                    flag=res_f,
                    node=BinOpNode(op, ln, rn),
                    crit_time=new_ct,
                    height=new_h,
                    costly_ops=left.costly_ops + right.costly_ops + oc,
                )
                if best is None or cand.score() < best.score():
                    best = cand

            dp[i][j] = best

    final_s = dp[0][k - 1]
    assert final_s is not None
    return final_s.flag, final_s.node


def build_time_optimal_tree(node: ASTNode, cfg: PipelineConfig) -> ASTNode:
    """Рекурсивно будує дерево за критерієм мінімального часу при необмежених ресурсах («час»)."""
    if isinstance(node, (NumNode, VarNode)):
        return clone_ast(node)
    if isinstance(node, FuncNode):
        return FuncNode(node.name, [build_time_optimal_tree(a, cfg) for a in node.args])
    if isinstance(node, UnaryNode):
        terms = _flatten_add_raw(node, sign=1)
        opt_terms = [(s, build_time_optimal_tree(t, cfg)) for s, t in terms]
        if len(opt_terms) == 1:
            s, t = opt_terms[0]
            return UnaryNode("-", t) if s < 0 else t
        rs, rn = _balance_chain_time_dp(opt_terms, "add", cfg)
        return UnaryNode("-", rn) if rs < 0 else rn
    if isinstance(node, BinOpNode):
        if node.op in ("+", "-"):
            terms = _flatten_add_raw(node, sign=1)
            opt_terms: List[Tuple[int, ASTNode]] = []
            for s, t in terms:
                bt = build_time_optimal_tree(t, cfg)
                if isinstance(bt, UnaryNode) and bt.op == "-":
                    opt_terms.append((-s, bt.operand))
                else:
                    opt_terms.append((s, bt))
            rs, rn = _balance_chain_time_dp(opt_terms, "add", cfg)
            return UnaryNode("-", rn) if rs < 0 else rn
        if node.op in ("*", "/"):
            sign, factors = _flatten_mul_raw(node, is_div=False)
            opt_factors = [
                (1 if is_d else 0, build_time_optimal_tree(f, cfg))
                for is_d, f in factors
            ]
            rd, rn = _balance_chain_time_dp(opt_factors, "mul", cfg)
            if rd == 1:
                rn = BinOpNode("/", NumNode(1.0), rn)
            return UnaryNode("-", rn) if sign < 0 else rn
    return clone_ast(node)


# =============================================================================
# 2. ОЦІНЮВАННЯ ФОРМ (3 ДЕРЕВА), ЗБІР ФОРМ ЛР3–4 ТА НАПРЯМЛЕНИЙ ПОШУК
# =============================================================================

@dataclass
class FormEvaluation:
    """Результат оцінювання однієї еквівалентної форми за трьома способами побудови дерева."""
    expr_str: str
    source: str                 # "вихідна", "асоціативна", "дистрибутивна"
    node: ASTNode
    trees: Dict[str, ASTNode]   # {"як записано": ..., "яруси": ..., "час": ...}
    sims: Dict[str, SimulationResult]
    best_mode: str
    best_tree: ASTNode
    best_sim: SimulationResult
    ka_rel: float               # Kп = T1_вих / Tp_опт (спільна база T1)
    eff_rel: float              # E = Kп / P

    @property
    def ops(self) -> int:
        return len(self.best_sim.tasks)

    @property
    def tp(self) -> Fraction:
        return self.best_sim.tp

    def sort_key(self) -> Tuple[Fraction, int, int]:
        return (self.best_sim.tp, self.ops, self.best_sim.tree_height)


def _trees(form: ASTNode, cfg: PipelineConfig) -> Dict[str, ASTNode]:
    """Будує три варіанти дерева для заданої форми: «як записано», «яруси», «час»."""
    t_as_is = clone_ast(form)
    t_tiers = build_parallel_tree(clone_ast(form))
    t_time = build_time_optimal_tree(clone_ast(form), cfg)
    return {
        "як записано": t_as_is,
        "яруси": t_tiers,
        "час": t_time,
    }


def evaluate(
    form: ASTNode, source: str, cfg: PipelineConfig, base_t1: Fraction
) -> FormEvaluation:
    """Моделює всі три дерева форми на 6-шаровому динамічному конвеєрі (ЛР5)."""
    expr_str = pretty_expr(form)
    sim_engine = DynamicPipelineSimulator(cfg)
    tree_map = _trees(form, cfg)
    sim_map: Dict[str, SimulationResult] = {}

    for mode_name, t_node in tree_map.items():
        assign_tiers_and_ids(t_node)
        sim_map[mode_name] = sim_engine.simulate(expr_str, t_node)

    # Вибір найкращого способу побудови дерева для даної форми
    mode_order = ["як записано", "яруси", "час"]
    best_mode = min(
        mode_order,
        key=lambda m: (
            sim_map[m].tp,
            len(sim_map[m].tasks),
            sim_map[m].tree_height,
        ),
    )
    best_sim = sim_map[best_mode]
    best_tree = tree_map[best_mode]
    assign_tiers_and_ids(best_tree)

    ka_rel = float(base_t1 / best_sim.tp) if best_sim.tp > 0 else 1.0
    eff_rel = ka_rel / cfg.stages

    return FormEvaluation(
        expr_str=expr_str,
        source=source,
        node=form,
        trees=tree_map,
        sims=sim_map,
        best_mode=best_mode,
        best_tree=best_tree,
        best_sim=best_sim,
        ka_rel=ka_rel,
        eff_rel=eff_rel,
    )


def collect_forms(
    root: ASTNode, max_assoc: int = 40, max_distr: int = 40
) -> List[Tuple[ASTNode, str]]:
    """
    Об'єднує вихідний вираз, асоціативні форми (ЛР3) та дистрибутивні форми (ЛР4)
    з відкиданням дублікатів за канонічним ключем.
    """
    seen: Set[str] = set()
    result: List[Tuple[ASTNode, str]] = []

    def _add(node: ASTNode, src: str) -> None:
        ck = canonical_key(node)
        if ck not in seen and verify_equivalence(root, node):
            seen.add(ck)
            result.append((node, src))

    _add(root, "вихідна")

    assoc = find_associative_forms(
        root, max_bfs_states=max_assoc, max_best_first_states=max_assoc
    )
    for f in assoc[1:]:
        _add(f.node, "асоціативна")

    distr = find_distributive_forms(
        root, max_bfs_states=max_distr, max_best_first_states=max_distr
    )
    for f in distr[1:]:
        _add(f.node, "дистрибутивна")

    return result


def directed_search(
    root: ASTNode,
    cfg: PipelineConfig,
    base_t1: Fraction,
    max_steps: int = 25,
) -> Tuple[FormEvaluation, List[Tuple[int, FormEvaluation]], int]:
    """
    Напрямлений пошук (спуск за найкращим сусідом):
    на кожному кроці генеруються всі 1-крокові сусіди за ЛР3 (асоціативний)
    та ЛР4 (дистрибутивний), оцінюються з кешуванням і обирається найкращий за (Tp, N).
    """
    cache: Dict[str, FormEvaluation] = {}

    def _eval_cached(node: ASTNode, src: str) -> FormEvaluation:
        ck = canonical_key(node)
        if ck not in cache:
            cache[ck] = evaluate(node, src, cfg, base_t1)
        return cache[ck]

    cur = _eval_cached(root, "вихідна")
    trace: List[Tuple[int, FormEvaluation]] = [(0, cur)]

    for step in range(1, max_steps + 1):
        neighbors: List[Tuple[ASTNode, str]] = []
        for n_node, _ in generate_one_step_factorings(cur.node):
            neighbors.append((n_node, "асоціативна"))
        for n_node, _ in generate_one_step_expansions(cur.node):
            neighbors.append((n_node, "дистрибутивна"))

        best_neighbor: Optional[FormEvaluation] = None
        for n_node, n_src in neighbors:
            if not verify_equivalence(root, n_node):
                continue
            ev = _eval_cached(n_node, n_src)
            if best_neighbor is None or ev.sort_key() < best_neighbor.sort_key():
                best_neighbor = ev

        if best_neighbor is not None and best_neighbor.sort_key() < cur.sort_key():
            cur = best_neighbor
            trace.append((step, cur))
        else:
            break

    return cur, trace, len(cache)


# =============================================================================
# 3. ПОБУДОВА ГРАФІЧНИХ ДІАГРАМ (PNG ДЛЯ ЗВІТУ РГР)
# =============================================================================

def draw_tree_png(tree: ASTNode, title: str, out_path: str) -> bool:
    """Малює дерево паралельної форми з лініями ярусів у PNG-файл."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        return False

    assign_tiers_and_ids(tree)
    coords: Dict[int, Tuple[float, float]] = {}
    node_map: Dict[int, ASTNode] = {}
    edges: List[Tuple[int, int]] = []
    leaf_x = [0.0]

    def _layout(n: ASTNode) -> float:
        nid = id(n)
        node_map[nid] = n
        children: List[ASTNode] = []
        if isinstance(n, BinOpNode):
            children = [n.left, n.right]
        elif isinstance(n, UnaryNode):
            children = [n.operand]
        elif isinstance(n, FuncNode):
            children = list(n.args)

        if not children:
            x = leaf_x[0]
            leaf_x[0] += 1.35
            coords[nid] = (x, 0.0)
            return x

        xs = [_layout(ch) for ch in children]
        x = sum(xs) / len(xs)
        y = float(n.level)
        coords[nid] = (x, y)
        for ch in children:
            edges.append((nid, id(ch)))
        return x

    _layout(tree)
    max_lvl = max((int(y) for _, y in coords.values()), default=1)
    max_x = max((x for x, _ in coords.values()), default=1.0)
    min_x = min((x for x, _ in coords.values()), default=0.0)

    fig_w = max(7.5, (max_x - min_x + 2.5) * 0.85)
    fig_h = max(4.2, (max_lvl + 1.8) * 1.05)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)

    # Горизонтальні лінії ярусів
    for lvl in range(1, max_lvl + 1):
        ax.axhline(lvl, color="#d0d7de", linestyle="--", linewidth=0.9, zorder=0)
        ax.text(
            min_x - 1.1,
            lvl,
            f"ярус {lvl}",
            va="center",
            ha="right",
            fontsize=9,
            color="#57606a",
        )

    # Ребра дерева
    for u, v in edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax.plot([x1, x2], [y1, y2], color="#2f363d", linewidth=1.3, zorder=1)

    # Вершини дерева
    for nid, (x, y) in coords.items():
        n = node_map[nid]
        if isinstance(n, (NumNode, VarNode)):
            lbl = format_number(n.value) if isinstance(n, NumNode) else n.name
            box = FancyBboxPatch(
                (x - 0.28, y - 0.22),
                0.56,
                0.44,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor="#dbeafe",
                edgecolor="#3b82f6",
                linewidth=1.2,
                zorder=3,
            )
            ax.add_patch(box)
            ax.text(x, y, lbl, ha="center", va="center", fontsize=10, weight="bold", zorder=4)
        else:
            if isinstance(n, BinOpNode):
                lbl = n.op
            elif isinstance(n, UnaryNode):
                lbl = n.op
            elif isinstance(n, FuncNode):
                lbl = n.name
            else:
                lbl = "?"
            circ = plt.Circle(
                (x, y),
                0.28,
                facecolor="#fef08a",
                edgecolor="#b45309",
                linewidth=1.3,
                zorder=3,
            )
            ax.add_patch(circ)
            ax.text(x, y, lbl, ha="center", va="center", fontsize=11, weight="bold", zorder=4)
            if n.op_id is not None:
                ax.text(
                    x + 0.34,
                    y + 0.16,
                    f"#{n.op_id}",
                    ha="left",
                    va="center",
                    fontsize=8,
                    color="#6b7280",
                    zorder=4,
                )

    ax.set_xlim(min_x - 2.0, max_x + 1.0)
    ax.set_ylim(-0.6, max_lvl + 0.7)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=10, weight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def draw_gantt_png(
    res: SimulationResult,
    title: str,
    out_path: str,
    ka_rel: Optional[float] = None,
    eff_rel: Optional[float] = None,
) -> bool:
    """
    Малює часову діаграму Ганта роботи 6-шарового динамічного конвеєра у PNG.
    Ширина кожного стовпця пропорційна реальній динамічній тривалості такту Δt_k!
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch, Rectangle
    except ImportError:
        return False

    colors = {
        "+": "#93c5fd",
        "u+": "#93c5fd",
        "-": "#fca5a5",
        "u-": "#fca5a5",
        "*": "#86efac",
        "/": "#fde047",
        "func": "#d8b4fe",
    }

    p = res.config.stages
    total_t = float(res.tp) if res.tp > 0 else 1.0
    fig, ax = plt.subplots(figsize=(max(9.0, min(14.0, total_t * 0.9 + 3.0)), 4.6), dpi=160)

    # Вертикальні пунктирні межі тактів конвеєра
    for st in res.steps:
        x_end = float(st.cum_time)
        ax.axvline(x_end, color="#e5e7eb", linestyle=":", linewidth=0.8, zorder=0)

    for st in res.steps:
        x0 = float(st.cum_time - st.delta_t)
        w = float(st.delta_t)
        for s_idx, tid in enumerate(st.stages):
            if tid is None:
                continue
            task = res.tasks[tid]
            col = colors.get(task.op_type, "#cbd5e1")
            rect = Rectangle(
                (x0, s_idx - 0.36),
                w,
                0.72,
                facecolor=col,
                edgecolor="#374151",
                linewidth=0.7,
                zorder=2,
            )
            ax.add_patch(rect)
            # Підпис усередині блоку, якщо вистачає ширини
            if w >= total_t * 0.032:
                txt = f"#{tid}({task.op_type})" if w >= total_t * 0.065 else f"#{tid}"
                ax.text(
                    x0 + w / 2.0,
                    s_idx,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=7.5 if w < total_t * 0.065 else 8.0,
                    color="#111827",
                    zorder=3,
                )

    ax.set_yticks(range(p))
    ax.set_yticklabels([f"Шар S{i + 1}" for i in range(p)], fontsize=9.5, weight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.0, total_t)
    ax.set_ylim(p - 0.55, -0.55)
    ax.set_xlabel("Реальний час виконання t (ум. од. — ширина блоку відповідає динамічному такту Δt)", fontsize=9.5)

    metrics_tail = f"Tp = {format_frac(res.tp)}, K = {len(res.steps)} тактів"
    if ka_rel is not None and eff_rel is not None:
        metrics_tail += f", Kп = {ka_rel:.2f}, Kе = {eff_rel * 100:.1f}%"
    ax.set_title(f"{title}\n({metrics_tail})", fontsize=10.5, weight="bold", pad=10)

    legend_items = [
        Patch(facecolor="#93c5fd", edgecolor="#374151", label="+ (1/6)"),
        Patch(facecolor="#fca5a5", edgecolor="#374151", label="- (1/6)"),
        Patch(facecolor="#86efac", edgecolor="#374151", label="* (2/6)"),
        Patch(facecolor="#fde047", edgecolor="#374151", label="/ (4/6)"),
    ]
    ax.legend(handles=legend_items, loc="upper right", ncol=4, fontsize=8.5, framealpha=0.92)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


# =============================================================================
# 4. ПОВНИЙ ЦИКЛ ДОСЛІДЖЕННЯ ОДНОГО ВИРАЗУ ТА ЗВЕДЕНА ТАБЛИЦЯ РГР
# =============================================================================

@dataclass
class ExperimentSummary:
    index: int
    expr: str
    t1: Fraction
    tp_orig_as_is: Fraction
    tp_opt: Fraction
    opt_expr: str
    opt_mode: str
    opt_source: str
    ka_rel: float
    eff_rel: float
    gain: float
    directed_evals: int
    full_evals: int
    matched_global: bool


def run(
    expr: str,
    cfg: PipelineConfig,
    out_prefix: str = "rgr_plots/ex",
    exp_index: int = 1,
    max_table_rows: int = 15,
) -> Optional[ExperimentSummary]:
    """Повний цикл РГР для одного арифметичного виразу: таблиця, оптимум, пошук, графіки."""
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
        for issue in zero_issues:
            print(f"  - Терм #{issue.term_index} [{issue.term_str}]: {issue.reason}")
        return None

    # Базовий послідовний час T1 вихідного виразу (спільна база для порівняння всіх форм)
    base_as_is_sim = DynamicPipelineSimulator(cfg).simulate(pretty_expr(root), clone_ast(root))
    base_t1 = base_as_is_sim.t1

    # Збір та оцінювання всіх форм ЛР3–4
    raw_forms = collect_forms(root)
    evaluated_forms = [evaluate(node, src, cfg, base_t1) for node, src in raw_forms]

    orig_eval = evaluated_forms[0]
    sorted_evals = sorted(evaluated_forms, key=lambda e: e.sort_key())
    best_eval = sorted_evals[0]

    n_assoc = sum(1 for _, s in raw_forms if s == "асоціативна")
    n_distr = sum(1 for _, s in raw_forms if s == "дистрибутивна")

    print("=" * 112)
    print(f"ПРИКЛАД {exp_index}: {expr}")
    print("=" * 112)
    print(
        f"Параметри ПКС: Динамічний конвеєр, P = {cfg.stages} шарів, {cfg.memory_model} | "
        f"Час операцій: +=1, -=1, *=2, /=4 (шар = t_op/{cfg.stages})"
    )
    print(f"T1 (вихідний вираз, послідовно) = {format_frac(base_t1)} ум. од.")
    print(
        f"Всього унікальних форм: {len(evaluated_forms)} "
        f"(асоціативних / дистрибутивних / вихідна: {n_assoc} / {n_distr} / 1)\n"
    )

    header = (
        f"{'№':>2} | {'Форма':<44} | {'Тип':<13} | "
        f"{'Tp(зап.)':>8} | {'Tp(яр.)':>7} | {'Tp(час)':>7} | {'Kп':>5} | {'Kе':>6}"
    )
    print(header)
    print("-" * len(header))

    shown = sorted_evals[:max_table_rows]
    if orig_eval not in shown:
        shown[-1] = orig_eval

    for idx, ev in enumerate(shown, start=1):
        s_expr = ev.expr_str if len(ev.expr_str) <= 44 else ev.expr_str[:41] + "..."
        tp_z = float(ev.sims["як записано"].tp)
        tp_y = float(ev.sims["яруси"].tp)
        tp_c = float(ev.sims["час"].tp)
        print(
            f"{idx:>2} | {s_expr:<44} | {ev.source:<13} | "
            f"{tp_z:>8.3f} | {tp_y:>7.3f} | {tp_c:>7.3f} | "
            f"{ev.ka_rel:>5.2f} | {ev.eff_rel * 100:>5.1f}%"
        )

    if len(evaluated_forms) > len(shown):
        print(f"  (показано {len(shown)} найкращих із {len(evaluated_forms)} форм)")

    tp_orig_z = orig_eval.sims["як записано"].tp
    tp_orig_y = orig_eval.sims["яруси"].tp
    tp_orig_c = orig_eval.sims["час"].tp
    gain = float(tp_orig_z / best_eval.tp) if best_eval.tp > 0 else 1.0

    print(
        f"\nВихідна форма: Tp(зап.) = {format_frac(tp_orig_z)}, "
        f"Tp(яр.) = {format_frac(tp_orig_y)}, Tp(час) = {format_frac(tp_orig_c)}"
    )
    print(
        f"ОПТИМАЛЬНО:    {best_eval.expr_str} "
        f"({best_eval.source}, дерево «{best_eval.best_mode}», {best_eval.ops} операцій)"
    )
    print(
        f"               Tp = {format_frac(best_eval.tp)} "
        f"({best_eval.tp.numerator}/{best_eval.tp.denominator}), "
        f"Kп = {best_eval.ka_rel:.3f}, Kе = {best_eval.eff_rel:.3f} ({best_eval.eff_rel * 100:.1f}%)"
    )
    print(f"Виграш у часі відносно вихідного виразу «як записано»: {gain:.2f}x")

    # Напрямлений пошук (спуск за найкращим сусідом)
    dir_best, dir_trace, dir_evals = directed_search(root, cfg, base_t1)
    matched = dir_best.tp <= best_eval.tp

    print("\nНапрямлений пошук (спуск за найкращим сусідом):")
    for step_num, ev in dir_trace:
        print(
            f"  крок {step_num}: {ev.expr_str} "
            f"-> Tp = {format_frac(ev.tp)} (дерево «{ev.best_mode}»), операцій = {ev.ops}"
        )

    # Якщо напрямлений пошук знайшов ще кращу комбіновану форму поза базовим пулом — фіксуємо це
    final_winner = dir_best if dir_best.sort_key() < best_eval.sort_key() else best_eval
    status = "збігається" if dir_best.tp == best_eval.tp else (
        "знайдено кращий комбінований оптимум!" if dir_best.tp < best_eval.tp else "локальний мінімум"
    )
    print(
        f"Перебрано форм: {dir_evals} (повний перебір пулу ЛР3–4: {len(evaluated_forms)}); "
        f"знайдено Tp = {format_frac(dir_best.tp)}, оптимум пулу Tp = {format_frac(best_eval.tp)} — {status}."
    )

    # Генерація PNG-графіків для вставки у звіт РГР
    out_dir = os.path.dirname(out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    tree_path = f"{out_prefix}_tree.png"
    gantt_orig_path = f"{out_prefix}_gantt_orig.png"
    gantt_opt_path = f"{out_prefix}_gantt_opt.png"

    ok1 = draw_tree_png(
        final_winner.best_tree,
        f"Оптимальне дерево («{final_winner.best_mode}»): {final_winner.expr_str}",
        tree_path,
    )
    ok2 = draw_gantt_png(
        orig_eval.sims["як записано"],
        f"Вихідний вираз «як записано»: {orig_eval.expr_str}",
        gantt_orig_path,
        ka_rel=float(base_t1 / tp_orig_z) if tp_orig_z > 0 else 1.0,
        eff_rel=(float(base_t1 / tp_orig_z) / cfg.stages) if tp_orig_z > 0 else 0.0,
    )
    ok3 = draw_gantt_png(
        final_winner.best_sim,
        f"Оптимальна форма («{final_winner.best_mode}»): {final_winner.expr_str}",
        gantt_opt_path,
        ka_rel=final_winner.ka_rel,
        eff_rel=final_winner.eff_rel,
    )

    if ok1 and ok2 and ok3:
        print(
            f"\nГрафіки для звіту збережено: {tree_path}, {gantt_orig_path}, {gantt_opt_path}"
        )
    else:
        print("\n[Порада] Встановіть matplotlib (pip install matplotlib) для автогенерації PNG-графіків.")
        print("Оптимальне дерево (текстовий вигляд):")
        print(format_tree_ascii(final_winner.best_tree))

    print()
    final_gain = float(tp_orig_z / final_winner.tp) if final_winner.tp > 0 else 1.0
    return ExperimentSummary(
        index=exp_index,
        expr=expr,
        t1=base_t1,
        tp_orig_as_is=tp_orig_z,
        tp_opt=final_winner.tp,
        opt_expr=final_winner.expr_str,
        opt_mode=final_winner.best_mode,
        opt_source=final_winner.source,
        ka_rel=final_winner.ka_rel,
        eff_rel=final_winner.eff_rel,
        gain=final_gain,
        directed_evals=dir_evals,
        full_evals=len(evaluated_forms),
        matched_global=matched,
    )


def main() -> None:
    cfg = PipelineConfig(stages=6, memory_model="Спільна пам'ять")

    # Якщо вираз передано аргументом командного рядка — запускаємо лише його
    if len(sys.argv) > 1:
        expr_arg = " ".join(sys.argv[1:]).strip()
        run(expr_arg, cfg, out_prefix="rgr_plots/custom", exp_index=1)
        return

    # 5 дослідницьких прикладів для розділу 4 РГР
    examples = [
        "a*b + a*c + a*d + a*e - f/g",
        "a/b - c/b + 2/b - d/b + e*f",
        "(a+b)*(c-d)/(e+f) + g*h - k",
        "(a*b + a*c + a*d)*(e*f + e*g) - (h/i + j/k)",
        "a - b*(k-t) - (f-g)*(f*5.9-q) - (f+g)/(d+q-w)",
    ]

    summaries: List[ExperimentSummary] = []
    for i, ex in enumerate(examples, start=1):
        res = run(ex, cfg, out_prefix=f"rgr_plots/ex{i}", exp_index=i)
        if res is not None:
            summaries.append(res)

    print("=" * 116)
    print("ТАБЛИЦЯ 2 — ПІДСУМОК ДОСЛІДЖЕНЬ РГР (Динамічний конвеєр, P = 6, спільна пам'ять)")
    print("=" * 116)
    print(
        f"{'№':>2} | {'Вихідний вираз':<34} | {'T1':>5} | {'Tp(вих)':>7} | {'Tp(опт)':>7} | "
        f"{'Kп/Kе':>11} | {'Виграш':>6} | {'Пош./Пул':>8} | {'Оптимальна форма (дерево)'}"
    )
    print("-" * 116)
    for s in summaries:
        e_short = s.expr if len(s.expr) <= 34 else s.expr[:31] + "..."
        opt_short = f"{s.opt_expr} («{s.opt_mode}»)"
        if len(opt_short) > 34:
            opt_short = opt_short[:31] + "..."
        print(
            f"{s.index:>2} | {e_short:<34} | {float(s.t1):>5.1f} | "
            f"{float(s.tp_orig_as_is):>7.3f} | {float(s.tp_opt):>7.3f} | "
            f"{s.ka_rel:>4.2f}/{s.eff_rel:>4.2f} | {s.gain:>5.2f}x | "
            f"{s.directed_evals:>3}/{s.full_evals:<4} | {opt_short}"
        )


if __name__ == "__main__":
    main()
