from fractions import Fraction

from lab1_analyzer import Lexer, SyntaxAnalyzerFSM
from lab2_parallel_tree import (
    RecursiveDescentParser,
    assign_tiers_and_ids,
    build_parallel_tree,
    detect_division_by_zero,
)
from lab3_associative import find_associative_forms, verify_equivalence
from lab4_distributive import find_distributive_forms
from lab5_dynamic_pipeline import DynamicPipelineSimulator, PipelineConfig
from lab6_rgr import collect_forms, directed_search, evaluate


def _parse(expr: str):
    tokens, _ = Lexer().tokenize(expr)
    return RecursiveDescentParser(tokens).parse()


def test_lab1_analyzer() -> None:
    fsm = SyntaxAnalyzerFSM()
    assert fsm.analyze("a + b * (c - 4.5) / d") == []
    assert fsm.analyze("-f2(t) + g() / func(-t/q, f(4-t))") == []
    errs = fsm.analyze("-a ++ b - 2v*func((t+2 -, sin(x/*2.01.2), )/8(-)**")
    assert len(errs) >= 10


def test_lab2_parallel_and_numeric() -> None:
    numeric_cases = [
        ("5040/8/7/6/5/4/3/2", 0.125, 3),
        ("10-9-8-7-6-5-4-3-2-1", -35.0, 4),
        ("64-(32-16)-8-(4-2-1)", 39.0, 3),
    ]
    for expr, expected_val, max_h in numeric_cases:
        ptree = build_parallel_tree(_parse(expr))
        tiers = assign_tiers_and_ids(ptree)
        assert abs(ptree.evaluate() - expected_val) < 1e-9
        assert max(tiers.keys()) <= max_h

    zero_ast = _parse("a*2/0 + b/(b+b*0-1*b) - 1/(c*2*4.76*(1-2+1))")
    assert len(detect_division_by_zero(zero_ast)) == 3


def test_lab3_lab4_equivalent_forms() -> None:
    expr_a = "a*b - 2*a + b*c - c*2"
    root_a = _parse(expr_a)
    assoc_forms = find_associative_forms(root_a)
    assert len(assoc_forms) >= 3
    assert all(f.is_valid for f in assoc_forms)
    assert min(f.ops for f in assoc_forms) == 3  # (a + c)*(b - 2)

    expr_d = "(1-d)/(a+b-2)/e"
    root_d = _parse(expr_d)
    distr_forms = find_distributive_forms(root_d)
    assert len(distr_forms) >= 3
    assert all(f.is_valid and verify_equivalence(root_d, f.node) for f in distr_forms)


def test_lab5_dynamic_pipeline_schedule() -> None:
    cfg = PipelineConfig(stages=6, memory_model="Спільна пам'ять")
    sim = DynamicPipelineSimulator(cfg)

    ptree = build_parallel_tree(_parse("(A+B)+C/D+G*(K/L+M+N)"))
    res = sim.simulate("(A+B)+C/D+G*(K/L+M+N)", ptree)

    # Перевірка залежностей даних: кожна операція стартує лише після завершення всіх попередників
    for tid, task in res.tasks.items():
        for pred in task.predecessors:
            assert res.start_step[tid] > res.end_step[pred]
        # Проходження рівно P = 6 шарів конвеєра
        assert res.end_step[tid] - res.start_step[tid] + 1 == cfg.stages

    assert res.tp < res.t_const_pipeline
    assert res.t1 == Fraction(15)


def test_rgr_optimization_and_directed_search() -> None:
    cfg = PipelineConfig(stages=6, memory_model="Спільна пам'ять")
    expr = "a/b - c/b + 2/b - d/b + e*f"
    root = _parse(expr)

    base_sim = DynamicPipelineSimulator(cfg).simulate(expr, root)
    forms = collect_forms(root)
    evals = [evaluate(n, s, cfg, base_sim.t1) for n, s in forms]
    best_full = min(evals, key=lambda e: e.sort_key())

    dir_best, _, _ = directed_search(root, cfg, base_sim.t1)
    assert dir_best.tp <= best_full.tp
    assert best_full.tp < evals[0].sims["як записано"].tp


if __name__ == "__main__":
    tests = [
        test_lab1_analyzer,
        test_lab2_parallel_and_numeric,
        test_lab3_lab4_equivalent_forms,
        test_lab5_dynamic_pipeline_schedule,
        test_rgr_optimization_and_directed_search,
    ]
    for fn in tests:
        fn()
        print(f"OK   {fn.__name__}")
    print("\nУсі автоматичні тести пройдено успішно.")
