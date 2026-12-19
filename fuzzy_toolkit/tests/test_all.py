"""Simple integration tests for fuzzy_toolkit."""

import numpy as np
import fuzzy_toolkit as ft


def test_membership():
    x = np.array([0.0, 2.5, 5.0, 7.5, 10.0])
    assert np.allclose(ft.trimf(x, 0, 5, 10), [0.0, 0.5, 1.0, 0.5, 0.0])
    assert np.allclose(ft.trapmf(x, 0, 2.5, 7.5, 10), [0.0, 1.0, 1.0, 1.0, 0.0])
    assert np.isclose(ft.gaussmf(x, 5.0, 2.0)[2], 1.0)
    assert np.isclose(ft.membership_degree(2.5, "trimf", (0, 5, 10)), 0.5)
    print("[PASS] Team 1: membership")


def test_logic_relations():
    assert np.array_equal(ft.crisp_and([1, 0], [1, 1]), [1, 0])
    assert np.array_equal(ft.crisp_or([1, 0], [0, 0]), [1, 0])
    assert np.array_equal(ft.crisp_not([1, 0]), [0, 1])

    R = ft.relation_matrix([1, 2], [1, 2], lambda x, y: float(x <= y))
    assert np.allclose(R, [[1.0, 1.0], [0.0, 1.0]])

    R1 = np.array([[0.5, 0.1], [0.2, 0.9]])
    S1 = np.array([[0.6, 0.4], [0.5, 0.8]])
    assert np.allclose(ft.max_min_composition(R1, S1), [[0.5, 0.4], [0.5, 0.8]])
    print("[PASS] Team 2: logic_relations")


def test_set_properties():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    mu = np.array([0.0, 0.5, 1.0, 0.5, 0.0])

    assert np.allclose(ft.support(mu, x), [1.0, 2.0, 3.0])
    assert np.allclose(ft.core(mu, x), [2.0])
    assert np.allclose(ft.alpha_cut(mu, x, 0.5), [1.0, 2.0, 3.0])
    assert np.allclose(ft.strong_alpha_cut(mu, x, 0.5), [2.0])
    assert np.isclose(ft.cardinality(mu), 2.0)
    assert np.isclose(ft.relative_cardinality(mu), 0.4)
    assert ft.is_convex(mu) is True
    assert ft.is_symmetric(mu) is True
    assert np.isclose(ft.bandwidth(mu, x), 2.0)
    print("[PASS] Team 3: set_properties")


def test_operations():
    a = np.array([0.2, 0.8])
    b = np.array([0.5, 0.6])

    assert np.allclose(ft.fuzzy_complement(a), [0.8, 0.2])
    assert np.allclose(ft.fuzzy_union_max(a, b), [0.5, 0.8])
    assert np.allclose(ft.fuzzy_intersection_min(a, b), [0.2, 0.6])
    assert np.allclose(ft.fuzzy_algebraic_product(a, b), [0.1, 0.48])
    assert np.allclose(ft.fuzzy_algebraic_sum(a, b), [0.6, 0.92])
    assert np.allclose(ft.fuzzy_bounded_sum(a, b), [0.7, 1.0])
    assert np.allclose(ft.fuzzy_bounded_difference(a, b), [0.0, 0.2])
    print("[PASS] Team 4: operations")


def test_relations():
    R = ft.build_relation([0.2, 0.7], [0.5, 0.6], np.minimum)
    assert np.allclose(R, [[0.2, 0.2], [0.5, 0.6]])

    R1 = np.array([[0.5, 0.1], [0.2, 0.9]])
    S1 = np.array([[0.6, 0.4], [0.5, 0.8]])
    assert np.allclose(ft.max_min(R1, S1), [[0.5, 0.4], [0.5, 0.8]])
    assert np.allclose(ft.max_min_vectorized(R1, S1), [[0.5, 0.4], [0.5, 0.8]])

    mg = ft.much_greater_relation([3, 4], [3, 5, 7])
    assert np.allclose(mg, [[0.0, 0.5, 1.0], [0.0, 0.25, 0.75]])
    print("[PASS] Team 5: relations")


def test_rules_inference():
    a = np.array([0.2, 0.8])
    b = np.array([0.5, 0.6])

    assert np.allclose(ft.fuzzy_not(a), [0.8, 0.2])
    assert np.allclose(ft.fuzzy_and(a, b), [0.2, 0.6])
    assert np.allclose(ft.fuzzy_or(a, b), [0.5, 0.8])
    assert np.allclose(ft.fuzzy_implication(a, b), [0.8, 0.6])
    assert np.allclose(ft.fuzzy_equality(a, b), [0.7, 0.8])

    assert np.allclose(ft.mamdani(a, b), [0.2, 0.6])
    assert np.allclose(ft.larsen(a, b), [0.1, 0.48])
    assert np.allclose(ft.bounded_product(a, b), [0.0, 0.4])
    assert np.allclose(ft.drastic_product([1.0, 0.5, 0.3], [0.4, 1.0, 0.7]), [0.4, 0.5, 0.0])

    assert np.allclose(ft.zadeh_arithmetic(a, b), [1.0, 0.8])
    assert np.allclose(ft.zadeh_maxmin(a, b), [0.8, 0.6])
    assert np.allclose(ft.boolean_fuzzy(a, b), [0.8, 0.6])
    assert np.allclose(ft.goguen([0.2, 0.8, 0.0], [0.5, 0.4, 0.0]), [1.0, 0.5, 1.0])

    R = ft.rule_relation([0.2, 0.8], [0.5, 1.0], ft.mamdani)
    assert np.allclose(R, [[0.2, 0.2], [0.5, 0.8]])
    assert np.allclose(ft.gmp([0.6, 0.9], R), [0.5, 0.8])
    assert np.allclose(ft.gmt([0.4, 0.7], R), [0.2, 0.7])
    print("[PASS] Team 6: rules_inference")


if __name__ == "__main__":
    test_membership()
    test_logic_relations()
    test_set_properties()
    test_operations()
    test_relations()
    test_rules_inference()
    print("\nAll tests passed!")