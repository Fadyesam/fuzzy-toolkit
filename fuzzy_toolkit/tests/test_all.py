"""Comprehensive unit and integration test suite for fuzzy_toolkit.

Covers all 6 team modules:
- Normal cases and mathematical accuracy (including Section 6 lecture tables)
- Edge cases (scalars returning np.ndarray, degenerate shapes, empty/single
  elements, broadcasting, plateaus, missing reflected universe elements)
- Invalid input handling (NaN, inf, out-of-range values, non-binary crisp
  inputs, dimension/shape mismatches, non-callable functions)
- End-to-end integration pipelines across all modules

Run from the repository root:
    python -m fuzzy_toolkit.tests.test_all
"""

import unittest
import numpy as np

import fuzzy_toolkit as ft
from fuzzy_toolkit import (
    membership,
    logic_relations,
    set_properties,
    operations,
    relations,
    rules_inference,
)


class TestTeam1Membership(unittest.TestCase):
    """Tests for Team 1: membership.py."""

    def test_trimf_normal_and_degenerate(self):
        x = np.array([0.0, 2.5, 5.0, 7.5, 10.0])
        y = membership.trimf(x, 0, 5, 10)
        self.assertIsInstance(y, np.ndarray)
        np.testing.assert_allclose(y, [0.0, 0.5, 1.0, 0.5, 0.0])

        # Degenerate left/right shoulders (a == b or b == c)
        np.testing.assert_allclose(membership.trimf(x, 0, 0, 10), [1.0, 0.75, 0.5, 0.25, 0.0])
        np.testing.assert_allclose(membership.trimf(x, 0, 10, 10), [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_trapmf_normal_and_degenerate(self):
        x = np.array([0.0, 1.0, 2.0, 4.0, 5.0, 6.0])
        y = membership.trapmf(x, 0, 2, 4, 6)
        self.assertIsInstance(y, np.ndarray)
        np.testing.assert_allclose(y, [0.0, 0.5, 1.0, 1.0, 0.5, 0.0])

        # Degenerate trapezoid (a == b, c == d) -> crisp rectangle
        np.testing.assert_allclose(membership.trapmf(x, 2, 2, 4, 4), [0.0, 0.0, 1.0, 1.0, 0.0, 0.0])

    def test_gaussmf_normal(self):
        x = np.array([3.0, 5.0, 7.0])
        y = membership.gaussmf(x, 5.0, 2.0)
        self.assertIsInstance(y, np.ndarray)
        expected = np.exp(-((x - 5.0) ** 2) / (2.0 * 2.0 ** 2))
        np.testing.assert_allclose(y, expected)
        self.assertAlmostEqual(y[1], 1.0)

    def test_scalar_inputs_return_ndarray(self):
        t = membership.trimf(5, 0, 5, 10)
        tr = membership.trapmf(3, 0, 2, 4, 6)
        g = membership.gaussmf(5, 5, 2)
        for res in (t, tr, g):
            self.assertIsInstance(res, np.ndarray)
            self.assertEqual(res.shape, ())
            self.assertAlmostEqual(float(res), 1.0)

    def test_membership_degree(self):
        self.assertAlmostEqual(membership.membership_degree(5.0, "trimf", (0, 5, 10)), 1.0)
        self.assertAlmostEqual(membership.membership_degree(1.0, "trapmf", (0, 2, 4, 6)), 0.5)
        self.assertAlmostEqual(membership.membership_degree(5.0, "gaussmf", (5, 2)), 1.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            membership.trimf([1, 2], 5, 2, 10)
        with self.assertRaises(ValueError):
            membership.trapmf([1, 2], 0, 5, 3, 10)
        with self.assertRaises(ValueError):
            membership.gaussmf([1, 2], 5, 0)
        with self.assertRaises(ValueError):
            membership.gaussmf([1, 2], 5, -1.5)
        with self.assertRaises(ValueError):
            membership.membership_degree(5, "unknown", (0, 5, 10))
        with self.assertRaises(ValueError):
            membership.membership_degree(5, "trimf", (0, 5))


class TestTeam2LogicRelations(unittest.TestCase):
    """Tests for Team 2: logic_relations.py."""

    def test_crisp_logic_valid_inputs(self):
        p = np.array([0, 0, 1, 1])
        q = np.array([0, 1, 0, 1])
        np.testing.assert_array_equal(logic_relations.crisp_and(p, q), [0, 0, 0, 1])
        np.testing.assert_array_equal(logic_relations.crisp_or(p, q), [0, 1, 1, 1])
        np.testing.assert_array_equal(logic_relations.crisp_not(p), [1, 1, 0, 0])

        # Booleans and scalars return ndarray
        res = logic_relations.crisp_and(True, False)
        self.assertIsInstance(res, np.ndarray)
        self.assertEqual(int(res), 0)

    def test_crisp_logic_rejects_invalid_inputs(self):
        for bad in (2, -1, 0.5, [0, 2], [0.0, 0.5], [0, np.nan], "a"):
            with self.assertRaises(ValueError):
                logic_relations.crisp_and(bad, 1)
            with self.assertRaises(ValueError):
                logic_relations.crisp_or(1, bad)
            with self.assertRaises(ValueError):
                logic_relations.crisp_not(bad)

    def test_relation_matrix_and_composition(self):
        X = np.array([1, 2, 3])
        Y = np.array([1, 2, 3])
        R = logic_relations.relation_matrix(X, Y, lambda x, y: 1.0 if x <= y else 0.0)
        expected_R = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(R, expected_R)

        A = np.array([[0.5, 0.1], [0.2, 0.9]])
        B = np.array([[0.6, 0.4], [0.5, 0.8]])
        np.testing.assert_allclose(
            logic_relations.max_min_composition(A, B),
            [[0.5, 0.4], [0.5, 0.8]],
        )

    def test_composition_invalid_shapes(self):
        with self.assertRaises(ValueError):
            logic_relations.max_min_composition(np.ones((2, 3)), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            logic_relations.max_min_composition(np.ones(3), np.ones((3, 2)))


class TestTeam3SetProperties(unittest.TestCase):
    """Tests for Team 3: set_properties.py."""

    def test_support_core_alpha_cuts_and_bandwidth(self):
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        mu = np.array([0.0, 0.5, 1.0, 0.5, 0.0])

        np.testing.assert_allclose(set_properties.support(mu, x), [1.0, 2.0, 3.0])
        np.testing.assert_allclose(set_properties.core(mu, x), [2.0])
        np.testing.assert_allclose(set_properties.alpha_cut(mu, x, 0.5), [1.0, 2.0, 3.0])
        np.testing.assert_allclose(set_properties.strong_alpha_cut(mu, x, 0.5), [2.0])
        self.assertAlmostEqual(set_properties.cardinality(mu), 2.0)
        self.assertAlmostEqual(set_properties.relative_cardinality(mu), 0.4)
        self.assertAlmostEqual(set_properties.bandwidth(mu, x), 2.0)

    def test_is_convex_cases(self):
        self.assertTrue(set_properties.is_convex(np.array([0.0, 0.5, 1.0, 0.5, 0.0])))
        self.assertTrue(set_properties.is_convex(np.array([0.0, 1.0, 1.0, 0.3])))  # plateau
        self.assertTrue(set_properties.is_convex(np.array([0.5, 0.5, 0.5])))  # constant
        self.assertTrue(set_properties.is_convex(np.array([0.7])))  # single element
        self.assertTrue(set_properties.is_convex(np.array([])))  # empty
        self.assertFalse(set_properties.is_convex(np.array([0.2, 0.9, 0.3, 0.8, 0.1])))  # bimodal

    def test_is_symmetric_cases(self):
        # Without x
        self.assertTrue(set_properties.is_symmetric(np.array([0.1, 0.5, 1.0, 0.5, 0.1])))
        self.assertFalse(set_properties.is_symmetric(np.array([0.1, 0.5, 1.0, 0.2, 0.1])))

        # With symmetric universe x
        x_sym = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        mu_sym = np.array([0.0, 0.5, 1.0, 0.5, 0.0])
        self.assertTrue(set_properties.is_symmetric(mu_sym, x_sym))

        # Missing reflected element in x -> must return False
        x_missing = np.array([0.0, 1.0, 2.0, 4.0])
        mu_missing = np.array([0.0, 0.5, 1.0, 0.0])
        self.assertFalse(set_properties.is_symmetric(mu_missing, x_missing))

        # Edge cases
        self.assertTrue(set_properties.is_symmetric(np.array([0.5]), np.array([1.0])))
        self.assertTrue(set_properties.is_symmetric(np.array([]), np.array([])))

    def test_invalid_inputs(self):
        x = np.array([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            set_properties.support(np.array([0.5, np.nan, 0.2]), x)
        with self.assertRaises(ValueError):
            set_properties.cardinality(np.array([0.5, 1.2]))
        with self.assertRaises(ValueError):
            set_properties.alpha_cut(np.array([0.2, 0.5, 0.8]), x, 1.5)
        with self.assertRaises(ValueError):
            set_properties.support(np.array([0.2, 0.5]), x)


class TestTeam4Operations(unittest.TestCase):
    """Tests for Team 4: operations.py."""

    def test_all_operations_accuracy(self):
        mu1 = np.array([0.0, 0.4, 0.8, 1.0])
        mu2 = np.array([0.2, 0.6, 0.5, 0.3])

        np.testing.assert_allclose(operations.fuzzy_complement(mu1), [1.0, 0.6, 0.2, 0.0])
        np.testing.assert_allclose(operations.fuzzy_union_max(mu1, mu2), [0.2, 0.6, 0.8, 1.0])
        np.testing.assert_allclose(operations.fuzzy_intersection_min(mu1, mu2), [0.0, 0.4, 0.5, 0.3])
        np.testing.assert_allclose(operations.fuzzy_algebraic_product(mu1, mu2), [0.0, 0.24, 0.40, 0.30])
        np.testing.assert_allclose(operations.fuzzy_algebraic_sum(mu1, mu2), [0.2, 0.76, 0.90, 1.0])
        np.testing.assert_allclose(operations.fuzzy_bounded_sum(mu1, mu2), [0.2, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(operations.fuzzy_bounded_difference(mu1, mu2), [0.0, 0.0, 0.3, 0.7])

    def test_rejects_nan_inf_out_of_range_and_mismatch(self):
        valid = np.array([0.2, 0.8])
        for bad in (
            np.array([0.2, np.nan]),
            np.array([0.2, np.inf]),
            np.array([0.2, -np.inf]),
            np.array([-0.1, 0.5]),
            np.array([0.5, 1.1]),
            np.array([0.5 + 1j, 0.2]),
        ):
            with self.assertRaises(ValueError):
                operations.fuzzy_complement(bad)
            with self.assertRaises(ValueError):
                operations.fuzzy_union_max(valid, bad)

        with self.assertRaises(ValueError):
            operations.fuzzy_intersection_min(np.array([0.2, 0.5]), np.array([0.2, 0.5, 0.8]))


class TestTeam5Relations(unittest.TestCase):
    """Tests for Team 5: relations.py."""

    def test_build_relation_and_much_greater(self):
        muA = np.array([0.2, 0.7, 0.4])
        muB = np.array([0.5, 0.6])
        R = relations.build_relation(muA, muB, np.minimum)
        np.testing.assert_allclose(R, [[0.2, 0.2], [0.5, 0.6], [0.4, 0.4]])

        M = relations.much_greater_relation(np.array([3, 4]), np.array([3, 5, 7]))
        np.testing.assert_allclose(M, [[0.0, 0.5, 1.0], [0.0, 0.25, 0.75]])

    def test_max_min_loop_matches_vectorized(self):
        R = np.array([[0.5, 0.1], [0.2, 0.9]])
        S = np.array([[0.6, 0.4], [0.5, 0.8]])
        expected = np.array([[0.5, 0.4], [0.5, 0.8]])
        np.testing.assert_allclose(relations.max_min(R, S), expected)
        np.testing.assert_allclose(relations.max_min_vectorized(R, S), expected)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            relations.max_min(np.array([0.2, 0.5]), np.ones((2, 2)))  # 1-D R
        with self.assertRaises(ValueError):
            relations.max_min_vectorized(np.ones((2, 3)), np.ones((2, 2)))  # shape mismatch
        with self.assertRaises(ValueError):
            relations.max_min(np.array([[0.5, np.nan]]), np.array([[0.5], [0.5]]))
        with self.assertRaises(ValueError):
            relations.build_relation(np.array([0.2, 1.5]), np.array([0.5]), np.minimum)
        with self.assertRaises(TypeError):
            relations.build_relation(np.array([0.2, 0.5]), np.array([0.5]), "not_callable")
        with self.assertRaises(ValueError):
            relations.much_greater_relation(np.array([1.0, np.inf]), np.array([2.0]))


class TestTeam6RulesInference(unittest.TestCase):
    """Tests for Team 6: rules_inference.py."""

    def test_connectives_tnorms_and_implications(self):
        a = np.array([0.0, 0.4, 0.8, 1.0])
        b = np.array([0.2, 0.6, 0.5, 1.0])

        np.testing.assert_allclose(rules_inference.fuzzy_not(a), [1.0, 0.6, 0.2, 0.0])
        np.testing.assert_allclose(rules_inference.fuzzy_and(a, b), [0.0, 0.4, 0.5, 1.0])
        np.testing.assert_allclose(rules_inference.fuzzy_or(a, b), [0.2, 0.6, 0.8, 1.0])
        np.testing.assert_allclose(rules_inference.fuzzy_implication(a, b), [1.0, 0.6, 0.5, 1.0])
        np.testing.assert_allclose(rules_inference.fuzzy_equality(a, b), [0.8, 0.8, 0.7, 1.0])

        np.testing.assert_allclose(rules_inference.mamdani(a, b), [0.0, 0.4, 0.5, 1.0])
        np.testing.assert_allclose(rules_inference.larsen(a, b), [0.0, 0.24, 0.4, 1.0])
        np.testing.assert_allclose(rules_inference.bounded_product(a, b), [0.0, 0.0, 0.3, 1.0])
        np.testing.assert_allclose(rules_inference.drastic_product(a, b), [0.0, 0.0, 0.0, 1.0])

        np.testing.assert_allclose(rules_inference.zadeh_arithmetic(a, b), [1.0, 1.0, 0.7, 1.0])
        np.testing.assert_allclose(rules_inference.boolean_fuzzy(a, b), [1.0, 0.6, 0.5, 1.0])
        np.testing.assert_allclose(rules_inference.goguen(a, b), [1.0, 1.0, 0.625, 1.0])

    def test_section6_lecture_verification(self):
        muA = np.array([0.0, 0.8, 0.6, 1.0])
        muB = np.array([0.2, 1.0, 0.8, 0.0])

        R = rules_inference.rule_relation(muA, muB, rules_inference.zadeh_maxmin)
        expected_R = np.array([
            [1.0, 1.0, 1.0, 1.0],
            [0.2, 0.8, 0.8, 0.2],
            [0.4, 0.6, 0.6, 0.4],
            [0.2, 1.0, 0.8, 0.0],
        ])
        np.testing.assert_allclose(R, expected_R)

        A_prime = np.array([0.0, 0.9, 0.7, 0.2])
        B_prime = rules_inference.gmp(A_prime, R)
        np.testing.assert_allclose(B_prime, [0.4, 0.8, 0.8, 0.4])

        # Generalized Modus Tollens
        B_not = np.array([0.8, 0.0, 0.2, 1.0])
        A_inferred = rules_inference.gmt(B_not, R)
        self.assertEqual(A_inferred.shape, (4,))
        self.assertTrue(np.all((A_inferred >= 0.0) & (A_inferred <= 1.0)))

    def test_broadcasting_and_invalid_inputs(self):
        # Broadcasting scalar with array and (2, 1) with (1, 3)
        res = rules_inference.larsen(0.5, np.array([0.2, 0.8]))
        np.testing.assert_allclose(res, [0.1, 0.4])
        grid = rules_inference.mamdani(np.array([[0.2], [0.8]]), np.array([[0.3, 0.5, 0.9]]))
        self.assertEqual(grid.shape, (2, 3))

        # Invalid values and incompatible shapes
        for bad in (np.nan, np.inf, -0.1, 1.2, [], "bad"):
            with self.assertRaises(ValueError):
                rules_inference.fuzzy_not(bad)
        with self.assertRaises(ValueError):
            rules_inference.mamdani(np.array([0.2, 0.5]), np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            rules_inference.gmp(np.array([0.2, 0.5]), np.ones((3, 3)))
        with self.assertRaises(ValueError):
            rules_inference.gmt(np.array([0.2, 0.5]), np.ones((3, 3)))


class TestEndToEndIntegration(unittest.TestCase):
    """End-to-end integration tests across all 6 modules via top-level package."""

    def test_full_pipeline_all_six_modules(self):
        # Team 1: Build membership functions on a universe
        x = np.linspace(0.0, 10.0, 11)
        mu_a = ft.trimf(x, 0.0, 5.0, 10.0)
        mu_b = ft.trapmf(x, 2.0, 4.0, 6.0, 8.0)

        # Team 3: Verify properties of generated fuzzy sets
        self.assertTrue(ft.is_convex(mu_a))
        self.assertTrue(ft.is_symmetric(mu_a, x))
        self.assertAlmostEqual(ft.bandwidth(mu_b, x), 4.0)

        # Team 4: Combine fuzzy sets
        mu_union = ft.fuzzy_union_max(mu_a, mu_b)
        mu_comp = ft.fuzzy_complement(mu_a)
        self.assertEqual(mu_union.shape, x.shape)
        self.assertAlmostEqual(float(mu_comp[5]), 0.0)

        # Team 5 & Team 2: Build relation and verify both max-min implementations agree
        R_ab = ft.build_relation(mu_a[:4], mu_b[:3], np.minimum)
        S_bc = ft.build_relation(mu_b[:3], mu_union[:4], np.minimum)
        comp_t5 = ft.max_min_vectorized(R_ab, S_bc)
        comp_t2 = ft.max_min_composition(R_ab, S_bc)
        np.testing.assert_allclose(comp_t5, comp_t2)

        # Team 6: Build rule relation and run GMP inference
        R_rule = ft.rule_relation(mu_a[:4], mu_b[:4], ft.mamdani)
        conclusion = ft.gmp(mu_union[:4], R_rule)
        self.assertEqual(conclusion.shape, (4,))
        self.assertTrue(np.all((conclusion >= 0.0) & (conclusion <= 1.0)))


if __name__ == "__main__":
    unittest.main(verbosity=2)