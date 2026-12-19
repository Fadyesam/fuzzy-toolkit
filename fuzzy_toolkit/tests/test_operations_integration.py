"""Check Team 4 operations and their use with the other package modules."""

import unittest

import numpy as np

import fuzzy_toolkit as ft


BINARY_OPERATIONS = (
    ft.fuzzy_union_max,
    ft.fuzzy_intersection_min,
    ft.fuzzy_algebraic_product,
    ft.fuzzy_algebraic_sum,
    ft.fuzzy_bounded_sum,
    ft.fuzzy_bounded_difference,
)


class OperationsIntegrationTests(unittest.TestCase):
    def test_operators_against_known_values(self):
        a = np.array([0.0, 0.2, 0.7, 1.0])
        b = np.array([1.0, 0.6, 0.4, 0.0])
        cases = (
            (ft.fuzzy_complement(a), [1.0, 0.8, 0.3, 0.0]),
            (ft.fuzzy_union_max(a, b), [1.0, 0.6, 0.7, 1.0]),
            (ft.fuzzy_intersection_min(a, b), [0.0, 0.2, 0.4, 0.0]),
            (ft.fuzzy_algebraic_product(a, b), [0.0, 0.12, 0.28, 0.0]),
            (ft.fuzzy_algebraic_sum(a, b), [1.0, 0.68, 0.82, 1.0]),
            (ft.fuzzy_bounded_sum(a, b), [1.0, 0.8, 1.0, 1.0]),
            (ft.fuzzy_bounded_difference(a, b), [0.0, 0.0, 0.3, 1.0]),
        )
        for actual, expected in cases:
            np.testing.assert_allclose(actual, expected, atol=1e-15)

    def test_invalid_values_in_every_operator(self):
        for value in (np.nan, np.inf, -np.inf, -0.001, 1.001, 0.5 + 1j):
            invalid = np.array([0.5, value])
            valid = np.array([0.3, 0.7])
            with self.subTest(value=value, operation="complement"):
                with self.assertRaises(ValueError):
                    ft.fuzzy_complement(invalid)
            for operation in BINARY_OPERATIONS:
                for args in ((invalid, valid), (valid, invalid)):
                    with self.subTest(value=value, operation=operation.__name__, args=args):
                        with self.assertRaises(ValueError):
                            operation(*args)

    def test_shapes_and_empty_arrays(self):
        for operation in BINARY_OPERATIONS:
            with self.subTest(operation=operation.__name__):
                for a, b in (([0.2], [0.2, 0.4]), (np.zeros((2, 1)), np.zeros((1, 2)))):
                    with self.assertRaises(ValueError):
                        operation(a, b)
                self.assertEqual(operation([], []).shape, (0,))
        self.assertEqual(ft.fuzzy_complement([]).shape, (0,))

    def test_invalid_object_arrays(self):
        for value in (complex(0.5, 1), np.complex128(0.5 + 1j), "invalid"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ft.fuzzy_complement(np.array([value], dtype=object))

    def test_scalar_inputs_return_arrays(self):
        results = [ft.fuzzy_complement(0.25)]
        results.extend(operation(0.25, 0.75) for operation in BINARY_OPERATIONS)
        for result in results:
            self.assertIsInstance(result, np.ndarray)
            self.assertEqual(result.shape, ())

    def test_complement_and_de_morgan_laws(self):
        a = np.array([0.0, 0.2, 0.7, 1.0])
        b = np.array([0.8, 0.6, 0.4, 0.0])
        np.testing.assert_allclose(ft.fuzzy_complement(ft.fuzzy_complement(a)), a)
        np.testing.assert_allclose(
            ft.fuzzy_complement(ft.fuzzy_union_max(a, b)),
            ft.fuzzy_intersection_min(ft.fuzzy_complement(a), ft.fuzzy_complement(b)),
        )
        np.testing.assert_allclose(
            ft.fuzzy_complement(ft.fuzzy_intersection_min(a, b)),
            ft.fuzzy_union_max(ft.fuzzy_complement(a), ft.fuzzy_complement(b)),
        )

    def test_membership_to_properties_relations_and_inference(self):
        x = np.arange(5, dtype=float)
        a = ft.trimf(x, 0, 2, 4)
        b = ft.trapmf(x, 0, 1, 3, 4)
        union = ft.fuzzy_union_max(a, b)
        intersection = ft.fuzzy_intersection_min(a, b)
        np.testing.assert_allclose(union, [0, 1, 1, 1, 0])
        np.testing.assert_allclose(intersection, [0, 0.5, 1, 0.5, 0])
        np.testing.assert_array_equal(ft.support(union, x), [1, 2, 3])
        np.testing.assert_array_equal(ft.alpha_cut(intersection, x, 0.5), [1, 2, 3])
        np.testing.assert_array_equal(ft.strong_alpha_cut(intersection, x, 0.5), [2])
        self.assertAlmostEqual(ft.cardinality(union), 3.0)

        expected = np.array([
            [0, 0, 0, 0, 0],
            [0, 0.5, 0.5, 0.5, 0],
            [0, 1, 1, 1, 0],
            [0, 0.5, 0.5, 0.5, 0],
            [0, 0, 0, 0, 0],
        ])
        relation = ft.build_relation(intersection, union, np.minimum)
        np.testing.assert_allclose(relation, expected)
        np.testing.assert_allclose(ft.rule_relation(intersection, union, ft.mamdani), expected)
        fact = ft.fuzzy_complement([1, 1, 0, 1, 1])
        np.testing.assert_allclose(ft.gmp(fact, relation), [0, 1, 1, 1, 0])
        np.testing.assert_allclose(ft.gmt(fact, relation), [0, 0.5, 1, 0.5, 0])
        composed = ft.max_min_vectorized(relation, relation.T)
        np.testing.assert_allclose(composed, ft.max_min_composition(relation, relation.T))
        np.testing.assert_allclose(composed, [
            [0, 0, 0, 0, 0],
            [0, 0.5, 0.5, 0.5, 0],
            [0, 0.5, 1, 0.5, 0],
            [0, 0.5, 0.5, 0.5, 0],
            [0, 0, 0, 0, 0],
        ])


if __name__ == "__main__":
    unittest.main()
