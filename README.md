# fuzzy_toolkit

A collaborative Python fuzzy-logic library built by AI425 Soft Computing students (Artificial Intelligence Department, Sohag University).

Covers membership functions, fuzzy set operations, fuzzy relations, fuzzy rules, and fuzzy inference — built section by section by the student teams, and used as the reference library for the course's practical exam.

---

## Requirements & Setup

- Python 3.8+
- `numpy`

```bash
pip install numpy
```

---

## Project Structure

```text
fuzzy_toolkit/
├── __init__.py            (Integration Lead — Unified package exports)
├── membership.py          (Team 1 — Section 1: Membership Functions)
├── logic_relations.py     (Team 2 — Section 2: Logic & Relations)
├── set_properties.py      (Team 3 — Section 3: Fuzzy Set Properties)
├── operations.py          (Team 4 — Section 4: Fuzzy Set Operations)
├── relations.py           (Team 5 — Section 5: Fuzzy Relations)
├── rules_inference.py     (Team 6 — Section 6: Rules & Inference)
└── tests/
    └── test_all.py        (Integration Lead — Integration & Unit Tests)
```

**Golden rule:** every function that takes or returns membership values uses `numpy.ndarray`, never a plain Python `list`, so all modules interoperate cleanly.

---

## Team Assignment

| Team | Module | Members |
|---|---|---|
| Team 1 | `membership.py` | Amnia Emad Hassan Abdelaziz |
| Team 2 | `logic_relations.py` | Ali Mahmoud Seddik Ahmed, Fady Melad Zarif Awad |
| Team 3 | `set_properties.py` | Mohamed Raafat Mohamedein Mohamed |
| Team 4 | `operations.py` | Mohamed Ali Nasary Hassan, Mohamed Mahmoud Abdelmonem Mohamed |
| Team 5 | `relations.py` | Moaz Farag Abdelhamid Ali |
| Team 6 | `rules_inference.py` | Mahmoud Ibrahim Mohamed Elbadry, Mariam Mostafa Ahmed Abdelaziz |
| Integration Lead | `__init__.py`, `tests/`, merges, `README.md` | Mohamed Mohy Ibrahim Mohamed |

---

## Implemented Functions per Module

### `membership.py` (Team 1)
| Function | Description |
|---|---|
| `trimf(x, a, b, c)` | Triangular membership function |
| `trapmf(x, a, b, c, d)` | Trapezoidal membership function |
| `gaussmf(x, mean, sigma)` | Gaussian membership function |
| `membership_degree(x_value, mf_type, params)` | Membership grade for one point |

### `logic_relations.py` (Team 2)
| Function | Description |
|---|---|
| `crisp_and(p, q)` / `crisp_or(p, q)` / `crisp_not(p)` | Classical logic operators |
| `relation_matrix(X, Y, relation_func)` | Builds a relation matrix from a function |
| `max_min_composition(R, S)` | Max-min composition of two relations |

### `set_properties.py` (Team 3)
| Function | Description |
|---|---|
| `support(mu, x)` / `core(mu, x)` | Support and core points |
| `alpha_cut(mu, x, alpha)` / `strong_alpha_cut(mu, x, alpha)` | Alpha-cuts |
| `cardinality(mu)` / `relative_cardinality(mu)` | Fuzzy cardinality |
| `is_convex(mu)` / `is_symmetric(mu)` / `bandwidth(mu, x)` | Shape properties |

### `operations.py` (Team 4)
| Function | Description |
|---|---|
| `fuzzy_complement(mu)` | Complement (1-μ) |
| `fuzzy_union_max(mu1, mu2)` / `fuzzy_intersection_min(mu1, mu2)` | Union and intersection |
| `fuzzy_algebraic_product(mu1, mu2)` / `fuzzy_algebraic_sum(mu1, mu2)` | Algebraic operators |
| `fuzzy_bounded_sum(mu1, mu2)` / `fuzzy_bounded_difference(mu1, mu2)` | Bounded operators |

Team 4 operations accept real, finite membership values in `[0, 1]` and return
NumPy arrays. Binary operations require inputs of the same shape. NaN, infinity,
complex values, and values outside the range raise `ValueError`.

```python
from fuzzy_toolkit import fuzzy_union_max

union = fuzzy_union_max([0.2, 0.8], [0.5, 0.6])
print(union)  # [0.5 0.8]
```

### `relations.py` (Team 5)
| Function | Description |
|---|---|
| `build_relation(muA, muB, tnorm_func)` | Builds a relation matrix from two membership vectors |
| `max_min(R, S)` / `max_min_vectorized(R, S)` | Relation composition |
| `much_greater_relation(X, Y)` | Worked example: "y is much greater than x" |

### `rules_inference.py` (Team 6)
| Function | Description |
|---|---|
| `fuzzy_not` / `fuzzy_and` / `fuzzy_or` / `fuzzy_implication` / `fuzzy_equality` | Fuzzy connectives |
| `mamdani` / `larsen` / `bounded_product` / `drastic_product` | T-norms (coupled interpretation) |
| `zadeh_arithmetic` / `zadeh_maxmin` / `boolean_fuzzy` / `goguen` | Implication functions (entailment interpretation) |
| `rule_relation(muA, muB, func)` | Builds R from any of the functions above |
| `gmp(muA_prime, R)` / `gmt(muB_prime, R)` | Fuzzy inference (Generalized Modus Ponens / Tollens) |

---

## Example Usage & Expected Output

All functions can be imported directly from `fuzzy_toolkit` or from their respective submodules.

### End-to-End Quick Example
```python
import numpy as np
import fuzzy_toolkit as ft

x = np.linspace(0, 10, 11)
mu_a = ft.trimf(x, 0, 5, 10)
mu_b = ft.gaussmf(x, 6, 2)

print("Support:", ft.support(mu_a, x))
print("Union:", ft.fuzzy_union_max(mu_a, mu_b))
```

### Section 6 Lecture Verification
```python
import numpy as np
from fuzzy_toolkit import rules_inference as ri

# Zadeh max-min rule relation, R = (A x B) U (Abar x Y)
muA = np.array([0.0, 0.8, 0.6, 1.0])
muB = np.array([0.2, 1.0, 0.8, 0.0])

R = ri.rule_relation(muA, muB, ri.zadeh_maxmin)
print(R)
```

Expected output:
```text
[[1.  1.  1.  1. ]
 [0.2 0.8 0.8 0.2]
 [0.4 0.6 0.6 0.4]
 [0.2 1.  0.8 0. ]]
```

```python
# Generalized Modus Ponens: new fact A' -> conclusion B'
A_prime = np.array([0.0, 0.9, 0.7, 0.2])
B_prime = ri.gmp(A_prime, R)
print(B_prime)
```

Expected output:
```text
[0.4 0.8 0.8 0.4]
```

---

## Running Tests

From the repository root directory, run:

```bash
python -m fuzzy_toolkit.tests.test_all
```

To also run the operation and cross-module integration tests, install pytest and
run the full test suite from the repository root.

```bash
python -m pip install pytest
python -m pytest -q
```

---

## License

This repository is public for teaching purposes (AI425 — Soft Computing, Sohag University). Feel free to read and learn from it; please don't submit it as your own coursework elsewhere.
