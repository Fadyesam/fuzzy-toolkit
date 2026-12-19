"""fuzzy_toolkit: A modular Python library for Soft Computing & Fuzzy Logic."""

# Team 1: Membership Functions
from .membership import (
    trimf,
    trapmf,
    gaussmf,
    membership_degree,
)

# Team 2: Logic & Relations
from .logic_relations import (
    crisp_and,
    crisp_or,
    crisp_not,
    relation_matrix,
    max_min_composition,
)

# Team 3: Fuzzy Set Properties
from .set_properties import (
    support,
    core,
    alpha_cut,
    strong_alpha_cut,
    cardinality,
    relative_cardinality,
    is_convex,
    is_symmetric,
    bandwidth,
)

# Team 4: Fuzzy Set Operations
from .operations import (
    fuzzy_complement,
    fuzzy_union_max,
    fuzzy_intersection_min,
    fuzzy_algebraic_product,
    fuzzy_algebraic_sum,
    fuzzy_bounded_sum,
    fuzzy_bounded_difference,
)

# Team 5: Fuzzy Relations
from .relations import (
    build_relation,
    max_min,
    max_min_vectorized,
    much_greater_relation,
)

# Team 6: Rules & Inference
from .rules_inference import (
    fuzzy_not,
    fuzzy_and,
    fuzzy_or,
    fuzzy_implication,
    fuzzy_equality,
    mamdani,
    larsen,
    bounded_product,
    drastic_product,
    zadeh_arithmetic,
    zadeh_maxmin,
    boolean_fuzzy,
    goguen,
    rule_relation,
    gmp,
    gmt,
)