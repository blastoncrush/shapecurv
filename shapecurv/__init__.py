"""
shapecurv : courbure d'espaces de formes à partir d'une seule énergie W(y, ỹ) ≈ dist².

    energy.py    AutodiffEnergy (W quelconque), ElementEnergy (densités sur un maillage)
    space.py     ShapeSpace : énergie + carte (coordonnées fixées, invariances)
    calculus.py  DiscreteCalculus : points milieux, transport, dérivées covariantes,
                 tenseur de courbure, courbure sectionnelle (méthode du papier)
    exact.py     ExactCurvature : référence par différentiation automatique
    shapes/      exemples : Kendall (kendall.py), coques discrètes (shells.py)
"""
from .calculus import DiscreteCalculus, NewtonFailure  # noqa: F401
from .energy import AutodiffEnergy, ElementEnergy  # noqa: F401
from .exact import ExactCurvature  # noqa: F401
from .space import ShapeSpace, gauge_dofs  # noqa: F401
