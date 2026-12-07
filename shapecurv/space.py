"""
Espace de formes = une énergie W + une carte.

Les formes sont des vecteurs y de R^N (localement un ouvert d'un espace affine,
comme dans le papier). Deux situations demandent de fixer des coordonnées :

  * contraintes (`fixed`) : coordonnées bloquées, par exemple un bord encastré ;
  * invariances (`gauge`) : W ne voit pas certains mouvements (mouvements
    rigides d'une coque, similitudes pour Kendall...). La métrique ½W,22 est
    alors dégénérée exactement le long de ces directions. On fixe k coordonnées
    bien choisies (comme les coordonnées de Bookstein pour Kendall) : la
    métrique restreinte aux coordonnées libres est celle de l'espace quotient,
    et la courbure obtenue ne dépend pas de la carte choisie.

Dans les deux cas, toutes les inconnues (points milieux, extrapolations) gardent
les coordonnées fixées de y, et les vecteurs tangents sont remplacés par leur
représentant nul sur ces coordonnées (`project`).
"""
import numpy as np
import scipy.linalg as sla


class ShapeSpace:
    """Espace de formes défini par une énergie et, optionnellement, une carte.

    Paramètres
    ----------
    energy : objet énergie (voir energy.py).
    fixed : indices des coordonnées fixées (bord encastré...).
    gauge : matrice (N, k) dont les colonnes engendrent les directions
        d'invariance au point étudié (ex. shapes.shells.rigid_motions(V)).
        Si `fixed` n'est pas donné, k coordonnées sont choisies automatiquement
        (gauge_dofs).
    """

    def __init__(self, energy, fixed=None, gauge=None):
        self.energy = energy
        self.gauge = None if gauge is None else np.asarray(gauge, dtype=float)
        if fixed is None and self.gauge is not None:
            fixed = gauge_dofs(self.gauge)
        self.fixed = None if fixed is None else np.unique(np.asarray(fixed, dtype=int))

    def free(self, N):
        """Indices des coordonnées libres (les inconnues de Newton)."""
        mask = np.ones(N, dtype=bool)
        if self.fixed is not None:
            mask[self.fixed] = False
        return np.flatnonzero(mask)

    def project(self, v):
        """Représentant du vecteur tangent v nul sur les coordonnées fixées :
        on retire la composante d'invariance qui annule v sur ces coordonnées,
        puis on les met à zéro (exact pour une partie encastrée)."""
        v = np.array(v, dtype=float)
        if self.fixed is None:
            return v
        if self.gauge is not None:
            a = np.linalg.lstsq(self.gauge[self.fixed], v[self.fixed], rcond=None)[0]
            v = v - self.gauge @ a
        v[self.fixed] = 0.0
        return v

    def metric(self, y):
        """Métrique g_y = ½ W,22[y, y] (matrice N x N, dense ou creuse)."""
        y = np.asarray(y, dtype=float)
        return 0.5 * self.energy.hess22(y, y)


def gauge_dofs(gauge):
    """Choisit les k coordonnées à fixer pour supprimer une invariance de
    dimension k : les lignes de `gauge` (N x k) retenues par une QR à pivots
    (le bloc k x k le mieux conditionné)."""
    _, _, piv = sla.qr(np.asarray(gauge, dtype=float).T, pivoting=True, mode="economic")
    return np.sort(piv[: gauge.shape[1]])
