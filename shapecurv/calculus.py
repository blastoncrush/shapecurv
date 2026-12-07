"""
Calcul géodésique discret et courbure à partir de W seule.

  point milieu discret       c minimise W[a, c] + W[c, b]
                             <=> W,2[a, c] + W,1[c, b] = 0
  transport inverse (3.13)   un barreau de l'échelle de Schild :
                             c = milieu(y, y + τ(v + w)), puis z tel que
                             c = milieu(z, y + τv) ; renvoie z - y ≈ τ P⁻¹w
  quotient covariant         décentré (3.12) : [P⁻¹(τ Z(y+τv)) - τ Z(y)] / τ²
                             centré   (4.1)  : [P⁻¹(τ Z(y+τv)) + P⁻¹(-τ Z(y-τv))] / 2τ²
  tenseur de courbure (5.2)  R(v,w)z = ∇_v ∇_w z - ∇_w ∇_v z par quotients
                             emboîtés, pas intérieur σ = τ^β
  courbure sectionnelle (5.8) κ(v,w) = g(v, R(v,w)w) / (g(v,v)g(w,w) - g(v,w)²)

Ordres (Théorème 5.1) : 1 en décentré (β ≥ 2), 2 en centré (β ≥ 3/2).
En pratique, centré avec β = 3/2 et τ ≈ 5e-3 à 1e-2.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class NewtonFailure(RuntimeError):
    """Newton n'a pas convergé (τ trop grand pour cette énergie ?)."""


@dataclass
class NewtonStats:
    calls: int = 0        # nombre de résolutions
    iterations: int = 0   # nombre total d'itérations


class DiscreteCalculus:
    """Opérateurs discrets sur un ShapeSpace.

    tol : tolérance relative sur le pas de Newton ; maxit : itérations max ;
    fail_residual : résidu au-delà duquel une résolution est déclarée en échec.
    """

    def __init__(self, space, tol=1e-14, maxit=30, fail_residual=1e-6):
        self.space = space
        self.E = space.energy
        self.tol, self.maxit, self.fail_residual = tol, maxit, fail_residual
        self.stats = NewtonStats()

    # ------------------------------------------------------------ Newton
    def _newton(self, x0, residual, jacobian):
        """Résout residual(x) = 0 sur les coordonnées libres (les autres restent
        celles de x0), avec rebroussement : on divise le pas par 2 tant qu'il
        produit un état invalide (triangle retourné -> nan) ou augmente le résidu."""
        x = np.array(x0, dtype=float)
        free = self.space.free(len(x))
        norm = lambda r: float(np.linalg.norm(r[free]))
        scale = max(1.0, float(np.linalg.norm(x)))
        r = residual(x)
        rn = norm(r)
        for it in range(1, self.maxit + 1):
            J = jacobian(x)
            dx = np.zeros_like(x)
            if sp.issparse(J):
                dx[free] = spla.spsolve(J.tocsr()[free][:, free].tocsc(), -r[free])
            else:
                dx[free] = np.linalg.solve(J[np.ix_(free, free)], -r[free])
            alpha = 1.0
            while True:
                x_new = x + alpha * dx
                r_new = residual(x_new)
                rn_new = norm(r_new)
                if (np.isfinite(rn_new) and rn_new <= max(rn, 1e-300)) or alpha < 1e-4:
                    break
                alpha *= 0.5
            x, r, rn = x_new, r_new, rn_new
            if alpha * np.linalg.norm(dx) <= self.tol * scale or rn == 0.0:
                break
        self.stats.calls += 1
        self.stats.iterations += it
        if not np.isfinite(rn) or rn > self.fail_residual:
            raise NewtonFailure(f"résidu {rn:.3e} après {it} itérations")
        return x

    # ---------------------------------------------- opérateurs de base
    def midpoint(self, a, b):
        """Point milieu discret c de (a, b) : W,2[a, c] + W,1[c, b] = 0.
        Départ : milieu de la corde."""
        E = self.E
        return self._newton(0.5 * (a + b),
                            lambda c: E.grad2(a, c) + E.grad1(c, b),
                            lambda c: E.hess22(a, c) + E.hess11(c, b))

    def extrapolate(self, c, a):
        """z tel que c soit le milieu de (z, a) : W,2[z, c] + W,1[c, a] = 0.
        Jacobien en z : (W,12[z, c])ᵀ. Départ : symétrique 2c - a."""
        E = self.E
        g = E.grad1(c, a)  # ne dépend pas de z
        return self._newton(2.0 * c - a,
                            lambda z: E.grad2(z, c) + g,
                            lambda z: E.hess12(z, c).T)

    def inv_transport(self, y, v, w, tau):
        """Transport inverse (3.13) de τw depuis y + τv vers y, renvoyé comme
        un déplacement en y (≈ τ P⁻¹w). τ < 0 donne la construction arrière."""
        c = self.midpoint(y, y + tau * (v + w))
        return self.extrapolate(c, y + tau * v) - y

    # -------------------------------------------- dérivées covariantes
    def cov(self, Z, y, v, tau, central=True):
        """Quotient covariant de champ Z (fonction y -> vecteur) en y dans la
        direction v : centré (4.1) ou décentré (3.12)."""
        fwd = self.inv_transport(y, v, Z(y + tau * v), tau)
        if central:
            bwd = self.inv_transport(y, v, Z(y - tau * v), -tau)
            return (fwd + bwd) / (2.0 * tau ** 2)
        return (fwd - tau * Z(y)) / tau ** 2

    # ---------------------------------------------------------- courbure
    def riemann(self, y, v, w, z, tau, beta=None, central=True):
        """Tenseur de courbure discret R(v,w)z = ∇_v ∇_w z - ∇_w ∇_v z, z champ
        constant ; quotient extérieur de pas τ, intérieur de pas σ = τ^β."""
        beta = (1.5 if central else 2.0) if beta is None else beta
        sigma = tau ** beta
        const_z = lambda p: z
        inner = lambda d: (lambda p: self.cov(const_z, p, d, sigma, central))  # p -> ∇_d z (p)
        return (self.cov(inner(w), y, v, tau, central)
                - self.cov(inner(v), y, w, tau, central))

    def sectional_curvature(self, y, v, w, tau=5e-3, beta=None, central=True,
                            retries=3):
        """Courbure sectionnelle discrète κ_y(v, w), éq. (5.7)-(5.8).

        v, w sont d'abord remplacés par leurs représentants dans la carte.
        Si Newton échoue (énergie raide, τ trop grand), τ est divisé par 3,
        au plus `retries` fois ; le τ effectivement utilisé est dans self.last_tau."""
        y = np.asarray(y, dtype=float)
        v, w = self.space.project(v), self.space.project(w)
        for attempt in range(retries + 1):
            try:
                Rw = self.riemann(y, v, w, w, tau, beta, central)
                break
            except NewtonFailure as err:
                if attempt == retries:
                    raise
                print(f"  [shapecurv] Newton a échoué ({err}) ; τ {tau:g} -> {tau / 3:g}")
                tau /= 3.0
        self.last_tau = tau
        G = self.space.metric(y)
        g = lambda a, b: a @ (G @ b)
        return float(g(v, Rw) / (g(v, v) * g(w, w) - g(v, w) ** 2))
