"""
Coques discrètes : maillages triangulés de R³ à connectivité fixe.

Énergie (6.2) du papier, y = maillage de référence, ỹ = maillage déformé :

    W[y, ỹ] = Σ_triangles a_t W_mem(g_t⁻¹ g̃_t)                    (membrane)
            + μ Σ_arêtes intérieures (θ_e - θ̃_e)² l_e² / d_e        (flexion)

  * g_t : matrice de Gram de deux arêtes du triangle (première forme
    fondamentale discrète), a_t son aire, A = g_t⁻¹ g̃_t ;
    W_mem(A) = λ_m/2 tr A + λ/4 det A - (λ_m/2 + λ/4) log det A - λ_m - λ/4
    (nulle, de gradient nul, en A = I ; infinie quand det A -> 0) ;
  * θ_e angle dièdre signé, l_e longueur de l'arête, d_e = (a_t + a_t')/3 ;
  * μ = δ² poids de flexion (épaisseur δ) ; le papier utilise 1e-3 et 1e-2.

Ré-écriture d'après les formules du papier, pas le code GOAST des auteurs : les
constantes de membrane (ici λ_m = λ = 1) peuvent différer des leurs, seules les
tendances sont comparables.

W ne voit pas les mouvements rigides de ỹ : utiliser gauge=rigid_motions(V).
"""
import jax.numpy as jnp
import numpy as np

from ..energy import ElementEnergy
from ..space import ShapeSpace


# ------------------------------------------------------- densités locales
def membrane(X, Xt, lam_m=1.0, lam=1.0):
    """Énergie de membrane d'un triangle ; X, X̃ : (3, 3) sommets."""
    E = jnp.stack([X[1] - X[0], X[2] - X[0]], axis=1)       # arêtes (3 x 2)
    Et = jnp.stack([Xt[1] - Xt[0], Xt[2] - Xt[0]], axis=1)
    G, Gt = E.T @ E, Et.T @ Et                               # matrices de Gram
    detG = G[0, 0] * G[1, 1] - G[0, 1] ** 2
    Ginv = jnp.array([[G[1, 1], -G[0, 1]], [-G[1, 0], G[0, 0]]]) / detG
    trA = jnp.trace(Ginv @ Gt)
    detA = (Gt[0, 0] * Gt[1, 1] - Gt[0, 1] ** 2) / detG
    area = 0.5 * jnp.sqrt(detG)
    return area * (lam_m / 2 * trA + lam / 4 * detA
                   - (lam_m / 2 + lam / 4) * jnp.log(detA) - lam_m - lam / 4)


def dihedral(P):
    """Angle dièdre signé de la charnière P = (x_i, x_j, x_k, x_l), arête (i, j)."""
    xi, xj, xk, xl = P
    e = xj - xi
    n1 = jnp.cross(e, xk - xi)
    n2 = jnp.cross(xi - xj, xl - xj)
    return jnp.arctan2(jnp.dot(jnp.cross(n1, n2), e / jnp.linalg.norm(e)),
                       jnp.dot(n1, n2))


def bending(P, Pt):
    """Énergie de flexion d'une charnière (sans le facteur μ) ; P, P̃ : (4, 3)."""
    xi, xj, xk, xl = P
    a1 = 0.5 * jnp.linalg.norm(jnp.cross(xj - xi, xk - xi))
    a2 = 0.5 * jnp.linalg.norm(jnp.cross(xi - xj, xl - xj))
    return (dihedral(P) - dihedral(Pt)) ** 2 * jnp.sum((xj - xi) ** 2) / ((a1 + a2) / 3)


def shell_energy(F, mu=1e-3, lam_m=1.0, lam=1.0):
    """Énergie de coque (6.2) sur la connectivité F, en ElementEnergy (creuse)."""
    return ElementEnergy([
        (lambda X, Xt: membrane(X, Xt, lam_m, lam), F),
        (lambda P, Pt: mu * bending(P, Pt), hinges(F)),
    ])


def shell_space(V, F, mu=1e-3, fixed=None):
    """ShapeSpace d'une coque : mouvements rigides quotientés, sauf si des
    coordonnées sont fixées (bord encastré : `fixed`)."""
    gauge = rigid_motions(V) if fixed is None else None
    return ShapeSpace(shell_energy(F, mu), fixed=fixed, gauge=gauge)


# ------------------------------------------------------------ maillages
def icosphere(level):
    """Icosphère unité : 12, 42, 162, 642, 2562, 10242 sommets (niveaux 0 à 5)."""
    t = (1.0 + 5 ** 0.5) / 2.0
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(level):  # subdivision 1 -> 4 puis projection sur la sphère
        V, F = list(V), F
        mid, newF = {}, []

        def m(i, j):
            key = (min(i, j), max(i, j))
            if key not in mid:
                mid[key] = len(V)
                V.append(0.5 * (V[i] + V[j]))
            return mid[key]

        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            newF += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        V, F = np.array(V), np.array(newF)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V, F


def hinges(F):
    """Arêtes intérieures (i, j, k, l) : arête (i, j), sommet opposé k dans la
    face (i, j, k), sommet opposé l dans la face (j, i, l)."""
    opp = {}
    for f in F:
        for e in range(3):
            opp[(f[e], f[(e + 1) % 3])] = f[(e + 2) % 3]
    return np.array([(i, j, k, opp[(j, i)]) for (i, j), k in opp.items()
                     if i < j and (j, i) in opp], dtype=int)


def rigid_motions(V):
    """Matrice (3n, 6) des mouvements rigides infinitésimaux en V :
    3 translations et 3 rotations autour du barycentre."""
    n = len(V)
    K = np.zeros((3 * n, 6))
    c = V - V.mean(axis=0)
    for a in range(3):
        K[a::3, a] = 1.0
        K[:, 3 + a] = np.cross(np.eye(3)[a], c).ravel()
    return K
