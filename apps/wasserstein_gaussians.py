"""
Courbure de l'espace de Wasserstein W₂ par la méthode discrète, avec un
solveur de transport optimal pour seul ingrédient.

Cadre. Les formes sont des mesures de probabilité, W = W₂² est exactement le
carré de la distance : le point milieu discret est le vrai milieu géodésique
(interpolation de McCann) et la seule erreur est celle des quotients en τ.

Pourquoi des gaussiennes. Pour des mesures empiriques à N points de même poids,
l'espace est localement R^{Nd} / permutations : il est plat et la méthode
renverrait κ = 0. Les gaussiennes forment une famille géodésiquement convexe de
W₂ (McCann entre deux gaussiennes reste gaussienne) où tout est explicite :
  * solveur : l'application de transport optimal de N(m₁,Σ₁) vers N(m₂,Σ₂) est
    affine, x ↦ m₂ + A(x - m₁), A = Σ₁^{-½} (Σ₁^{½} Σ₂ Σ₁^{½})^{½} Σ₁^{-½} ;
  * point milieu : moyenne (m₁+m₂)/2, covariance ((I+A)/2) Σ₁ ((I+A)/2) ;
  * EXP² (extrapolation) : si c est le milieu de (z, a) et B l'application
    optimale de c vers a, alors z = (2I - B)#c, qui n'est un transport optimal
    que si 2I - B est définie positive. Sinon la géodésique n'est pas
    prolongeable : c'est la difficulté propre à W₂, et elle est détectée.
    En pratique, dans l'échelle de Schild aux grands τ, c'est d'abord le pas en
    ligne droite y + τv qui sort du cône des covariances définies positives ;
    l'échec de l'EXP² seul est montré à part (a plus de 2 fois plus étalée que c).

Références indépendantes de la méthode :
  * en dimension 2, W₂² entre gaussiennes a une forme fermée lisse
        |m - m̃|² + tr Σ + tr Σ̃ - 2 √(tr(ΣΣ̃) + 2 √(det Σ det Σ̃)),
    d'où la courbure exacte par autodiff (shapecurv.ExactCurvature) ;
  * W₂(ℝᵈ) = ℝᵈ (moyennes) × mesures centrées, et la partie centrée est un cône
    euclidien de sommet δ₀ : κ = 0 pour tout plan contenant une translation ou
    une dilatation (autour de la moyenne). Ailleurs, κ ≥ 0 (Alexandrov).

Coordonnées : y = (m_x, m_y, Σ_xx, Σ_xy, Σ_yy) ∈ R⁵.

Usage :  python apps/wasserstein_gaussians.py      (~1 min)
Sortie :  figures/wasserstein_gaussians.png
"""
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from shapecurv import AutodiffEnergy, DiscreteCalculus, ExactCurvature, ShapeSpace
from shapecurv.calculus import NewtonFailure


# ------------------------------------------------------- gaussiennes de R²
def unpack(y):
    """y -> (moyenne, covariance)."""
    return y[:2], np.array([[y[2], y[3]], [y[3], y[4]]])


def pack(m, S):
    return np.array([m[0], m[1], S[0, 0], 0.5 * (S[0, 1] + S[1, 0]), S[1, 1]])


def sqrtm_spd(S):
    lam, U = np.linalg.eigh(S)
    return (U * np.sqrt(lam)) @ U.T


def ot_map(S1, S2):
    """Matrice A de l'application de transport optimal N(·,Σ₁) -> N(·,Σ₂)."""
    R = sqrtm_spd(S1)
    Ri = np.linalg.inv(R)
    return Ri @ sqrtm_spd(R @ S2 @ R) @ Ri


# --------------------------------------------- l'espace et le « solveur »
class TransportFailure(NewtonFailure):
    """Le solveur ne peut pas répondre : EXP² impossible (géodésique non
    prolongeable) ou covariance sortie du cône des matrices définies positives
    (τ trop grand). Hérite de NewtonFailure : DiscreteCalculus sait alors
    réessayer avec τ/3."""


def check_spd(*ys):
    for y in ys:
        if np.linalg.eigvalsh(unpack(y)[1]).min() <= 0:
            raise TransportFailure("covariance non définie positive")


class GaussianW2Space:
    """Espace des gaussiennes de R² muni de la métrique de Wasserstein (Otto).

    Interface minimale attendue par DiscreteCalculus : project, metric (pas
    d'énergie à dériver : les opérations passent par le solveur de transport)."""
    energy = None

    def project(self, v):
        return np.asarray(v, dtype=float)   # pas d'invariance : carte triviale

    def metric(self, y):
        """g(u, u') = u_m·u'_m + tr(L Σ L'), où LΣ + ΣL = Σ̇ : énergie cinétique
        du champ de vitesse affine x ↦ u_m + L(x - m) qui réalise Σ̇."""
        _, S = unpack(y)
        basis = np.eye(5)
        L = [solve_continuous_lyapunov(S, unpack(e)[1]) for e in basis]
        G = np.zeros((5, 5))
        for i in range(5):
            for j in range(5):
                G[i, j] = basis[i, :2] @ basis[j, :2] + np.trace(L[i] @ S @ L[j])
        return G


class WassersteinCalculus(DiscreteCalculus):
    """La méthode du papier, avec le solveur de transport à la place de Newton :
    seuls le point milieu et l'extrapolation changent, le reste (transport de
    Schild, dérivées covariantes, tenseur, courbure) est hérité tel quel."""

    def __init__(self):
        super().__init__(GaussianW2Space())
        self.exp_failures = 0   # nombre d'extrapolations impossibles rencontrées

    def midpoint(self, a, b):
        """Interpolation de McCann à t = 1/2."""
        self.stats.calls += 1
        check_spd(a, b)
        (ma, Sa), (mb, Sb) = unpack(a), unpack(b)
        T = 0.5 * (np.eye(2) + ot_map(Sa, Sb))
        return pack(0.5 * (ma + mb), T @ Sa @ T)

    def extrapolate(self, c, a):
        """z tel que c soit le milieu de (z, a) : z = (2I - B)#c, B = c -> a."""
        self.stats.calls += 1
        check_spd(c, a)
        (mc, Sc), (ma, Sa) = unpack(c), unpack(a)
        T = 2.0 * np.eye(2) - ot_map(Sc, Sa)
        if np.linalg.eigvalsh(T).min() <= 0:
            self.exp_failures += 1
            raise TransportFailure("EXP² impossible : 2I - B non définie positive")
        return pack(2.0 * mc - ma, T @ Sc @ T)


# --------------------------------------------- référence exacte (autodiff)
def W2_closed_form(y, yt):
    """W₂² entre deux gaussiennes de R² (forme fermée lisse, sans racine matricielle)."""
    S = jnp.array([[y[2], y[3]], [y[3], y[4]]])
    St = jnp.array([[yt[2], yt[3]], [yt[3], yt[4]]])
    det = lambda M: M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    tr_sqrt = jnp.sqrt(jnp.trace(S @ St) + 2.0 * jnp.sqrt(det(S) * det(St)))
    return jnp.sum((y[:2] - yt[:2]) ** 2) + jnp.trace(S) + jnp.trace(St) - 2.0 * tr_sqrt


# ------------------------------------------------- directions de déformation
def gaussian(m=(0.0, 0.0), lam=(1.0, 0.4), phi=0.0):
    """N(m, R_φ diag(λ) R_φᵀ)."""
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    return pack(np.asarray(m, float), R @ np.diag(lam) @ R.T)


def push(y, M, b=(0.0, 0.0)):
    """Vecteur tangent de la déformation x ↦ x + t(b + M(x - m)) : Σ̇ = MΣ + ΣMᵀ."""
    _, S = unpack(y)
    return pack(np.asarray(b, float), M @ S + S @ M.T)


DIRECTIONS = {   # nom -> (matrice M, translation b)
    "translation x": (np.zeros((2, 2)), (1.0, 0.0)),
    "translation y": (np.zeros((2, 2)), (0.0, 1.0)),
    "étalement isotrope": (np.eye(2), (0.0, 0.0)),
    "étirement x": (np.diag([1.0, 0.0]), (0.0, 0.0)),
    "étirement y": (np.diag([0.0, 1.0]), (0.0, 0.0)),
    "cisaillement": (np.array([[0.0, 1.0], [1.0, 0.0]]), (0.0, 0.0)),
    "rotation": (np.array([[0.0, -1.0], [1.0, 0.0]]), (0.0, 0.0)),
}


def direction(y, name):
    M, b = DIRECTIONS[name]
    return push(y, M, b)


# ---------------------------------------------------------------- expériences
def main():
    t_start = time.time()
    dc = WassersteinCalculus()
    exact = ExactCurvature(ShapeSpace(AutodiffEnergy(W2_closed_form)))
    S_ref = ShapeSpace(AutodiffEnergy(W2_closed_form))

    def kappa(y, v, w, tau=1e-2, central=True, retries=0):
        try:
            return dc.sectional_curvature(y, v, w, tau, central=central, retries=retries)
        except TransportFailure:
            return np.nan

    # 0. la métrique d'Otto = ½ W,22 de la forme fermée (deux calculs indépendants)
    y0 = gaussian(m=(0.3, -0.2), lam=(1.0, 0.3), phi=0.4)
    gap = np.abs(dc.space.metric(y0) - S_ref.metric(y0)).max()
    print(f"métrique d'Otto vs ½ W,22 (forme fermée) : écart max {gap:.1e}")

    # 1. plans nommés : méthode discrète (solveur seul) vs exacte vs théorie
    planes = [("translation x", "étalement isotrope", "0 (produit)"),
              ("translation x", "rotation", "0 (produit)"),
              ("étalement isotrope", "étirement x", "0 (cône)"),
              ("étalement isotrope", "cisaillement", "0 (cône)"),
              ("étirement x", "étirement y", "0 (cône : contient la dilatation)"),
              ("étirement x", "cisaillement", "≥ 0"),
              ("étirement x", "rotation", "≥ 0"),
              ("cisaillement", "rotation", "≥ 0")]
    rows = []
    print(f"\nen y0 = N(m, Σ), Σ de valeurs propres (1, 0.3), axes tournés de 0.4 rad")
    for a, b, theory in planes:
        v, w = direction(y0, a), direction(y0, b)
        kd, ke = kappa(y0, v, w), exact.sectional_curvature(y0, v, w)
        rows.append((f"{a} / {b}", kd, ke))
        print(f"  {a:18s} / {b:18s} discrète {kd:+.6e}  exacte {ke:+.6e}  théorie {theory}")

    # 2. convergence en τ et échec de l'EXP² aux grands τ
    v, w = direction(y0, "étirement x"), direction(y0, "cisaillement")
    k_ref = exact.sectional_curvature(y0, v, w)
    taus = np.logspace(-3.3, 0, 16)
    conv = {}
    dc.exp_failures = 0
    for central, key in ((False, "décentré, β = 2"), (True, "centré, β = 3/2")):
        conv[key] = np.array([abs(kappa(y0, v, w, t, central) - k_ref) / k_ref for t in taus])
        print(f"\n{key} : erreurs " + " ".join(f"{e:.1e}" for e in conv[key]))
    print(f"échecs (NaN) dont {dc.exp_failures} EXP² impossibles, le reste = Σ hors du cône SDP")

    # 2b. l'EXP² en lui-même : z tel que c = milieu(z, a) n'existe que si la
    # géodésique a -> c se prolonge au-delà de c sans s'écraser (2I - B ≻ 0).
    c = gaussian(lam=(1.0, 1.0))
    for s in (1.5, 1.9, 2.1, 3.0):   # a = c étalée d'un facteur s (écart type) selon x
        a = gaussian(lam=(s ** 2, 1.0))
        try:
            z = dc.extrapolate(c, a)
            res = f"possible, écart type de z selon x = {np.sqrt(unpack(z)[1][0, 0]):.2f} (= 2 - s)"
        except TransportFailure as err:
            res = f"échec ({err})"
        print(f"EXP², a = c étalée ×{s} selon x : {res}")

    # 3. plans aléatoires en des gaussiennes aléatoires : κ ≥ 0 partout ?
    rng = np.random.default_rng(1)
    rand = []
    for _ in range(40):
        y = gaussian(m=rng.normal(size=2), lam=rng.uniform(0.2, 1.5, 2), phi=rng.uniform(0, np.pi))
        Ms = rng.normal(size=(2, 2, 2))
        v, w = push(y, Ms[0], rng.normal(size=2)), push(y, Ms[1], rng.normal(size=2))
        rand.append((kappa(y, v, w, retries=3), exact.sectional_curvature(y, v, w)))
    rand = np.array(rand)
    big = rand[:, 1] > 0.05
    print(f"\nplans aléatoires : κ exacte ∈ [{rand[:, 1].min():.3e}, {rand[:, 1].max():.3e}] ;"
          f" écart absolu max {np.nanmax(np.abs(rand[:, 0] - rand[:, 1])):.1e} ;"
          f" écart relatif max pour κ > 0.05 : "
          f"{np.nanmax(np.abs(rand[big, 0] - rand[big, 1]) / rand[big, 1]):.1e} ;"
          f" κ discrète min {np.nanmin(rand[:, 0]):.1e}")

    # 4. carte : κ(étirement x, cisaillement) selon l'anisotropie et l'orientation de Σ.
    # (Le plan (étirement x, étirement y) ne convient pas : il contient leur somme,
    # la dilatation isotrope, donc κ = 0 partout par la structure de cône.)
    lams = np.linspace(0.15, 1.0, 12)
    phis = np.linspace(0, np.pi / 2, 13)
    K, Kex = np.zeros((len(lams), len(phis))), np.zeros((len(lams), len(phis)))
    for i, l in enumerate(lams):
        for j, p in enumerate(phis):
            y = gaussian(lam=(1.0, l), phi=p)
            v, w = direction(y, "étirement x"), direction(y, "cisaillement")
            K[i, j] = kappa(y, v, w)
            Kex[i, j] = exact.sectional_curvature(y, v, w)
    print(f"\ncarte κ(étirement x, cisaillement) : ∈ [{np.nanmin(K):.3e}, {np.nanmax(K):.3e}] ;"
          f" écart relatif max à l'exacte {np.nanmax(np.abs(K - Kex) / Kex):.1e}")

    # ------------------------------------------------------------ figure
    fig, ax = plt.subplots(1, 4, figsize=(21, 5), constrained_layout=True)

    names = [r[0].replace(" / ", "\n/ ") for r in rows]
    x = np.arange(len(rows))
    ax[0].bar(x - 0.2, [r[2] for r in rows], 0.4, label="exacte (autodiff, forme fermée)")
    ax[0].bar(x + 0.2, [r[1] for r in rows], 0.4, label="discrète (solveur OT seul, τ=1e-2)")
    ax[0].axvspan(-0.5, 4.5, color="0.92", zorder=0)
    ax[0].text(2.0, 0.97, "κ = 0 attendu\n(produit, cône)", ha="center", va="top",
               transform=ax[0].get_xaxis_transform(), fontsize=8)
    ax[0].set_xticks(x, names, fontsize=7, rotation=60, ha="right")
    ax[0].set(ylabel="κ", title="Plans de déformation nommés (gaussienne anisotrope)")
    ax[0].legend(fontsize=7, loc="center left")

    for key, e in conv.items():
        ok = np.isfinite(e)
        line, = ax[1].loglog(taus[ok], e[ok], "o-", ms=4, label=key)
        ax[1].plot(taus[~ok], np.full((~ok).sum(), 1.0), "x", color=line.get_color(), ms=8)
    ax[1].loglog(taus, 0.3 * taus, "k:", lw=1, label="pente 1")
    ax[1].loglog(taus, 0.3 * taus ** 2, "k--", lw=1, label="pente 2")
    ax[1].plot([], [], "kx", label="échec : Σ + τΣ̇ sort du cône SDP")
    ax[1].set(xlabel="τ", ylabel="erreur relative (réf. exacte)",
              title=f"Convergence, plan (étirement x, cisaillement), κ = {k_ref:.3f}")
    ax[1].legend(fontsize=7)

    lim = [-0.02, np.nanmax(rand) * 1.05]
    ax[2].plot(lim, lim, "k-", lw=0.8)
    ax[2].plot(rand[:, 1], rand[:, 0], "o", ms=5)
    ax[2].set(xlim=lim, ylim=lim, xlabel="κ exacte", ylabel="κ discrète",
              title=f"40 plans aléatoires : κ ≥ 0 (min {rand[:, 1].min():.2e})")

    levels = np.quantile(Kex, [0.2, 0.5, 0.8, 0.95])
    im = ax[3].pcolormesh(np.degrees(phis), lams, K, shading="nearest", cmap="viridis")
    cs = ax[3].contour(np.degrees(phis), lams, Kex, levels=levels, colors="w", linewidths=0.8)
    ax[3].contour(np.degrees(phis), lams, K, levels=levels, colors="r", linewidths=0.8,
                  linestyles="--")
    ax[3].clabel(cs, fontsize=7, fmt="%.2f")
    ax[3].plot([], [], "w-", label="contours exacts")
    ax[3].plot([], [], "r--", label="contours discrets")
    ax[3].legend(fontsize=7, loc="upper right", facecolor="0.5")
    ax[3].set(xlabel="orientation φ des axes de Σ (degrés)", ylabel="anisotropie λ₂/λ₁",
              title="κ(étirement x, cisaillement) en N(0, R_φ diag(1, λ) R_φᵀ)")
    fig.colorbar(im, ax=ax[3], label="κ (méthode discrète)")

    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    out = os.path.join(ROOT, "figures", "wasserstein_gaussians.png")
    fig.savefig(out, dpi=140)
    print(f"\nfigure : figures/wasserstein_gaussians.png  ({time.time() - t_start:.0f} s,"
          f" {dc.stats.calls} appels au solveur)")


if __name__ == "__main__":
    main()
