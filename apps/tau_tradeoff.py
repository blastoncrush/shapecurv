"""
Compromis consistance / arrondi en τ, et τ optimal.

Avec σ = τ^β, le quotient intérieur divise par σ² et l'extérieur par τ : une
erreur d'arrondi ε sur les points calculés devient ~ ε / (τ σ²) sur R. D'où
    err(τ) ≈ a τ^p + b τ^(-q),   p = 1 (décentré) ou 2 (centré),   q = 1 + 2β,
minimale en τ* = (q b / (p a))^(1/(p+q)), qui varie comme ε^(1/(p+q)).

Deux modèles sont ajustés (moindres carrés sur log err) à l'erreur mesurée
contre la référence exacte : exposants théoriques p, q (paramètres a, b), puis
exposants libres, ce qui vérifie p et q.
Trois cas : Kendall (Newton), gaussiennes de W₂ (solveur OT explicite) et la
sphère à 42 sommets de apps/sphere_curvature.py (coque, Newton creux).

Usage :  python apps/tau_tradeoff.py      (~4 min)
Sortie :  figures/tau_tradeoff.png
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from shapecurv import AutodiffEnergy, DiscreteCalculus, ExactCurvature, NewtonFailure, ShapeSpace
from shapecurv.shapes.kendall import kendall_space
from shapecurv.shapes.shells import icosphere, shell_space
from wasserstein_gaussians import W2_closed_form, WassersteinCalculus, direction, gaussian

TAUS = np.logspace(-4, -1.3, 50)
SCHEMES = {"one-sided, β = 2": (False, 2.0, 1), "central, β = 3/2": (True, 1.5, 2)}  # central, β, p


def cases():
    """(nom, calcul discret, κ exacte, y, v, w)."""
    y, v, w = np.random.default_rng(0).normal(size=(3, 4))   # 4 points du plan : CP²
    S = kendall_space()
    yield "Kendall space, 4 points", DiscreteCalculus(S), ExactCurvature(S), y, v, w
    y = gaussian(m=(0.3, -0.2), lam=(1.0, 0.3), phi=0.4)
    S = ShapeSpace(AutodiffEnergy(W2_closed_form))
    yield ("Gaussians in W₂", WassersteinCalculus(), ExactCurvature(S),
           y, direction(y, "étirement x"), direction(y, "cisaillement"))
    V, F = icosphere(1)                                       # comme apps/sphere_curvature.py
    v, w = np.zeros_like(V), np.zeros_like(V)
    v[:, 0], w[:, 1] = 0.5 * V[:, 0], 0.5 * V[:, 1]
    S = shell_space(V, F, 1e-3)
    yield ("Spherical shell, 42 vertices", DiscreteCalculus(S), ExactCurvature(S),
           V.ravel(), v.ravel(), w.ravel())


def models(p, q):
    """style -> (err(θ, τ), θ initial) ; a, b > 0 sont paramétrés par leur log."""
    return {
        "-": (lambda th, t: np.exp(th[0]) * t ** p + np.exp(th[1]) * t ** -q, [0.0, -36.0]),
        "--": (lambda th, t: np.exp(th[0]) * t ** th[2] + np.exp(th[1]) * t ** -th[3],
               [0.0, -36.0, p, q]),
    }


def main():
    fine = np.logspace(np.log10(TAUS[0]), np.log10(TAUS[-1]), 400)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for ax, (name, dc, exact, y, v, w) in zip(axes, cases()):
        k_ex = exact.sectional_curvature(y, v, w)
        print(f"\n{name} : κ exacte = {k_ex:.10f}")
        for color, (label, (central, beta, p)) in zip(("C0", "C1"), SCHEMES.items()):
            err = []
            for t in TAUS:
                try:
                    k = dc.sectional_curvature(y, v, w, t, beta=beta, central=central, retries=0)
                    err.append(abs(k - k_ex) / abs(k_ex))
                except NewtonFailure:   # τ trop grand : point hors du domaine
                    err.append(np.nan)
            err = np.array(err)
            ok = np.isfinite(err) & (err > 0)
            i = np.nanargmin(err)
            print(f"  {label} : meilleur τ mesuré {TAUS[i]:.1e} (erreur {err[i]:.1e})")
            ax.loglog(TAUS, err, "o", color=color, ms=3.5, label=label)
            for style, (f, th0) in models(p, 1 + 2 * beta).items():
                fit = least_squares(lambda th: np.log(f(th, TAUS[ok])) - np.log(err[ok]), th0)
                model = f(fit.x, fine)
                j = np.argmin(model)
                rms = np.sqrt(np.mean(fit.fun ** 2))
                print(f"    modèle {style:2s} θ = {np.round(fit.x, 2)}  τ* = {fine[j]:.1e}"
                      f"  err(τ*) = {model[j]:.1e}  écart rms (log) = {rms:.2f}")
                ax.loglog(fine, model, style, color=color, lw=1)
                ax.plot(fine[j], model[j], "v", color=color, ms=7, mec="k", mew=0.5)
        ax.plot([], [], "k-", lw=1, label="fit a τ^p + b τ^-(1+2β)")
        ax.plot([], [], "k--", lw=1, label="fit with free exponents")
        ax.plot([], [], "v", color="0.6", mec="k", mew=0.5, label="model optimum τ*")
        ax.set(xlabel="τ", ylabel="relative error on κ", title=f"{name}, κ = {k_ex:.3g}")
        ax.legend(fontsize=7, loc="upper right")
    out = os.path.join(ROOT, "figures", "tau_tradeoff.png")
    fig.savefig(out, dpi=140)
    print(f"figure : {out}")


if __name__ == "__main__":
    main()
