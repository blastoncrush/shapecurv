"""
Courbure sectionnelle près d'une coque sphérique discrète
(section 6 du papier, figures 3 et 4).

Forme : sphère unité triangulée (icosphère). Directions tangentes : étirements
d'un facteur 3/2 selon x (v) et selon y (w), soit v_i = (x_i/2, 0, 0),
w_i = (0, y_i/2, 0). Énergie de coque (6.2), mouvements rigides quotientés.

Expériences :
  1. convergence en τ, décentré (β = 2) et centré (β = 3/2)          (fig. 3)
     -> erreur contre la courbure exacte par autodiff (le papier, faute de
        mieux, prend la valeur au plus petit τ comme référence) ;
  2. dépendance en l'épaisseur μ = δ²                              (fig. 4 droite)

Usage :
    python apps/sphere_curvature.py

Sorties : results/sphere_curvature.json, figures/sphere_curvature.png
"""
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np

from shapecurv import DiscreteCalculus, ExactCurvature
from shapecurv.shapes.shells import icosphere, shell_space

TAUS = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]
TAU = 1e-5
MUS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
EXACT_MAX_LEVEL = 3


def sphere(level, mu=1e-3):
    """Icosphère, espace de coque, et les deux étirements v, w."""
    V, F = icosphere(level)
    v, w = np.zeros_like(V), np.zeros_like(V)
    v[:, 0] = 0.5 * V[:, 0]
    w[:, 1] = 0.5 * V[:, 1]
    h = float(np.mean(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)))  # taille de maille
    return shell_space(V, F, mu), V.ravel(), v.ravel(), w.ravel(), len(V), h


def log(msg):
    print(msg, flush=True)


def compute():
    levels_tau = [1, 2, 3]
    level_mu = 4
    res = dict(tau=[], mesh=[], mu=[], taus=TAUS)

    # 1. convergence en τ ---------------------------------------------------
    for lvl in levels_tau:
        S, y, v, w, n, h = sphere(lvl)
        dc = DiscreteCalculus(S)
        k_ex = ExactCurvature(S).sectional_curvature(y, v, w)
        row = dict(n=n, exact=k_ex)
        for key, central in (("onesided", False), ("central", True)):
            row[key] = [dc.sectional_curvature(y, v, w, t, central=central) for t in TAUS]
        res["tau"].append(row)
        log(f"[τ] n={n:5d}  κ exacte = {k_ex:.9e}")
        for key in ("onesided", "central"):
            err = np.abs(np.array(row[key]) - k_ex) / abs(k_ex)
            log(f"     {key:8s} erreurs " + " ".join(f"{e:.1e}" for e in err))

    # 2. dépendance en μ -----------------------------------------------------
    for mu in MUS:
        S, y, v, w, n, h = sphere(level_mu, mu)
        k = DiscreteCalculus(S).sectional_curvature(y, v, w, TAU)
        res["mu"].append(dict(mu=mu, n=n, kappa=k))
        log(f"[μ] μ={mu:.0e}  n={n}  κ = {k:.6e}")
    return res


def plot(res, path):
    taus = np.array(res["taus"])
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.2), constrained_layout=True)

    # fig. 3 : erreur contre la courbure exacte
    for a, key, title in ((ax[0], "onesided", "décentré, β = 2"),
                          (ax[1], "central", "centré, β = 3/2")):
        for row in res["tau"]:
            err = np.abs(np.array(row[key]) - row["exact"]) / abs(row["exact"])
            a.loglog(taus, err, "o-", ms=4, label=f"n = {row['n']}")
        a.loglog(taus, 0.3 * taus, "k:", lw=1, label="pente 1")
        a.loglog(taus, 0.3 * taus ** 2, "k--", lw=1, label="pente 2")
        a.set(xlabel="τ", ylabel="erreur relative (réf. exacte autodiff)",
              title=f"Convergence en τ : {title}")
        a.legend(fontsize=8)

    # fig. 4 droite : |κ| en fonction de μ
    mus = np.array([r["mu"] for r in res["mu"]])
    kmu = np.array([r["kappa"] for r in res["mu"]])
    ax[2].loglog(mus, np.abs(kmu), "o-")
    ax[2].set(xlabel="poids de flexion μ = δ²",
              ylabel="|κ|" + ("  (κ < 0)" if np.all(kmu < 0) else ""),
              title=f"Dépendance en μ (n = {res['mu'][0]['n']})")
    fig.savefig(path, dpi=140)
    log(f"figure : {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    json_path = os.path.join(ROOT, "results", "sphere_curvature.json")

    t0 = time.time()
    res = compute()
    with open(json_path, "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"total {time.time() - t0:.0f} s")
    plot(res, os.path.join(ROOT, "figures", "sphere_curvature.png"))
