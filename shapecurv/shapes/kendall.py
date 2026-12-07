"""
Espace de Kendall de k points du plan (courbure exacte connue : sert de test).

Coordonnées de Bookstein : on envoie le point 1 en 0 et le point 2 en 1, ce qui
supprime translations, rotations et échelle ; il reste z = (z_3, ..., z_k) ∈ C^{k-2},
soit y = (Re z_3, Im z_3, ...) ∈ R^{2(k-2)} : un ouvert d'un espace vectoriel,
sans invariance résiduelle (pas besoin de carte).

W[y, ỹ] = 1 - |<u(y), u(ỹ)>|² = sin²ρ, u = pré-forme (centrée, normalisée),
ρ = distance de Procrustes.

Vérité : c'est CP^{k-2} muni de Fubini-Study, de courbure holomorphe 4 :
    κ(v, w) = 1 + 3 g(iv, w)² / (g(v,v) g(w,w) - g(v,w)²)  ∈ [1, 4],
et κ = 4 pour les triangles (sphère de rayon 1/2).
"""
import jax.numpy as jnp
import numpy as np

from ..energy import AutodiffEnergy
from ..space import ShapeSpace


def _preshape(y):
    z = y[0::2] + 1j * y[1::2]
    x = jnp.concatenate([jnp.array([0.0 + 0j, 1.0 + 0j]), z])
    x = x - jnp.mean(x)
    return x / jnp.sqrt(jnp.sum(jnp.abs(x) ** 2))


def W_kendall(y, yt):
    """sin² de la distance de Procrustes entre deux configurations."""
    return 1.0 - jnp.abs(jnp.sum(jnp.conj(_preshape(y)) * _preshape(yt))) ** 2


def kendall_space():
    """ShapeSpace de Kendall (dérivées par autodiff)."""
    return ShapeSpace(AutodiffEnergy(W_kendall))


def times_i(v):
    """Structure complexe (multiplication par i) en coordonnées réelles."""
    v = np.asarray(v, dtype=float)
    out = np.empty_like(v)
    out[0::2], out[1::2] = -v[1::2], v[0::2]
    return out


def exact_kappa(G, v, w):
    """Courbure sectionnelle exacte de Fubini-Study (G : métrique en y)."""
    gvv, gww, gvw = v @ G @ v, w @ G @ w, v @ G @ w
    return 1.0 + 3.0 * (times_i(v) @ G @ w) ** 2 / (gvv * gww - gvw ** 2)
