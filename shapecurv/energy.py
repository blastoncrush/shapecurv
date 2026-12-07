"""
Fonctionnelles W(y, ỹ) ≈ dist²(y, ỹ) et leurs dérivées.

Toute la méthode n'utilise que W et ses dérivées premières et secondes. Une
« énergie » est un objet qui fournit (y, ỹ : vecteurs plats de longueur N) :

    grad1(y, ỹ)   ∂W/∂y                (N,)
    grad2(y, ỹ)   ∂W/∂ỹ                (N,)
    hess11(y, ỹ)  ∂²W/∂y²              (N, N)  dense ou creuse (scipy)
    hess22(y, ỹ)  ∂²W/∂ỹ²              (N, N)
    hess12(y, ỹ)  ∂²W/∂y∂ỹ             (N, N), entrée [i, j] = ∂_{y_i} ∂_{ỹ_j} W
    metric_jax(y) G(y) = ½ ∂²W/∂ỹ²(y, y), matrice dense JAX différentiable
                  (utilisée seulement par la référence exacte, exact.py)

Deux façons d'en construire une :
  * AutodiffEnergy(W) : W est une fonction JAX quelconque ; dérivées denses par
    différentiation automatique (jusqu'à quelques milliers d'inconnues).
  * ElementEnergy(termes) : W est une somme de densités locales sur un maillage,
    W = Σ_termes Σ_éléments f(y[élément], ỹ[élément]) ; dérivées assemblées
    élément par élément en matrices creuses (des dizaines de milliers
    d'inconnues). C'est le cas des coques discrètes (shapes/shells.py).
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

jax.config.update("jax_enable_x64", True)  # float64 indispensable : on divise par τ²σ²


def _np(f):
    """Enveloppe une fonction JAX (y, ỹ) pour qu'elle prenne et rende du numpy."""
    return lambda y, yt: np.asarray(f(jnp.asarray(y), jnp.asarray(yt)))


class AutodiffEnergy:
    """W(y, ỹ) quelconque écrite en jax.numpy ; dérivées denses par autodiff.

    Exemple :  E = AutodiffEnergy(lambda y, yt: jnp.sum((yt - y) ** 2))   # espace plat
    """

    def __init__(self, W):
        self.W = W
        self.grad1 = _np(jax.jit(jax.grad(W, argnums=0)))
        self.grad2 = _np(jax.jit(jax.grad(W, argnums=1)))
        self.hess11 = _np(jax.jit(jax.hessian(W, argnums=0)))
        self.hess22 = _np(jax.jit(jax.hessian(W, argnums=1)))
        self.hess12 = _np(jax.jit(jax.jacfwd(jax.grad(W, argnums=0), argnums=1)))
        h22 = jax.hessian(W, argnums=1)
        self.metric_jax = lambda y: 0.5 * h22(y, y)


class ElementEnergy:
    """W = Σ_k Σ_e f_k(Y[conn_k[e]], Ỹ[conn_k[e]]) : somme de densités locales.

    Paramètres
    ----------
    terms : liste de couples (f, conn)
        f(X, X̃) -> scalaire (JAX), X et X̃ de forme (nv, dim) : les nv sommets
        de l'élément dans la forme de référence y et dans la forme déformée ỹ ;
        conn : tableau (n_éléments, nv) d'indices de sommets.
    dim : nombre de coordonnées par sommet (3 pour des surfaces de R³).

    Les vecteurs y sont plats : (x0, y0, z0, x1, y1, z1, ...).
    """

    def __init__(self, terms, dim=3):
        self.dim = dim
        self.n = 1 + max(int(np.max(conn)) for _, conn in terms)  # nombre de sommets
        self.N = dim * self.n                                      # nombre d'inconnues
        self.terms = []
        for f, conn in terms:
            conn = np.asarray(conn, dtype=int)
            nv = conn.shape[1]
            m = dim * nv  # inconnues par élément

            def g(u, f=f, nv=nv):
                # densité vue comme fonction du vecteur empilé u = [X, X̃]
                return f(u[: dim * nv].reshape(nv, dim), u[dim * nv:].reshape(nv, dim))

            dofs = (dim * conn[:, :, None] + np.arange(dim)).reshape(len(conn), m)
            self.terms.append(dict(
                f=f, conn=conn, m=m, dofs=dofs,
                rows=np.repeat(dofs, m, axis=1).ravel(),   # indices pour l'assemblage
                cols=np.tile(dofs, (1, m)).ravel(),
                grad=jax.jit(jax.vmap(jax.grad(g))),
                hess=jax.jit(jax.vmap(jax.hessian(g))),
                h22=jax.vmap(jax.hessian(f, argnums=1)),  # pour metric_jax
            ))

    def _stack(self, t, y, yt):
        """Vecteurs empilés [X, X̃] de tous les éléments d'un terme."""
        Y = np.asarray(y).reshape(-1, self.dim)[t["conn"]].reshape(len(t["conn"]), -1)
        Yt = np.asarray(yt).reshape(-1, self.dim)[t["conn"]].reshape(len(t["conn"]), -1)
        return jnp.asarray(np.concatenate([Y, Yt], axis=1))

    def _grad(self, y, yt, which):
        out = np.zeros(self.N)
        for t in self.terms:
            ge = np.asarray(t["grad"](self._stack(t, y, yt)))
            part = ge[:, : t["m"]] if which == 1 else ge[:, t["m"]:]
            np.add.at(out, t["dofs"], part)   # accumulation élément -> global
        return out

    def _hess(self, y, yt, block):
        vals = []
        for t in self.terms:
            He = np.asarray(t["hess"](self._stack(t, y, yt)))
            m = t["m"]
            i, j = {"11": (0, 0), "22": (m, m), "12": (0, m)}[block]
            vals.append(He[:, i:i + m, j:j + m].reshape(-1))
        rows = np.concatenate([t["rows"] for t in self.terms])
        cols = np.concatenate([t["cols"] for t in self.terms])
        # les doublons (i, j) sont sommés par scipy : c'est l'assemblage
        return sp.csr_matrix((np.concatenate(vals), (rows, cols)), shape=(self.N, self.N))

    def grad1(self, y, yt):
        return self._grad(y, yt, 1)

    def grad2(self, y, yt):
        return self._grad(y, yt, 2)

    def hess11(self, y, yt):
        return self._hess(y, yt, "11")

    def hess22(self, y, yt):
        return self._hess(y, yt, "22")

    def hess12(self, y, yt):
        return self._hess(y, yt, "12")

    def metric_jax(self, y):
        """G(y) = ½ W,22(y, y), assemblée en matrice dense JAX (différentiable en y)."""
        Y = y.reshape(-1, self.dim)
        G = jnp.zeros((self.N, self.N), dtype=y.dtype)
        for t in self.terms:
            X = Y[t["conn"]]
            He = t["h22"](X, X).reshape(-1)
            G = G.at[t["rows"], t["cols"]].add(He)
        return 0.5 * G
