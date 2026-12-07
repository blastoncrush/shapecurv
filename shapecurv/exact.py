"""
Courbure de référence (« exacte ») par différentiation automatique.

Sert de vérité terrain pour valider la méthode discrète. On dérive directement
la métrique G(y) = ½ W,22(y, y) (energy.metric_jax) avec JAX, dans les
coordonnées libres x de la carte (voir space.py) :

  Dg(q)          dérivée de G dans la direction q                    (jax.jvp)
  Christoffel    formule de Koszul, a, b constants dans la carte :
                 G Γ(a,b) = ½ [Dg(b) a + Dg(a) b - ∇_x(aᵀ G(x) b)]
  courbure       R(v,w)z = D_vΓ(z,w) - D_wΓ(z,v) + Γ(Γ(z,w), v) - Γ(Γ(z,v), w)
                 (= ∇_v∇_w z - ∇_w∇_v z : même convention que calculus.py)
  sectionnelle   κ(v,w) = g(v, R(v,w)w) / (g(v,v) g(w,w) - g(v,w)²)

Pas de pas τ, pas de Newton : seule l'erreur d'arrondi subsiste. En revanche
tout est dense (coût O(N³), mémoire O(N²)) et il faut les dérivées de W jusqu'à
l'ordre 4 : raisonnable jusqu'à ~2000 coordonnées libres.
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


class ExactCurvature:
    """Christoffel, tenseur de Riemann et courbure sectionnelle exacts d'un
    ShapeSpace dont l'énergie fournit metric_jax. Les vecteurs passés et
    renvoyés sont de longueur N (nuls sur les coordonnées fixées)."""

    def __init__(self, space):
        self.space = space
        self._N = None

    def _build(self, N):
        """Compile (jit) les noyaux pour des vecteurs de taille N."""
        free = jnp.asarray(self.space.free(N))
        metric = self.space.energy.metric_jax

        def G(x, yb):  # métrique restreinte aux coordonnées libres
            return metric(yb.at[free].set(x))[free][:, free]

        def gamma(x, yb, a, b):  # Christoffel par Koszul
            Gx = lambda xx: G(xx, yb)
            G0, dGb = jax.jvp(Gx, (x,), (b,))
            dGa = jax.jvp(Gx, (x,), (a,))[1]
            grad = jax.grad(lambda xx: a @ Gx(xx) @ b)(x)
            return jnp.linalg.solve(G0, 0.5 * (dGb @ a + dGa @ b - grad))

        def riemann(x, yb, v, w, z):
            # D_vΓ(z,w) et Γ(z,w) d'un seul jvp
            Gzw, DvGzw = jax.jvp(lambda xx: gamma(xx, yb, z, w), (x,), (v,))
            Gzv, DwGzv = jax.jvp(lambda xx: gamma(xx, yb, z, v), (x,), (w,))
            return DvGzw - DwGzv + gamma(x, yb, Gzw, v) - gamma(x, yb, Gzv, w)

        def kappa(x, yb, v, w):
            G0 = G(x, yb)
            g = lambda a, b: a @ G0 @ b
            return g(v, riemann(x, yb, v, w, w)) / (g(v, v) * g(w, w) - g(v, w) ** 2)

        self._free = np.asarray(free)
        self._fns = {k: jax.jit(f) for k, f in
                     dict(G=G, gamma=gamma, riemann=riemann, kappa=kappa).items()}
        self._N = N

    def _args(self, y, *vecs):
        """Passage aux coordonnées libres : (x, y, vecteurs projetés restreints)."""
        y = np.asarray(y, dtype=float)
        if self._N != len(y):
            self._build(len(y))
        yb = jnp.asarray(y)
        return (yb[self._free], yb) + tuple(
            jnp.asarray(self.space.project(u)[self._free]) for u in vecs)

    def _full(self, xv):
        out = np.zeros(self._N)
        out[self._free] = np.asarray(xv)
        return out

    def _call(self, name, y, *vecs):
        args = self._args(y, *vecs)  # (re)compile si besoin, avant d'accéder à _fns
        return self._fns[name](*args)

    def metric(self, y):
        """Métrique restreinte aux coordonnées libres (dense)."""
        return np.asarray(self._call("G", y))

    def christoffel(self, y, a, b):
        """Γ_y(a, b)."""
        return self._full(self._call("gamma", y, a, b))

    def riemann(self, y, v, w, z):
        """R_y(v, w) z = ∇_v∇_w z - ∇_w∇_v z."""
        return self._full(self._call("riemann", y, v, w, z))

    def sectional_curvature(self, y, v, w):
        """κ_y(v, w)."""
        return float(self._call("kappa", y, v, w))
