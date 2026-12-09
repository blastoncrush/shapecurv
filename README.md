# shapecurv — courbure d'un espace de formes à partir d'une seule énergie W -

Implémentation minimale (Python + JAX, float64) de

* A. Effland, B. Heeren, M. Rumpf, B. Wirth, *Consistent Curvature Approximation on
  Riemannian Shape Spaces*, arXiv:1912.07336 ;
* M. Rumpf, B. Wirth, *Variational time discretization of geodesic calculus*,
  arXiv:1210.2097.

Tout part d'une fonctionnelle `W(y, ỹ) ≈ dist²(y, ỹ)`, de ses gradients et de ses
hessiennes : points milieux discrets, transport parallèle (échelle de Schild),
dérivées covariantes, tenseur de courbure, courbure sectionnelle. Une référence
« exacte » par différentiation automatique permet de valider le résultat.

```bash
pip install "jax[cpu]" numpy scipy matplotlib
python tests/test_shapecurv.py          # ~30 s
python apps/sphere_curvature.py         # ~2.5 min (--quick : ~1 min, --plot-only)
```

## Organisation

```
shapecurv/
  energy.py      énergies : AutodiffEnergy (W quelconque), ElementEnergy (maillages)
  space.py       ShapeSpace = énergie + carte (coordonnées fixées, invariances)
  calculus.py    DiscreteCalculus : la méthode du papier
  exact.py       ExactCurvature : référence par différentiation automatique
  shapes/
    kendall.py   espace de Kendall (courbure exacte connue)
    shells.py    coques discrètes : énergie (6.2), icosphère, mouvements rigides
apps/
  sphere_curvature.py   courbure près d'une coque sphérique (figures 3 et 4 du papier)
  wasserstein_gaussians.py  courbure de W₂ (gaussiennes de R²) avec un solveur de
                        transport optimal pour seul ingrédient (~3 s)
  tau_tradeoff.py       compromis consistance / arrondi en τ : modèle a τ^p + b τ^-(1+2β), τ optimal
tests/
  test_shapecurv.py     Kendall, espace plat, identités de R, coque sphérique
notebooks/
  decouverte_shapecurv.ipynb   visite guidée du dépôt, cartes de courbure de plusieurs formes
```

Pour une première prise en main, ouvrir `notebooks/decouverte_shapecurv.ipynb` (déjà
exécuté ; ~2.5 min pour tout relancer, noyau du `.venv`).

## Définir son espace de formes

Il faut trois choses :

1. **des formes** : des vecteurs plats `y` de R^N ;
2. **une énergie** `W(y, ỹ)` ≈ dist², nulle et minimale en `ỹ = y` ;
3. **une carte**, si des coordonnées sont bloquées ou si W a des invariances.

### 1. Une énergie quelconque (dérivées par autodiff)

```python
import jax.numpy as jnp
import numpy as np
from shapecurv import AutodiffEnergy, ShapeSpace, DiscreteCalculus, ExactCurvature

# exemple : courbes polygonales fermées de 8 points, W = somme des carrés des
# variations de longueur d'arêtes + petit terme de position (pour être non dégénéré)
def W(y, yt):
    P, Pt = y.reshape(-1, 2), yt.reshape(-1, 2)
    l = jnp.linalg.norm(jnp.roll(P, -1, 0) - P, axis=1)
    lt = jnp.linalg.norm(jnp.roll(Pt, -1, 0) - Pt, axis=1)
    return jnp.sum((lt - l) ** 2 / l) + 0.1 * jnp.sum((Pt - P) ** 2)

space = ShapeSpace(AutodiffEnergy(W))
t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
y = np.stack([np.cos(t), 1.5 * np.sin(t)], 1).ravel()
v, w = np.random.default_rng(0).normal(size=(2, y.size))

kappa = DiscreteCalculus(space).sectional_curvature(y, v, w, tau=5e-3)  # méthode du papier
kappa_ref = ExactCurvature(space).sectional_curvature(y, v, w)          # référence exacte
```

### 2. Une énergie sur un maillage (creuse, grandes tailles)

Si W est une somme de densités locales, on donne chaque densité `f(X, X̃)` (sommets
d'un élément dans la forme de référence et dans la forme déformée, tableaux
`(nv, dim)`) avec sa connectivité. Les dérivées sont assemblées en matrices creuses :

```python
from shapecurv import ElementEnergy
E = ElementEnergy([(f_triangle, F), (f_charniere, H)], dim=3)
```

C'est exactement ce que fait `shapes/shells.py` pour l'énergie de coque (6.2).

### 3. La carte : contraintes et invariances

```python
ShapeSpace(E, fixed=indices)          # coordonnées bloquées (bord encastré...)
ShapeSpace(E, gauge=K)                # invariances : colonnes de K (N x k) = directions
                                      # ignorées par W (ex. rigid_motions(V))
```

Avec `gauge`, k coordonnées bien conditionnées sont fixées automatiquement, comme les
coordonnées de Bookstein pour Kendall. Comme ½W,22 est dégénérée exactement le long
des invariances, la métrique restreinte aux coordonnées libres est celle de l'espace
quotient, et la courbure ne dépend pas de la carte (c'est testé). Les vecteurs
tangents sont remplacés par leur représentant dans la carte (`space.project`).

## Ce que fournit `DiscreteCalculus`

| méthode | papier |
|---|---|
| `midpoint(a, b)` | point milieu discret, W,2[a,c] + W,1[c,b] = 0 |
| `extrapolate(c, a)` | z tel que c = milieu(z, a) |
| `inv_transport(y, v, w, tau)` | un barreau de l'échelle de Schild (3.13) |
| `cov(Z, y, v, tau, central)` | quotient covariant décentré (3.12) ou centré (4.1) |
| `riemann(y, v, w, z, tau, beta, central)` | R(v,w)z par quotients emboîtés (5.2)/(5.3) |
| `sectional_curvature(y, v, w, tau, beta, central)` | κ(v,w), (5.8) |

Les équations non linéaires sont résolues par Newton (tolérance relative 1e-14,
rebroussement si un pas retourne un triangle). En cas d'échec, `sectional_curvature`
divise τ par 3, au plus 3 fois, et le τ utilisé est dans `dc.last_tau`. Le nombre
de résolutions et d'itérations est dans `dc.stats`.

**Réglages** : schéma centré, β = 3/2 (défaut), τ ≈ 5e-3 à 1e-2. L'erreur est en
O(τ²) tant que l'arrondi ne domine pas. Celui-ci croît comme ε/(τ σ²), avec σ = τ^β :
ne pas descendre sous τ ≈ 1e-3. Le schéma décentré n'est qu'à l'ordre 1.

`ExactCurvature` (Christoffel par Koszul, dérivées de W jusqu'à l'ordre 4) n'a pas de
paramètre et donne la courbure à l'arrondi près. Elle est dense : elle convient pour
valider, jusqu'à ~2000 coordonnées libres, et elle est alors plus rapide que la
méthode discrète. Seule la méthode du papier passe à l'échelle.

## Application : courbure près d'une coque sphérique

`apps/sphere_curvature.py` reproduit l'expérience de la section 6. On prend
l'icosphère unité, v = étirement ×3/2 en x, w = étirement ×3/2 en y, μ = 1e-3, et
on quotiente les mouvements rigides. Résultats (`figures/sphere_curvature.png`) :

| sommets | κ exacte (autodiff) | κ centré, τ = 5e-3 |
|---|---|---|
| 42 | −7.47207e-3 | −7.47203e-3 |
| 162 | −5.24052e-3 | −5.24052e-3 |
| 642 | −4.70656e-3 | −4.70652e-3 |
| 2562 | — | −4.57398e-3 |

* **κ < 0** et converge quand le maillage est raffiné, avec une pente de 2.34 en h
  (le papier observe l'ordre 2).
* **En τ**, contre la courbure exacte : le décentré est à l'ordre ≈ 1 ; le centré
  descend à 5e-6 à 1.5e-5 à τ = 6e-3, avec une pente ≈ 2 aux petits τ et un creux
  vers τ ≈ 0.1, où l'erreur change de signe.
* **En μ** : |κ| décroît quand la coque s'amincit (μ → 0), comme dans la figure 4
  du papier. La tendance s'inverse au-delà de μ ≈ 0.1, hors de la plage du papier.

L'énergie est ré-écrite d'après la formule (6.2), avec λ_m = λ = 1, et non le code
GOAST des auteurs : les valeurs absolues de κ ne sont pas comparables aux leurs, seuls
les comportements le sont.
