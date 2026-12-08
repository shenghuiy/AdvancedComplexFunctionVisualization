# conradi6: eigenvalue density of a 6×6 matrix family (Metal)

`native/build/conradi6` plots where the eigenvalues of a matrix family land in the complex plane:

`{λ ∈ ℂ : det(A − λI) = 0}`, with `t₁, t₂ ∈ [−100, 100]`,

where A is a fixed 6×6 matrix with entries 0, 0.2 and ±i, `t₁` at entry (5, 0)
and `t₂` at entry (1, 5). The matrix, the parameter positions and the range are
constants at the top of [`conradi6.mm`](conradi6.mm).

These positions are the transpose of the matrix as usually printed (row by row,
with `t₁` at (0, 5) and `t₂` at (5, 1)). The well-known picture of this family
comes from the transposed placement, as from code that fills the matrix column
by column. Transposing all of A would not change the eigenvalues, but moving only
`t₁` and `t₂` to the mirrored entries gives a different family.

Eigenvalues are not sampled and scattered into a histogram. Each pixel inverts
the map `(t₁, t₂) → λ` exactly, so the picture has no noise at any zoom. `t₁` and
`t₂` lie in different rows and columns, so the characteristic polynomial is
bilinear in them:

`F(λ, t₁, t₂) = a(λ) + b(λ) t₁ + c(λ) t₂ + d(λ) t₁t₂`

Here a, b, c and d are polynomials in λ. Their coefficients are computed once in
double precision on the CPU and baked into the shader.

- **Preimages.** At a given λ, `F = 0` gives `t₂ = −(a + b t₁)/(c + d t₁)`. This
  is real exactly when `Im[(a + b t₁) conj(c + d t₁)] = 0`, a real quadratic in
  `t₁`, so each λ has at most two preimages.
- **Density.** Summed over the preimages, the density is
  `ρ = |F_λ|² / |Im(conj(F_t₁) F_t₂)|`, the inverse Jacobian of `(t₁, t₂) → λ`.
  It is normalised by `(2T)²`, so it integrates to 6 over the plane. Its fold
  caustics, where the Jacobian vanishes, are the sharp dark edges.

The display averages 36 low-discrepancy samples per pixel and shades the result
as ink on paper, `paper · exp(−k ρ A)`. The ink absorbance A is coloured by the
parameter of each preimage.

The figure follows Simone Conradi's picture of this family (2026); the
program is named after it because the matrix is specific to that picture.

## Build and run

```sh
native/metal/build.sh conradi6
native/build/conradi6
native/build/conradi6 --center 0.3 -0.6 --span 5 --snapshot conradi6.png
```

The window, the renderer and the common options come from
[`../common/`](../common/), as for the other Metal programs.

## Keys

The keys work differently in this program:

| Key | Action |
|---|---|
| `F` | Colour by `t₁`, by `t₂`, or monochrome |
| `C` | Paper or dark background (`--colors greenpink` starts dark) |
| `[` / `]` | Exposure; k scales with the cube of the contour density |
| `M` | No effect |

The title bar shows ρ at the cursor and its number of preimages.

`I` makes three checks:

- the baked polynomials against direct 6×6 determinants, up to |λ| = 21;
- the eigenvalues of `A(t₁, t₂)` at random parameters (Aberth's method);
- that the inversion recovers those parameters.

`--verify-gpu` compares the GPU density at the pixel centre with the CPU in both
precisions.
