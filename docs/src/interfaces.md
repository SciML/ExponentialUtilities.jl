# Matrix-Free Operator Interface

The Krylov-vector APIs accept matrix-free linear operators. This is an
extension interface for callers implementing their own operator type; it is
not necessary to subtype an ExponentialUtilities type.

## Required operations

For an operator `A` and vector `x`, implement these generic Julia and
LinearAlgebra interfaces in the module that owns the operator type:

  - `Base.eltype(A)`, returning the scalar type produced by `A`.
  - `Base.size(A, dim)`, with a square operator shape. `size(A, 1)` must equal
    the length of vectors accepted by `A`.
  - `LinearAlgebra.mul!(y, A, x)`, overwriting `y` with `A * x`. It must accept
    vectors with the promoted element type used by the Krylov basis and return
    `y`. It must not mutate `A` or `x`, and it must support `y` and `x` being
    distinct views into Krylov-basis storage.

The same operator can be passed to `arnoldi`, `expv`, `phiv`,
`expv_timestep`, and `phiv_timestep`. The methods do not require indexing or
materializing a matrix. See [Starting and output vectors](@ref) below for the
requirements on the starting vector `b` and output vector `w`.

With `reorth = true`, Arnoldi and Lanczos pass ordinary basis vectors to
matrix-free operators. Reorthogonalization cannot recover components that
underflow inside `mul!`. Only dense `Matrix`, vector-backed `Diagonal`,
`SparseMatrixCSC`, and GPU matrices with the same element type as the basis
can retry a product with a scaled input. Wrappers such as `Hermitian` and
`Symmetric` use the ordinary product, even when they wrap a dense matrix.

## Optional operations

`LinearAlgebra.ishermitian(A)` selects the Lanczos path when it returns `true`.
Only report `true` when the operator is Hermitian for the scalar product used
by `mul!`; an incorrect answer invalidates the approximation. If this method is
not defined, pass `ishermitian = false` or `true` explicitly.

`LinearAlgebra.opnorm(A, p)` is optional. `arnoldi`, `expv`, and `phiv` accept
an `opnorm` keyword instead, which may be a scalar bound or callable
`opnorm(A, p)`. The adaptive timestep APIs estimate their default scale from
the Arnoldi Hessenberg and therefore do not call `opnorm(A, Inf)` unless an
`opnorm` override is supplied.

## Starting and output vectors

The starting vector `b` does not have to be an `AbstractVector` for `arnoldi`,
`arnoldi!`, `lanczos!`, `expv(t, Ks)`, or `expv(t, A, b)` in the default
`:happy_breakdown` mode. The methods required depend on the entry point.

### Starting vector `b`

For `arnoldi(A, b; ...)` (with `T = promote_type(eltype(A), eltype(b))` and
`n = length(b)`), `b` must implement:

  - `Base.eltype(b)`
  - `Base.length(b)` (equal to `size(A, 1)` and `size(A, 2)`)
  - `LinearAlgebra.norm(b)` (convertible to `real(T)`)
  - `Base.similar(b, T, (n, m + 1))`, returning an `AbstractMatrix{T}` (stored
    in `KrylovSubspace.V`, which constrains `VType <: AbstractMatrix{T}`)
  - Copying `b` into the first column of `V`:
      + When `ArrayInterface.fast_scalar_indexing(V)` is `true` (CPU storage),
        `Base.eachindex(b)` and `Base.getindex(b, i)` for each index yielded by
        `eachindex(b)` (which must be valid row indices of `V`).
      + When `ArrayInterface.fast_scalar_indexing(V)` is `false` (for example,
        GPU or other non-scalar-indexing storage), broadcasting against a column
        view of `V` (`@views V[:, 1] .= b .* invbeta`).

The in-place constructors `arnoldi!(Ks, A, b; ...)` and
`lanczos!(Ks, A, b; ...)` (for non-augmented `b`) do not call `eltype(b)` or
`similar(b, ...)`. They require only `Base.length(b)` and, when `init == 0`,
`LinearAlgebra.norm(b)` plus the copy operation above.

### Output vector `w`

The built-in `expv!(w, t, Ks; ...)` methods dispatch on `w::AbstractVector`
(`w::AbstractVector{<:Complex}` when `t::Complex`; GPU specializations dispatch
on `GPUArraysCore.AbstractGPUVector`). They require `w` to support:

  - `Base.length(w)` (equal to `size(getV(Ks), 1)`)
  - Broadcast assignment `w .= false` (used when `iszero(Ks.beta)`)
  - `LinearAlgebra.mul!(w, Vm, v)`, where `Vm = @view(V[:, 1:m])` and `v` is an
    `AbstractVector` of length `m` (a `Vector`, a column view such as
    `@view(expH[:, 1])` or `@view(expcol[1:m])`, or
    `compatible_multiplicative_operand(V, expHe)` for complex `t`)
  - `LinearAlgebra.lmul!(beta, w)`, where `beta = Ks.beta`

### Out-of-place `expv`

  - `expv(t, A, b; mode = :happy_breakdown)` builds `Ks = arnoldi(A, b; ...)`,
    allocates `w = similar(b, promote_type(typeof(t), eltype(A), eltype(b)))`,
    and calls `expv!(w, t, Ks; ...)`. Therefore `similar(b, T)` must return an
    `AbstractVector` (`AbstractVector{<:Complex}` for complex `t`) satisfying
    the `expv!` requirements above, unless the caller defines a custom
    `expv!(w, t, Ks; ...)` method for that return type.
  - `expv(t, Ks; ...)` always allocates a `Vector{promote_type(typeof(t), T)}`
    (where `T` is the element type of `Ks.V`), regardless of the type of `b`
    used to construct `Ks`.

### Entry points requiring `AbstractVector`

Some entry points restrict `b` directly to `AbstractVector`:

  - `expv(t, A, b; mode = :error_estimate)` requires `b::AbstractArray` to build
    the subspace and dispatches to
    `expv!(w::AbstractVector{T}, t::Number, A, b::AbstractVector{T}, Ks::KrylovSubspace{T, B, B}, cache)`
    where `T = promote_type(typeof(t), eltype(A), eltype(b))`. Both `b` and
    `similar(b, T)` must be `AbstractVector{T}` (matching the promoted element
    type `T`), and `b` must support `norm(b)` and broadcasting
    `@. V[:, 1] = b / Ks.beta`.
  - `expv_timestep` and `expv_timestep!` dispatch on `b::AbstractVector{T}` and
    `u::AbstractVector{T}` (or `U::AbstractMatrix{T}`). `expv_timestep`
    allocates `similar(b, size(A, 1))` for scalar `t` and
    `similar(b, size(A, 1), length(ts))` for vector `ts`.

## Example

```@example matrixfree
using ExponentialUtilities, LinearAlgebra

module MatrixFreeExample
using LinearAlgebra
export Operator

struct Operator{T, M <: AbstractMatrix{T}}
    data::M
end

Base.size(A::Operator, dim::Integer) = size(A.data, dim)
Base.eltype(::Operator{T}) where {T} = T
LinearAlgebra.mul!(y, A::Operator, x) = mul!(y, A.data, x)
LinearAlgebra.ishermitian(A::Operator) = ishermitian(A.data)
end

A = MatrixFreeExample.Operator([-1.0 1.0; 0.0 -2.0])
b = [1.0, 0.0]
expv(0.1, A, b; m = 2)
```
