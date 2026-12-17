# Arnoldi/Lanczos iteration algorithms (with custom IOP)

#######################################
# Output type/cache
"""
    KrylovSubspace{T}(n, [maxiter = 30]) -> Ks
    KrylovSubspace{T, U, VType}(n, [maxiter = 30]) -> Ks

Construct an uninitialized Krylov subspace to be filled by [`arnoldi!`](@ref)
or [`lanczos!`](@ref).

# Arguments

  - `T`: element type of the Krylov basis.
  - `U`: element type of the Hessenberg matrix. Use `real(T)` for a Hermitian
    problem.
  - `VType`: matrix storage type for the basis. It must support
    `VType(undef, rows, columns)`; choose a GPU-backed matrix type for GPU
    vectors.
  - `n`: dimension of the operator domain.
  - `maxiter`: maximum Krylov dimension, defaulting to `30`.
  - `augmented`: number of rows reserved for an augmented operator, defaulting
    to `0`.

# Fields

  - `m`: current Krylov dimension. It can be smaller than `maxiter` after a
    happy breakdown.
  - `maxiter`: allocated maximum Krylov dimension.
  - `augmented`: number of augmented rows.
  - `beta`: norm of the starting vector from the last factorization.
  - `wasbreakdown`: whether the last factorization ended in a happy breakdown.
  - `V`: orthonormal Krylov basis storage.
  - `H`: Hessenberg or tridiagonal recurrence-coefficient storage.

# Returns

An uninitialized `KrylovSubspace`. Call `arnoldi!` or `lanczos!` before using
its basis or coefficients.

# Examples

```julia
A = [-2.0 1.0; 1.0 -2.0]
b = [1.0, 0.0]
Ks = KrylovSubspace{Float64}(length(b), 2)
arnoldi!(Ks, A, b)
```
"""
mutable struct KrylovSubspace{
        T, U, B, VType <: AbstractMatrix{T},
        HType <: AbstractMatrix{U},
    }
    m::Int             # subspace dimension
    maxiter::Int       # maximum allowed subspace size
    augmented::Int     # length of the augmented part
    beta::B            # norm(b,2)
    wasbreakdown::Bool # Did a happy breakdown occur?
    V::VType  # orthonormal bases
    H::HType  # Gram-Schmidt coefficients (real for Hermitian matrices)
end

function KrylovSubspace{T, U, VType}(
        n::Integer, maxiter::Integer = 30,
        augmented::Integer = false
    ) where {T, U, VType <: AbstractMatrix{T}}
    V = VType(undef, n + augmented, maxiter + 1)
    H = fill(zero(U), maxiter + 1, maxiter + !iszero(augmented))
    return KrylovSubspace{T, U, real(T), VType, Matrix{U}}(
        maxiter, maxiter, augmented,
        zero(real(T)), false, V, H
    )
end

KrylovSubspace{T}(args...) where {T} = KrylovSubspace{T, T}(args...)
KrylovSubspace{T, U}(args...) where {T, U} = KrylovSubspace{T, U, Matrix{T}}(args...)

# Build a subspace whose basis matches the storage of `prototype`, so a device-backed
# input keeps its array type instead of silently falling back to a host `Matrix`.
function _krylov_subspace(
        prototype::AbstractArray, ::Type{T}, ::Type{U},
        n::Integer, maxiter::Integer, augmented::Integer = false
    ) where {T, U}
    V = similar(prototype, T, (n + augmented, maxiter + 1))
    H = fill(zero(U), maxiter + 1, maxiter + !iszero(augmented))
    return KrylovSubspace{T, U, real(T), typeof(V), Matrix{U}}(
        maxiter, maxiter, augmented, zero(real(T)), false, V, H
    )
end

getV(Ks::KrylovSubspace) = @view(Ks.V[:, 1:(Ks.m + 1)])
getH(Ks::KrylovSubspace) = @view(Ks.H[1:(Ks.m + 1), 1:(Ks.m + !iszero(Ks.augmented))])
function Base.resize!(Ks::KrylovSubspace{T, U}, maxiter::Integer) where {T, U}
    isaugmented = !iszero(Ks.augmented)
    V = similar(Ks.V, T, (size(Ks.V, 1), maxiter + 1))
    H = similar(Ks.H, U, (maxiter + 1, maxiter + isaugmented))
    fill!(H, zero(U))
    if isaugmented
        copyto!(@view(V[axes(Ks.V)...]), Ks.V)
        copyto!(@view(H[axes(Ks.H)...]), Ks.H)
    end
    Ks.V = V
    Ks.H = H
    Ks.m = Ks.maxiter = maxiter
    return Ks
end
function Base.show(io::IO, ::MIME"text/plain", Ks::KrylovSubspace)
    io′ = IOContext(io, :limit => true, :displaysize => 3 .* displaysize(io) .÷ 7)
    println(io, "$(Ks.m)-dimensional Krylov subspace with fields")
    println(io, "beta: $(Ks.beta)")
    println(io, "V:")
    show(io′, "text/plain", getV(Ks))
    println(io)
    println(io, "H:")
    return show(io′, "text/plain", getH(Ks))
end

#######################################
# Arnoldi/Lanczos with custom IOP
## High-level interface
"""
    arnoldi(A,b[;m,tol,opnorm,iop,reorth]) -> Ks

Perform Arnoldi iterations to obtain the Krylov subspace ``K_m(A, b)``.

# Arguments

  - `A`: a square matrix or a matrix-free operator satisfying the
    Matrix-Free Operator Interface page in the manual.
  - `b`: starting vector.

# Keywords

  - `m`: requested Krylov dimension, default `min(30, size(A, 1))`.
  - `ishermitian`: select Lanczos for a Hermitian operator; defaults to
    `LinearAlgebra.ishermitian(A)`.
  - Additional keywords are forwarded to [`arnoldi!`](@ref), including `tol`,
    `iop`, `opnorm`, and `reorth`. (`reorth` is also forwarded by
    [`expv`](@ref) in `:happy_breakdown` mode and [`phiv`](@ref), but not
    by `:error_estimate`, [`expv_timestep`](@ref)/[`phiv_timestep`](@ref),
    or [`kiops`](@ref).)

# Returns

A populated [`KrylovSubspace`](@ref). Its `m` can be smaller than requested
after a happy breakdown.

# Examples

```julia
A = [-2.0 1.0; 0.0 -1.0]
b = [1.0, 0.0]
Ks = arnoldi(A, b; m = 2)
```

The first `m + 1` columns of `Ks.V` and the leading `(m + 1)` by `m` block of
`Ks.H` are related by the recurrence formula

```
v_1=b,\\quad Av_j = \\sum_{i=1}^{j+1}h_{ij}v_i\\quad(j = 1,2,\\ldots,m)
```

`iop` determines the length of the incomplete orthogonalization procedure [^1].
The default value of 0 indicates full Arnoldi. For symmetric/Hermitian `A`,
`iop` will be ignored and the Lanczos algorithm will be used instead.

Refer to `KrylovSubspace` for more information regarding the output.

Happy-breakdown occurs whenever the unnormalized residual norm `β` satisfies
`β < tol` or `iszero(β)`; in this case, `Ks.wasbreakdown` is `true` and the
resulting dimension `Ks.m` may be smaller than `m`.

[^1]: Koskela, A. (2015). Approximating the matrix exponential of an
    advection-diffusion operator using the incomplete orthogonalization method. In
    Numerical Mathematics and Advanced Applications-ENUMATH 2013 (pp. 345-353).
    Springer, Cham.
"""
function arnoldi(
        A, b; m = min(30, size(A, 1)), ishermitian = LinearAlgebra.ishermitian(A),
        kwargs...
    )
    TA, Tb = eltype(A), eltype(b)
    T = promote_type(TA, Tb)
    n = length(b)
    U = ishermitian ? real(T) : T

    # V stores the Krylov vectors
    V = similar(b, T, (n, m + 1))
    # H is a small dense array in tridiagonal form
    H = zeros(U, (m + 1, m))

    Ks = KrylovSubspace{T, U, real(T), typeof(V), typeof(H)}(
        m, m, false, zero(real(T)), false, V, H
    )

    return arnoldi!(Ks, A, b; m = m, ishermitian = ishermitian, kwargs...)
end

## Low-level interface
@inline function applyA!(y, A, x, V, j, n, p)
    # We cannot add `@inbounds` to `mul!`, because it is provided by the user.
    mul!(y, A, x)
    return
end

# augmented
# split augmented V? so this runs on GPU
@inline function applyA!(y, A::Tuple, x, V, j, n, p)
    A, B = A
    @inbounds begin
        # V[1:n, j + 1] = A * @view(V[1:n, j]) + B * @view(V[n+1:n+p, j])
        mul!(@view(V[1:n, j + 1]), A, @view(V[1:n, j]))

        mul!(@view(V[1:n, j + 1]), B, @view(V[(n + 1):(n + p), j]), true, true)
        copyto!(@view(V[(n + 1):(n + p - 1), j + 1]), @view(V[(n + 2):(n + p), j]))
        V[end, j + 1] = 0
    end
    return
end

function checkdims(A, b, V)
    isaugmented = b isa Tuple # isaugmented
    if isaugmented
        b′, b_aug = b
        n, p = length(b′), length(b_aug)
        _A = first(A)
    else
        n, p = size(V, 1), 0
        _A, b′, b_aug = A, b, nothing
    end
    length(b′) == size(_A, 1) == size(_A, 2) == size(V, 1) - p ||
        throw(DimensionMismatch("length(b′) [$(length(b′))] == size(_A,1) [$(size(_A, 1))] == size(_A,2) [$(size(_A, 2))] == size(V, 1)-p [$(size(V, 1) - p)] doesn't hold"))
    return b′, b_aug, n, p
end

##############################
# Utilities
##############################
"""
    firststep!(Ks, V, H, b) -> nothing

Compute the first step of Arnoldi or Lanczos iteration.
"""
function firststep!(Ks::KrylovSubspace, V, H, b)
    return @inbounds begin
        fill!(H, zero(eltype(H)))
        Ks.beta = norm(b)
        if !iszero(Ks.beta)
            invbeta = inv(Ks.beta)
            if fast_scalar_indexing(V)
                # Explicit loop rather than `@. V[:, 1] = b / Ks.beta`: the column
                # `view(V, :, 1)` the broadcast would materialize does not elide,
                # allocating a SubArray on every arnoldi! call. Scalar indexing is
                # only valid where it is fast (CPU arrays).
                for i in eachindex(b)
                    V[i, 1] = b[i] * invbeta
                end
            else
                # GPU / non-scalar-indexing arrays: broadcast into the column.
                @views V[:, 1] .= b .* invbeta
            end
        end
    end
end

"""
    firststep!(Ks, V, H, b, b_aug, t, mu, l) -> nothing

Compute the first step of Arnoldi or Lanczos iteration of augmented system.
"""
function firststep!(Ks::KrylovSubspace, V, H, b, b_aug, t, mu, l)
    return @inbounds begin
        n, p = length(b), length(b_aug)
        map!(b_aug, 1:p) do k
            k == p && return mu
            i = p - k
            return t^i / factorial(i) * mu
        end

        # Initialize the matrices V and H
        fill!(H, 0)

        # Normalize initial vector (this norm is nonzero)
        bl = @view b[:, l]
        Ks.beta = beta = sqrt(bl'bl + b_aug'b_aug)

        if !iszero(Ks.beta)
            # The first Krylov basis vector
            @. V[1:n, 1] = bl / beta
            @. V[(n + 1):(n + p), 1] = b_aug / beta
        end
    end
end

##############################
# Arnoldi
##############################
const _ReorthReal = Union{Float16, Float32, Float64}
const _ReorthFloat = Union{
    Float16, Float32, Float64, ComplexF16, ComplexF32, ComplexF64,
}

# Exact power-of-two rescaling keeps `applyA!`, `dot`, `axpy!`, `norm`, and
# normalization away from subnormal underflow (and OpenBLAS `snrm2`/`dnrm2`
# underflow inaccuracy below ~sqrt(floatmin)) with zero rounding error, zero
# allocations, and full GPU compatibility.
@inline _reorth_scale_exp(::Type{Float64}) = 508
@inline _reorth_scale_exp(::Type{Float32}) = 60
@inline _reorth_scale_exp(::Type{Float16}) = 12

@inline function _needs_norm_rescale(β::R, n::Int) where {R <: _ReorthReal}
    thresh = min(oftype(β, 16 * sqrt(Float64(n) * Float64(floatmin(R)))), oftype(β, 0.25))
    return !iszero(β) && β < thresh
end
@inline _needs_norm_rescale(β, n::Int) = false

@inline function _rescale_up!(y::AbstractVector{T}, β, shift::Int) where {T}
    if T <: _ReorthFloat
        R = typeof(β)
        step = _reorth_scale_exp(R)
        max_shift = 4 * step
        s = ldexp(one(R), step)
        n = length(y)
        while shift < max_shift && _needs_norm_rescale(β, n)
            lmul!(s, y)
            shift += step
            β = norm(y)
        end
    end
    return β, shift
end

@inline function _scale_scalar(val, ::Type{R}, shift::Int) where {R <: _ReorthReal}
    shift == 0 && return val
    step = _reorth_scale_exp(R)
    rem = abs(shift)
    dir = shift > 0 ? 1 : -1
    while rem > 0
        chunk = min(rem, step)
        val *= ldexp(one(R), dir * chunk)
        rem -= chunk
    end
    return val
end
@inline _scale_scalar(val, ::Type, ::Int) = val

@inline _unscale_scalar(val, ::Type{R}, shift::Int) where {R} = _scale_scalar(val, R, -shift)

@inline function _min_nonzero_abs(y::AbstractVector{T}) where {T}
    R = real(T)
    m = zero(R)
    for val in y
        if T <: Complex
            ar = abs(real(val))
            if !iszero(ar) && (iszero(m) || ar < m)
                m = ar
            end
            ai = abs(imag(val))
            if !iszero(ai) && (iszero(m) || ai < m)
                m = ai
            end
        else
            a = abs(val)
            if !iszero(a) && (iszero(m) || a < m)
                m = a
            end
        end
    end
    return m
end

@inline function _applyA_rescaled!(y, A, x::AbstractVector{T}, V, j, n, p) where {T}
    applyA!(y, A, x, V, j, n, p)
    β = norm(y)
    if T <: _ReorthFloat
        R = typeof(β)
        if (iszero(β) || _needs_norm_rescale(β, length(y))) && norm(x) <= oftype(β, 2)
            s_exp = _reorth_scale_exp(R)
            s = ldexp(one(R), s_exp)
            invs = ldexp(one(R), -s_exp)
            lmul!(s, x)
            try
                applyA!(y, A, x, V, j, n, p)
            finally
                lmul!(invs, x)
            end
            β_try = norm(y)
            if iszero(β_try)
                return β_try, 0, true
            elseif isfinite(β_try)
                β_s, shift = _rescale_up!(y, β_try, s_exp)
                return β_s, shift, true
            else
                applyA!(y, A, x, V, j, n, p)
                β_s, shift = _rescale_up!(y, β, 0)
                return β_s, shift, true
            end
        end
        β_s, shift = _rescale_up!(y, β, 0)
        return β_s, shift, false
    end
    return β, 0, false
end

@inline function _try_rescaled_applyA!(
        y, A, x::AbstractVector{T}, V, j, n, p, β0
    ) where {T}
    if T <: _ReorthFloat && !iszero(β0) && isfinite(β0) && norm(x) <= oftype(β0, 2)
        R = typeof(β0)
        s_exp = min(_reorth_scale_exp(R), exponent(floatmax(R)) - 4 - exponent(β0))
        s_exp <= 0 && return 0, false
        s = ldexp(one(R), s_exp)
        invs = ldexp(one(R), -s_exp)
        lmul!(s, x)
        try
            applyA!(y, A, x, V, j, n, p)
        finally
            lmul!(invs, x)
        end
        if isfinite(norm(y))
            return s_exp, true
        else
            applyA!(y, A, x, V, j, n, p)
            return 0, true
        end
    end
    return 0, false
end

@inline function _arnoldi_init_project!(
        j::Integer, iop::Integer, V::AbstractMatrix{T}, H::AbstractMatrix{U},
        y::AbstractVector{T}, ::Type{R}, shift::Int
    ) where {T, U, R}
    @inbounds for i in max(1, j - iop + 1):j
        vi = @view(V[:, i])
        di = real(dot(vi, vi))
        α_s = iszero(di) ? zero(U) : coeff(U, dot(vi, y) / di)
        H[i, j] = _unscale_scalar(α_s, R, shift)
        axpy!(-α_s, vi, y)
    end
    return nothing
end

@inline function _lanczos_init_project!(
        j::Integer, V::AbstractMatrix{T}, u::AbstractVector{U}, v::AbstractVector{B},
        x::AbstractVector{T}, y::AbstractVector{T}, ::Type{R}, shift::Int
    ) where {B, T, U, R}
    dj = real(dot(x, x))
    α_s = iszero(dj) ? zero(U) : coeff(U, dot(x, y) / dj)
    u[j] = _unscale_scalar(α_s, R, shift)
    axpy!(-α_s, x, y)
    if j > 1
        vprev_s = _scale_scalar(v[j - 1], R, shift)
        axpy!(-vprev_s, @view(V[:, j - 1]), y)
    end
    return nothing
end

"""
    arnoldi_step!(j, iop, A, V, H, n = -1, p = -1; reorth = false)

Take the `j`'th step of the Arnoldi iteration.
"""
function arnoldi_step!(
        j::Integer, iop::Integer, A::AT,
        V::AbstractMatrix{T}, H::AbstractMatrix{U},
        n::Int = -1, p::Int = -1;
        reorth::Bool = false
    ) where {AT, T, U}
    x, y = @view(V[:, j]), @view(V[:, j + 1])
    if !reorth
        applyA!(y, A, x, V, j, n, p)

        # NOTE: H should always be Array
        # on CUDA, we prefer to perform dot
        # using CUBLAS and store the result in Array
        # since the size of H is rather small
        @inbounds for i in max(1, j - iop + 1):j
            α = H[i, j] = coeff(U, dot(@view(V[:, i]), y))
            axpy!(-α, @view(V[:, i]), y)
        end
        β = norm(y)
        H[j + 1, j] = β
        iszero(β) && return β
        @. y /= β
        return β
    end

    β0, shift, tried_rescale = _applyA_rescaled!(y, A, x, V, j, n, p)
    R = typeof(β0)
    m_floor = R === BigFloat ? _min_nonzero_abs(y) : zero(R)

    _arnoldi_init_project!(j, iop, V, H, y, R, shift)
    β_post = norm(y)
    if T <: _ReorthFloat && shift == 0 && !tried_rescale &&
            (iszero(β_post) || _needs_norm_rescale(β_post, length(y)))
        shift_new, did_retry = _try_rescaled_applyA!(y, A, x, V, j, n, p, β0)
        if did_retry
            shift = shift_new
            _arnoldi_init_project!(j, iop, V, H, y, R, shift)
            β_post = norm(y)
        end
    end
    if R === BigFloat
        m2 = _min_nonzero_abs(y)
        if !iszero(m2) && (iszero(m_floor) || m2 < m_floor)
            m_floor = m2
        end
    end
    β_s, shift = _rescale_up!(y, β_post, shift)
    if !iszero(β_s) && isfinite(β_s)
        η = oftype(β_s, 0.7071067811865476)
        collapse_thresh = R === BigFloat ? eps(R)^4 * m_floor : zero(R)
        while true
            β_prev = β_s
            @inbounds for i in max(1, j - iop + 1):j
                vi = @view(V[:, i])
                di = real(dot(vi, vi))
                α = iszero(di) ? zero(U) : coeff(U, dot(vi, y) / di)
                H[i, j] += _unscale_scalar(α, R, shift)
                axpy!(-α, vi, y)
            end
            β_s, shift_new = _rescale_up!(y, norm(y), shift)
            if shift_new > shift
                β_prev = _scale_scalar(β_prev, R, shift_new - shift)
                shift = shift_new
            end
            if iszero(β_s) || iszero(_unscale_scalar(β_s, R, shift)) ||
                    (R === BigFloat && β_s < collapse_thresh)
                fill!(y, zero(T))
                β_s = zero(β_s)
                break
            elseif !isfinite(β_s) || !(β_s < η * β_prev)
                break
            end
        end
    end
    β = _unscale_scalar(β_s, R, shift)
    H[j + 1, j] = β
    iszero(β) && return β
    @. y /= β_s
    return β
end

"""
    arnoldi!(Ks,A,b[;tol,m,opnorm,iop,init,reorth]) -> Ks

Populate an existing [`KrylovSubspace`](@ref) without allocating its basis.

# Arguments

  - `Ks`: reusable Krylov storage whose element and storage types must support
    `A` and `b`.
  - `A`: square matrix or matrix-free operator.
  - `b`: starting vector.

# Keywords

  - `tol`: happy-breakdown threshold, default `1e-7`.
  - `m`: requested Krylov dimension, bounded by `Ks.maxiter` unless the cache
    is resized.
  - `ishermitian`: select [`lanczos!`](@ref) for Hermitian operators; defaults to
    `false` for augmented operator tuples and `LinearAlgebra.ishermitian(A)`
    otherwise.
  - `iop`: incomplete-orthogonalization length; `0` performs full Arnoldi.
  - `init`, `t`, `mu`, `l`: advanced controls for continuing or augmented
    Krylov constructions.
  - `reorth`: perform adaptive DGKS reorthogonalization over the active `iop`
    window (or full reorthogonalization when dispatching to [`lanczos!`](@ref))
    before normalization, repeating passes when the residual norm drops
    significantly and treating subspace collapse as happy breakdown; defaults
    to `false`.

# Returns

The mutated `Ks`.

# Examples

```julia
A = [-2.0 1.0; 0.0 -1.0]
b = [1.0, 0.0]
Ks = KrylovSubspace{Float64}(length(b), 2)
arnoldi!(Ks, A, b; m = 2)
```
"""
function arnoldi!(
        Ks::KrylovSubspace{T1, U}, A::AT, b;
        tol::Real = 1.0e-7, m::Int = min(Ks.maxiter, size(A, 1)),
        ishermitian::Bool = !(A isa Tuple) && LinearAlgebra.ishermitian(A),
        opnorm = nothing, iop::Int = 0,
        init::Int = 0, t::Number = NaN, mu::Number = NaN,
        l::Int = -1,
        reorth::Bool = false
    ) where {T1 <: Number, U <: Number, AT}
    Ks.wasbreakdown = false

    ishermitian &&
        return lanczos!(
        Ks, A, b; tol = tol, m = m, init = init, t = t, mu = mu, l = l,
        reorth = reorth
    )
    m > Ks.maxiter ? resize!(Ks, m) : Ks.m = m # might change if happy-breakdown occurs
    @inbounds V, H = getV(Ks), getH(Ks)
    b′, b_aug, n, p = checkdims(A, b, V)
    if iszero(init)
        isaugmented = AT <: Tuple
        isaugmented ? firststep!(Ks::KrylovSubspace, V, H, b′, b_aug, t, mu, l) :
            firststep!(Ks::KrylovSubspace, V, H, b)
        init = 1
    end
    iszero(Ks.beta) && return Ks
    iszero(iop) && (iop = m)
    for j in init:m
        beta = arnoldi_step!(j, iop, A, V, H, n, p; reorth = reorth)
        if beta < tol || iszero(beta) # happy-breakdown
            Ks.m = j
            Ks.wasbreakdown = true
            break
        end
    end
    return Ks
end

##############################
# Lanczos
##############################

"""
    lanczos_step!(j, A, V, u, v, n = -1, p = -1; reorth = false)

Take the `j`'th step of the Lanczos iteration.
"""
function lanczos_step!(
        j::Integer, A,
        V::AbstractMatrix{T},
        u::AbstractVector{U},
        v::AbstractVector{B},
        n::Int = -1, p::Int = -1;
        reorth::Bool = false
    ) where {B, T, U}
    x, y = @view(V[:, j]), @view(V[:, j + 1])
    if !reorth
        applyA!(y, A, x, V, j, n, p)
        α = u[j] = coeff(U, dot(x, y))
        axpy!(-α, x, y)
        j > 1 && axpy!(-v[j - 1], @view(V[:, j - 1]), y)
        β = norm(y)
        v[j] = β
        iszero(β) && return β
        @. y /= β
        return β
    end

    β0, shift, tried_rescale = _applyA_rescaled!(y, A, x, V, j, n, p)
    R = typeof(β0)
    m_floor = R === BigFloat ? _min_nonzero_abs(y) : zero(R)

    _lanczos_init_project!(j, V, u, v, x, y, R, shift)
    β_post = norm(y)
    if T <: _ReorthFloat && shift == 0 && !tried_rescale &&
            (iszero(β_post) || _needs_norm_rescale(β_post, length(y)))
        shift_new, did_retry = _try_rescaled_applyA!(y, A, x, V, j, n, p, β0)
        if did_retry
            shift = shift_new
            _lanczos_init_project!(j, V, u, v, x, y, R, shift)
            β_post = norm(y)
        end
    end
    if R === BigFloat
        m2 = _min_nonzero_abs(y)
        if !iszero(m2) && (iszero(m_floor) || m2 < m_floor)
            m_floor = m2
        end
    end
    β_s, shift = _rescale_up!(y, β_post, shift)
    if !iszero(β_s) && isfinite(β_s)
        η = oftype(β_s, 0.7071067811865476)
        collapse_thresh = R === BigFloat ? eps(R)^4 * m_floor : zero(R)
        while true
            β_prev = β_s
            @inbounds for i in 1:j
                vi = @view(V[:, i])
                di = real(dot(vi, vi))
                c = iszero(di) ? zero(T) : dot(vi, y) / di
                if i == j
                    u[j] += coeff(U, _unscale_scalar(c, R, shift))
                end
                axpy!(-c, vi, y)
            end
            β_s, shift_new = _rescale_up!(y, norm(y), shift)
            if shift_new > shift
                β_prev = _scale_scalar(β_prev, R, shift_new - shift)
                shift = shift_new
            end
            if iszero(β_s) || iszero(_unscale_scalar(β_s, R, shift)) ||
                    (R === BigFloat && β_s < collapse_thresh)
                fill!(y, zero(T))
                β_s = zero(β_s)
                break
            elseif !isfinite(β_s) || !(β_s < η * β_prev)
                break
            end
        end
    end
    β = _unscale_scalar(β_s, R, shift)
    v[j] = β
    iszero(β) && return β
    @. y /= β_s
    return β
end

"""
    coeff(::Type, α)

Helper functions that returns the real part if that is what is
required (for Hermitian matrices), otherwise returns the value
as-is.
"""
coeff(::Type{T}, α::T) where {T} = α
coeff(::Type{U}, α::T) where {U <: Real, T <: Complex} = real(α)

"""
    realview(::Type, V) -> real view of `V`
"""
function realview(::Type{R}, V::AbstractVector{C}) where {R, C <: Complex}
    return @view(reinterpret(R, V)[1:2:end])
end
realview(::Type{R}, V::AbstractVector{R}) where {R} = V

"""
    lanczos!(Ks,A,b[;tol,m,opnorm,reorth]) -> Ks

Populate an existing [`KrylovSubspace`](@ref) with the Lanczos recurrence for
a Hermitian operator.

# Arguments

  - `Ks`: reusable Krylov storage with real-valued Hessenberg coefficients.
  - `A`: Hermitian matrix or matrix-free operator.
  - `b`: starting vector.

# Keywords

`tol`, `m`, `opnorm`, `init`, `t`, `mu`, and `l` have the same role as for
[`arnoldi!`](@ref). Set `reorth = true` to perform adaptive DGKS full reorthogonalization against
all previous basis vectors before normalization, repeating passes when the
residual norm drops significantly and treating subspace collapse as happy
breakdown (defaults to `false`).
Call this only when `A` is Hermitian for the scalar product implemented by
`mul!`. `reorth = true` is not supported for non-Hermitian augmented operator
tuples.

# Returns

The mutated `Ks`.

# Examples

```julia
using LinearAlgebra

A = Hermitian([-2.0 1.0; 1.0 -2.0])
b = [1.0, 0.0]
Ks = KrylovSubspace{Float64, Float64}(length(b), 2)
lanczos!(Ks, A, b; m = 2)
```
"""
function lanczos!(
        Ks::KrylovSubspace{T1, U, B}, A::AT, b;
        tol = 1.0e-7, m = min(Ks.maxiter, size(A, 1)),
        opnorm = nothing,
        init::Int = 0, t::Number = NaN, mu::Number = NaN,
        l::Int = -1,
        reorth::Bool = false
    ) where {T1 <: Number, U <: Number, B, AT}
    reorth && AT <: Tuple && throw(
        ArgumentError(
            "Lanczos reorthogonalization is not supported for augmented operators; call `arnoldi!` with `ishermitian = false`"
        )
    )
    Ks.wasbreakdown = false

    m > Ks.maxiter ? resize!(Ks, m) : Ks.m = m # might change if happy-breakdown occurs
    @inbounds V, H = getV(Ks), getH(Ks)
    b′, b_aug, n, p = checkdims(A, b, V)
    if iszero(init)
        isaugmented = AT <: Tuple
        isaugmented ? firststep!(Ks::KrylovSubspace, V, H, b′, b_aug, t, mu, l) :
            firststep!(Ks::KrylovSubspace, V, H, b)
        init = 1
    end
    iszero(Ks.beta) && return Ks
    @inbounds begin
        u = @diagview(H)
        # `v` is always real, even though `u` may (in general) be complex.
        v = realview(B, @diagview(H, -1))
    end
    for j in 1:m
        beta = lanczos_step!(j, A, V, u, v, n, p; reorth = reorth)
        if beta < tol || iszero(beta)
            # happy-breakdown
            Ks.m = j
            Ks.wasbreakdown = true
            break
        end
    end
    @inbounds copyto!(@diagview(H, 1), @view(v[1:(end - 1)]))
    return Ks
end
