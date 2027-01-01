using Test, LinearAlgebra, Random, SparseArrays, ExponentialUtilities
using ExponentialUtilities: getH, getV, exponential!, ExpMethodNative,
    ExpMethodDiagonalization, ExpMethodHigham2005, ExpMethodGeneric,
    ExpMethodHigham2005Base, alloc_mem
using ForwardDiff, StaticArrays, DoubleFloats, FixedSizeArrays
using GenericSchur
using JLArrays

@testset "alloc_mem public API" begin
    A = [1.0 0.0; 0.0 1.0]
    @test ExponentialUtilities.alloc_mem(A, ExpMethodGeneric()) === nothing

    @static if isdefined(Base.Docs, :hasdoc)
        @test Base.Docs.hasdoc(ExponentialUtilities, :alloc_mem)
    else
        @test Base.Docs.doc(ExponentialUtilities, :alloc_mem) !== nothing
    end

    @static if isdefined(Base, :isexported)
        @test !Base.isexported(ExponentialUtilities, :alloc_mem)
    else
        @test :alloc_mem ∉ names(ExponentialUtilities)
    end

    @static if VERSION >= v"1.11.0-DEV.469"
        @test Base.ispublic(ExponentialUtilities, :alloc_mem)
    end
end

@testset "exp!" begin
    n = 100
    A1 = randn(n, n)
    expA1 = exp(A1)
    A2 = 0.5 * A1 / opnorm(A1, 1) # Test small norm as well
    expA2 = exp(A2)

    methodlist = [
        ExpMethodNative(),
        ExpMethodDiagonalization(),
        ExpMethodHigham2005(),
        ExpMethodHigham2005Base(),
        ExpMethodGeneric(),
    ]

    for m in methodlist
        @testset "$(typeof(m))" begin
            E1 = exponential!(copy(A1), m)
            @test E1 ≈ expA1
            E2 = exponential!(copy(A2), m)
            @test E2 ≈ expA2

            # With preallocation
            mem = alloc_mem(A1, m)
            E1 = exponential!(copy(A1), m, mem)
            @test E1 ≈ expA1
        end
    end
end

@testset "Exp generated" begin
    # Test all the cases for coverage of all generated code in exp
    method = ExpMethodHigham2005()
    A0 = [3.0 2.0; 0.0 1.0]
    A0 = A0 / opnorm(A0, 1)
    rhov = [0; 0.015; 0.25; 0.95; 2.1; 5.4]
    for s in 1:7
        push!(rhov, rhov[end] * 2)
    end
    for (i, _) in enumerate(rhov)
        if (i + 1 < size(rhov, 1))
            r = (rhov[i] + rhov[i + 1]) / 2
        else
            r = rhov[i] + 0.5
        end

        A = A0 * r
        expA = exp(A)
        A = exponential!(A, method)
        @test A ≈ expA
    end
end

@testset "ExpMethodHigham2005 picks the kernel for the norm" begin
    method = ExpMethodHigham2005(false)
    rho = ExponentialUtilities.RHO_V
    B = [0.5 0.25; -0.5 0.5]  # opnorm(r * B, 1) == r exactly
    for d in 1:4
        for r in (d == 1 ? 0.0 : rho[d - 1], prevfloat(rho[d]))
            A = r * B
            @test opnorm(A, 1) == r
            cache, _ = alloc_mem(A, method)
            @test exponential!(copy(A), method) ==
                ExponentialUtilities.exp_gen!(cache, copy(A), Val(d))
        end
    end
    # Degree 13 on 2^-s * A, squared s times, for nA in [rho[5] * 2^(s - 1), rho[5] * 2^s).
    # A rotation generator keeps exp(A) bounded at these norms.
    C = [0.0 1.0; -1.0 0.0]  # opnorm(r * C, 1) == r exactly
    for s in 0:12
        for r in (s == 0 ? rho[4] : ldexp(rho[5], s - 1), prevfloat(ldexp(rho[5], s)))
            A = r * C
            @test opnorm(A, 1) == r
            @test ExponentialUtilities.pade13_squarings(r) == s
            @test invoke(ExponentialUtilities.pade13_squarings, Tuple{Any}, r) == s
            cache, _ = alloc_mem(A, method)
            X = ExponentialUtilities.exp_gen!(cache, ldexp.(A, -s), Val(5))
            for _ in 1:s
                X = X * X
            end
            @test exponential!(copy(A), method) == X
        end
    end
end

@testset "ExpMethodHigham2005 accuracy at small norms" begin
    rng = Xoshiro(0)
    for r in (0.0, 0.01, 0.1, 0.5, 1.0, 3.0), _ in 1:5
        A = randn(rng, 6, 6)
        A *= r / opnorm(A, 1)
        expA = exp(A)
        @test exponential!(copy(A)) ≈ expA rtol = 5.0e-15
        @test exponential!(Float32.(A)) ≈ expA rtol = 2.0e-6
        @test exponential!(big.(A)) ≈ exponential!(big.(A), ExpMethodGeneric())
    end
end

@testset "ExpMethodHigham2005 picks the kernel for the balanced matrix" begin
    rng = Xoshiro(1)
    method = ExpMethodHigham2005(true)
    function kernel_choice(nA)
        d = findfirst(r -> nA < r, ExponentialUtilities.RHO_V)
        return d === nothing ?
            (d = 5, s = ExponentialUtilities.pade13_squarings(nA)) : (d = d, s = 0)
    end
    discriminates = false
    for _ in 1:10
        D = Diagonal(exp10.(2 .* randn(rng, 6)))
        A = D * (0.5 .* randn(rng, 6, 6)) / D
        cache, _ = alloc_mem(A, method)
        Ab, bal = GenericSchur.balance!(copy(A))
        # Dense matrices never permute under balancing, and bal.D holds powers
        # of two, so undoing the similarity is exact and `==` does not flake.
        @test bal.ilo == 1 && bal.ihi == size(A, 1)
        k = kernel_choice(opnorm(Ab, 1))
        X = k.s > 0 ?
            ExponentialUtilities.exp_pade13!(cache, Ab, k.s) :
            ExponentialUtilities.exp_gen!(cache, Ab, Val(k.d))
        @test exponential!(copy(A), method) == Diagonal(bal.D) * X / Diagonal(bal.D)
        # measured normwise noise floor ~7e-15 on these draws, so 1e-13 keeps >10x margin
        @test exponential!(copy(A), method) ≈ exp(A) rtol = 1.0e-13
        discriminates |= kernel_choice(opnorm(A, 1)) != k
    end
    @test discriminates
end

@testset "ExpMethodHigham2005 at norms beyond 2^8 * 5.4" begin
    @test exponential!(fill(-1.0e10, 1, 1)) == fill(0.0, 1, 1)
    rng = Xoshiro(2)
    for r in (2.0e3, 1.0e4, 1.0e5), _ in 1:3
        A = randn(rng, 6, 6)
        A = (A - A') / 2  # exp(A) is orthogonal, so it stays representable
        A *= r / opnorm(A, 1)
        @test exponential!(copy(A)) ≈ exp(A) rtol = 1.0e-10
    end
end

#
#@testset "Exp" begin
#    n = 100
#    A = randn(n, n)
#    expA = exp(A)
#    exponential!(A)
#    @test A ≈ expA
#    A2 = randn(n, n)
#    A2 ./= opnorm(A2, 1) # test for small opnorm
#    expA2 = exp(A2)
#    exponential!(A2)
#    @test A2 ≈ expA2
#
#
#
exp_generic(A) = exponential!(copy(A), ExpMethodGeneric())
@testset "exponential leaves its input unchanged" begin
    A = [0.1 0.4 -0.2; 0.3 -0.5 0.1; 0.0 0.2 0.3]
    A0 = copy(A)
    @test exponential(A) ≈ exp(A0)
    @test exponential(A, ExpMethodGeneric()) ≈ exp(A0)
    @test exponential(A, ExpMethodHigham2005(), alloc_mem(A, ExpMethodHigham2005())) ≈ exp(A0)
    @test A == A0
    @test exponential(SMatrix{3, 3}(A)) ≈ exp(A0)
end
@testset "exp_generic" begin
    for n in [5, 10, 30, 50, 100, 500]
        M = rand(n, n)
        @test exp(M) ≈ exp_generic(M)

        M′ = M / 10opnorm(M, 1)
        @test exp(M′) ≈ exp_generic(M′)

        N = randn(n, n)
        @test exp(N) ≈ exp_generic(N)

        exp(n) ≈ exp_generic(n)
    end

    @testset "Inf" begin
        @test exp_generic(Inf) == Inf
        @test exp_generic(NaN) === NaN
        @test exp_generic(1.0e20) === Inf
        @test all(isinf, exp_generic([1 Inf; Inf 1]))
        @test all(isnan, exp_generic([1 Inf; Inf 0]))
        @test all(isnan, exp_generic([1 Inf 1 0; 1 1 1 1; 1 1 1 1; 1 1 1 1]))
    end
end

@testset "exponential! on immutable (static) matrices" begin
    for (n, T) in ((3, Float64), (4, Float64), (3, Float32), (4, Float32))
        A = rand(SMatrix{n, n, T})
        E = exponential!(A)
        @test E isa SMatrix{n, n}
        @test E ≈ exp(Matrix(A))
        @test !any(isnan, E)

        J = ForwardDiff.jacobian(exponential!, A)
        Jref = ForwardDiff.jacobian(exp_generic, Matrix(A))
        @test !any(isnan, J)
        # ForwardDiff widens this Jacobian, but the balancing and Padé arithmetic
        # retain the static matrix's precision; use the primal type's bound.
        @test J ≈ Jref rtol = sqrt(eps(T))
    end
end

# Immutable array type; duals take the lu! fallback (#306)
@testset "ExpMethodHigham2005 on FixedSizeArrays" begin
    Random.seed!(306)
    A = 3 .* rand(4, 4) # needs squaring
    E = exponential!(FixedSizeMatrix(A))
    @test E isa FixedSizeMatrix{Float64}
    @test E ≈ exp(A)

    Jref = ForwardDiff.jacobian(exp_generic, A)
    for method in (ExpMethodHigham2005(true), ExpMethodHigham2005(false), ExpMethodHigham2005Base())
        J = ForwardDiff.jacobian(x -> exponential!(FixedSizeMatrix(x), method), A)
        @test J ≈ Jref
    end
end

@testset "Krylov products with ForwardDiff duals" begin
    v = [0.3, 0.7, -0.2]
    A = [0.1 0.2 0.0; 0.3 0.4 0.1; 0.0 0.2 -0.3]
    E(u) = exp_generic(reshape(u, 3, 3))
    Jref = ForwardDiff.jacobian(u -> E(u) * v, vec(A))
    @test ForwardDiff.jacobian(u -> expv(1.0, reshape(u, 3, 3), v), vec(A)) ≈ Jref
    # p * S keeps the Hessenberg exactly Hermitian, partials included, which reaches the eigen path
    S = [-1.0 0.3 0.0; 0.3 -0.5 0.2; 0.0 0.2 -0.8]
    dref = ForwardDiff.derivative(p -> exp_generic(p * S) * v, 0.7)
    @test ForwardDiff.derivative(p -> expv(1.0, p * S, v), 0.7) ≈ dref
    # `using DoubleFloats` above loads GenericLinearAlgebra's `eigen!` for duals, so the
    # same derivative is checked in a process without it.
    code = """
    using ExponentialUtilities, ForwardDiff
    S = [-1.0 0.3 0.0; 0.3 -0.5 0.2; 0.0 0.2 -0.8]
    print(repr(ForwardDiff.derivative(p -> expv(1.0, p * S, [0.3, 0.7, -0.2]), 0.7)))
    """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $code`
    @test eval(Meta.parse(readchomp(cmd))) ≈ dref
    Jref = ForwardDiff.jacobian(u -> reshape(u, 3, 3) \ ((E(u) - I) * v), vec(A))
    @test ForwardDiff.jacobian(u -> phiv(1.0, reshape(u, 3, 3), v, 1)[:, 2], vec(A)) ≈ Jref
    # the output takes the promoted type, so a complex t with a real b works too
    @test phiv(0.1im, A, v, 1)[:, 1] ≈ exp(0.1im * A) * v
    Ab, vb = big.(A), big.(v)
    @test expv(big(1.0), Ab, vb) ≈ exp_generic(Ab) * vb
    @test phiv(big(1.0), Ab, vb, 1)[:, 2] ≈ Ab \ ((exp_generic(Ab) - I) * vb)
end

@testset "ExpMethodGeneric preserves element type (immutable matrices)" begin
    # https://discourse.julialang.org/t/137880 : ExpMethodGeneric silently promoted
    # Float32 static matrices to Float64. The (13,13) Padé path must keep the input type.
    for (n, T) in ((2, Float32), (3, Float32), (2, Float64), (3, Float64))
        A = rand(SMatrix{n, n, T})
        E = exponential!(A, ExpMethodGeneric())
        @test E isa SMatrix{n, n, T}
        @test Float64.(E) ≈ exp(Float64.(Matrix(A))) rtol = sqrt(eps(T))

        J = ForwardDiff.jacobian(x -> exponential!(x, ExpMethodGeneric()), A)
        @test eltype(J) === T
    end

    # ComplexF32 must stay ComplexF32
    Ac = rand(SMatrix{2, 2, ComplexF32})
    @test exponential!(Ac, ExpMethodGeneric()) isa SMatrix{2, 2, ComplexF32}

    # Scalar path likewise preserves precision
    @test exponential!(0.5f0, ExpMethodGeneric()) isa Float32
    @test ForwardDiff.derivative(x -> exponential!(x, ExpMethodGeneric()), 0.3f0) isa Float32

    # The (13,13) Padé coefficients are exact rationals, so an immutable Double64 matrix
    # must reach full Double64 accuracy. Hardcoded Float64 coefficients capped this at
    # eps(Float64) (~1e-16); with exact rationals it reaches eps(Double64) (~5e-32).
    Ad = SMatrix{2, 2, Double64}(
        Double64(9 // 10), Double64(2 // 10),
        Double64(3 // 10), Double64(7 // 10)
    )
    Rd = exponential!(Ad, ExpMethodGeneric())
    setprecision(BigFloat, 300) do
        Ab = BigFloat[9 // 10 3 // 10; 2 // 10 7 // 10]
        sc = Ab ./ BigFloat(2)^50
        ref = sum(sc^n / factorial(big(n)) for n in 0:80)
        for _ in 1:50
            ref = ref * ref
        end
        @test maximum(abs.(BigFloat.(Rd) .- ref)) < 1.0e-28
    end
end

@testset "exponential! sparse" begin
    A = sparse([1, 2, 1], [2, 1, 1], [1.0, 2.0, 3.0])
    @test_throws ErrorException exponential!(A)
end

@testset "Issue 41" begin
    @test ForwardDiff.derivative(exp_generic, 0.1) ≈ exp_generic(0.1) atol = 1.0e-15
end

@testset "Issue 42" begin
    @test exp_generic(0.0) == 1
    @test ForwardDiff.derivative(exp_generic, 0.0) == 1
    @test ForwardDiff.derivative(t -> ForwardDiff.derivative(exp_generic, t), 0.0) == 1
end

@testset "Issue 143" begin
    ts = collect(0:0.1:1)

    out = Pipe()
    res = redirect_stdout(out) do
        expv_timestep(ts, reshape([1], (1, 1)), [1.0]; verbose = true)
    end
    close(Base.pipe_writer(out))

    @test occursin("Completed after 1 time step(s)", read(out, String))

    @test vec(res) ≈ exp.(ts)
end

@testset "Issue 44 - BigFloat precision" begin
    using ExponentialUtilities: pade_order_for_type

    # Test that pade_order_for_type returns reasonable values
    @test pade_order_for_type(Float64) == 13
    @test pade_order_for_type(BigFloat) >= 24  # depends on precision

    # Test scalar BigFloat accuracy
    _x = range(-10, stop = 10, length = 50)
    bigfloat_x = big.(_x)
    max_err = maximum(
        abs,
        (x -> exp_generic(x) / exp(x) - 1).(bigfloat_x)
    ) / eps(BigFloat)
    @test max_err < 100  # Should be within ~100 eps

    # Test with different precisions
    for bits in [128, 256, 512]
        setprecision(bits) do
            x = big"0.5"
            result = exp_generic(x)
            exact = exp(x)
            rel_err = abs(result - exact) / exact
            @test rel_err < 100 * eps(BigFloat)
        end
    end
end

@testset "naive_matmul" begin
    A = Matrix(reshape((1.0:(23.0^2)) ./ 700, (23, 23)))
    @test exp_generic(A) ≈ exp(A)
    # FiniteDiff.finite_difference_gradient(sum ∘ exp, A)
    @test ForwardDiff.gradient(sum ∘ exp_generic, A) ≈
        [
        1057.6079767302406 1061.5362688188497 1065.4645657136762 1069.39286741472 1073.3211571002205 1077.249468413699 1081.1777677116343 1085.1060742188956 1089.0343494857439 1092.9626752178747 1096.890964903375 1100.8192569919843 1104.747561096137 1108.6758820220502 1112.6041596920072 1116.5324493775076 1120.460763094095 1124.3890623920304 1128.3173592868568 1132.245658584792 1136.173974704488 1140.1022643899885 1144.030546866163;
        1546.2686015296754 1551.8428067925008 1557.4170336833045 1562.9912269305864 1568.5654249840857 1574.1396398593458 1579.7138523314973 1585.2880503849965 1590.8622628571482 1596.4364681199734 1602.0106853983423 1607.584888258059 1613.159081505341 1618.7332915743837 1624.3075064496438 1629.881714115578 1635.455931393947 1641.0301270443374 1646.6043419195976 1652.1785327637708 1657.752740429705 1663.3269745298346 1668.9011653740079;
        2034.9292407477624 2042.1493471692606 2049.3694608000847 2056.5895816402353 2063.8097024803856 2071.02981611121 2078.2499273389253 2085.4700457759673 2092.6901642130088 2099.910270634507 2107.130393877766 2114.350493089938 2121.570616333197 2128.79073236713 2136.010845997954 2143.230966838105 2150.4510684533857 2157.6711844873184 2164.8913077305774 2172.1114261676194 2179.331554217096 2186.5516558323766 2193.771774269418;
        2523.5898631440887 2532.4558707242595 2541.3219119479522 2550.187929140558 2559.0539511393813 2567.9199659288784 2576.78599033081 2585.6520195389594 2594.518051150217 2603.384075552149 2612.2500975509724 2621.116121952904 2629.9821487579447 2638.848151531898 2647.7141975618083 2656.5802195606316 2665.446239156346 2674.3122491396257 2683.178283153992 2692.044300346598 2700.9103199423125 2709.776363569114 2718.642368746176;
        3012.2504783310887 3022.7624255196715 3033.27436309582 3043.786281447098 3054.298197395268 3064.8101421807423 3075.3220869662164 3085.8340173330384 3096.3459476998605 3106.8578804697913 3117.3698108366134 3127.881736397218 3138.393659554714 3148.905589921536 3159.4175154821405 3169.9294602676146 3180.441381022002 3190.9533210012587 3201.4652561742982 3211.9771937504465 3222.489109698616 3233.0010544840907 3243.512987254021;
        3500.911105533632 3513.0689562839966 3525.226797421926 3537.384628947421 3549.542472488459 3561.7003256419325 3573.8581523612097 3586.015995902248 3598.1738226215257 3610.331658953238 3622.489526525363 3634.647350841532 3646.805189576353 3658.9630114894126 3671.120879061538 3683.2787177963587 3695.4365589342883 3707.5943808473485 3719.7522267914956 3731.9100511076645 3744.067906664246 3756.225767027045 3768.3836033587577;
        3989.5717399455016 4003.3754942576475 4017.1792317480326 4030.9829932695047 4044.786757194085 4058.590473056492 4072.3942201593118 4086.197972068349 4100.001714364951 4113.805480692641 4127.609222989243 4141.412986913824 4155.216714791774 4169.02046910392 4182.824213803631 4196.627960906451 4210.431710412379 4224.235455112091 4238.039211827345 4251.8429445115125 4265.646701226768 4279.450453135804 4293.254188223081;
        4478.232371954263 4493.6820346344075 4509.1316828959 4524.581340769827 4540.030991434429 4555.480649308356 4570.930309585392 4586.379962653102 4601.829615720812 4617.279259176087 4632.728936274884 4648.1785749239425 4663.628242410305 4679.077907493558 4694.527553351942 4709.977206419651 4725.426871502905 4740.876519764398 4756.326184847651 4771.775830706035 4787.225483773745 4802.675148856998 4818.124801924709;
        4966.892999156807 4983.988577414276 5001.084124431332 5018.179695479476 5035.275256915185 5052.370806335351 5069.466386995929 5086.56194362542 5103.657507464238 5120.753083318599 5137.848637544982 5154.944198980691 5172.039770028834 5189.135324255217 5206.230890497143 5223.3264591421785 5240.422022980996 5257.517596432248 5274.613138643088 5291.708714497448 5308.804278336266 5325.899844578193 5342.99540841701;
        5455.553635971784 5474.29509135684 5493.036573176091 5511.778040576691 5530.519532008377 5549.26098979654 5568.002459600249 5586.743934210173 5605.485399207664 5624.226888236241 5642.968336411971 5661.70980381257 5680.451290438038 5699.1927674510725 5717.934239657889 5736.675716670922 5755.417176862195 5774.158646665904 5792.900109260285 5811.641574257776 5830.383070495679 5849.124537896278 5867.866010103095;
        5944.214258368111 5964.601636539817 5984.989024323959 6005.376400092557 6025.763761442502 6046.151166048405 6066.53852739835 6086.9259175856005 6107.313293354198 6127.70068113834 6148.088042488285 6168.475437481753 6188.862810847242 6209.250198631384 6229.637569593764 6250.024959781014 6270.412342758938 6290.7997161244275 6311.187099102352 6331.574472467841 6351.961841027113 6372.349233617471 6392.736621401613;
        6432.874883167546 6454.908169707251 6476.941465859391 6498.974752399096 6521.008041341911 6543.0413302847255 6565.074602405779 6587.10789615481 6609.141180291407 6631.17447163733 6653.20776778947 6675.241054329175 6697.2743288533375 6719.307610586826 6741.340925963836 6763.374205294215 6785.407489430812 6807.440792792278 6829.474062510223 6851.50734664682 6873.540640395851 6895.573917323122 6917.607213475262;
        6921.535507966981 6945.214717293336 6968.893909797933 6992.573109511854 7016.252299613341 7039.931506536589 7063.610687025642 7087.289881933346 7110.969084050376 7134.648286167407 7158.327473865786 7182.006666370381 7205.685868487411 7229.365068201333 7253.0442607059285 7276.723453210525 7300.402640908903 7324.081835816607 7347.761042739855 7371.440235244451 7395.119427749047 7418.798627462968 7442.477822370673;
        7410.1961447819585 7435.521238445227 7460.846356139583 7486.171457012178 7511.496562690989 7536.821680385345 7562.1467620330695 7587.471877324317 7612.796975793803 7638.122062247745 7663.447172732774 7688.772283217803 7714.097386493507 7739.422499381645 7764.747607463565 7790.072689111291 7815.397801999428 7840.722898065806 7866.048015760161 7891.37312624519 7916.698215102242 7942.023323184162 7967.348433669192;
        7898.856784000046 7925.8277980468565 7952.798792868798 7979.769828543587 8006.740820962419 8033.711822993687 8060.682839443606 8087.653858296635 8114.624865134119 8141.595881584039 8168.566883615306 8195.537909677661 8222.50890930582 8249.479918546413 8276.450947011876 8303.42195384936 8330.392951074411 8357.363974733657 8384.33498157114 8411.305986005516 8438.277016874088 8465.248026114683 8492.219037758385;
        8387.517403993263 8416.134326408073 8444.751251225991 8473.368171237693 8501.98507683074 8530.601992036225 8559.218914451034 8587.835829656518 8616.452759280653 8645.069684098573 8673.686587288512 8702.303519315758 8730.920446536784 8759.53735693605 8788.154281753968 8816.771192153235 8845.38812177737 8874.005029773529 8902.621940172796 8931.238874603148 8959.855797017957 8988.47271702966 9017.089646653794;
        8876.178026389589 8906.440864381724 8936.70368314899 8966.966497110037 8997.229342311497 9027.492173094306 9057.755011086441 9088.017827450598 9118.28065342719 9148.54347700067 9178.806319799023 9209.069126550745 9239.331950124228 9269.594790519472 9299.857633317823 9330.12043045711 9360.383270852353 9390.646101635162 9420.908927611754 9451.171768006996 9481.43458917737 9511.697424766397 9541.96024593677;
        9364.838670413894 9396.747399952266 9428.656122281312 9460.56486143212 9492.473617404688 9524.382334927519 9556.291074078326 9588.199798810481 9620.108533155071 9652.017279515205 9683.926013859795 9715.834753010602 9747.743477742757 9779.652214490456 9811.56096085059 9843.469690388963 9875.378434345988 9907.28718551234 9939.195893422733 9971.10465179841 10003.013395755435 10034.922110875155 10066.830857235289;
        9853.499285600894 9887.053928313482 9920.60857583229 9954.163220947987 9987.717863660575 10021.272501566948 10054.827149085753 10088.381801410778 10121.93643691404 10155.491101254607 10189.045729548545 10222.600367454916 10256.155007764397 10289.70966008942 10323.264307608226 10356.818945514598 10390.373585824078 10423.928238149103 10457.482880861691 10491.03752117117 10524.592161480652 10558.146825821219 10591.701454115157;
        10342.15992722209 10377.36047109335 10412.561017367721 10447.761582866962 10482.962136350658 10518.162670609485 10553.363216883856 10588.563779979988 10623.764331060574 10658.964884544272 10694.165430818643 10729.365986705447 10764.566544995361 10799.767081657297 10834.967647156536 10870.168195834016 10905.368749317713 10940.569285979649 10975.769858688214 11010.970392947042 11046.170956043174 11081.371499914434 11116.572070219892;
        10830.820552021523 10867.667009067003 10904.513456500046 10941.359930367285 10978.206382606546 11015.052854070675 11051.899306309937 11088.745756146089 11125.592222804002 11162.438677446371 11199.285141701175 11236.131596343545 11272.978065404566 11309.824522450044 11346.670989107955 11383.517436541 11420.363895989587 11457.210350631956 11494.056812483652 11530.903281544674 11567.749738590152 11604.596198038738 11641.442674309084;
        11319.48117441785 11357.973542234437 11396.465905244804 11434.958285076933 11473.450640877976 11511.94301109767 11550.435376511146 11588.927746730842 11627.420116950536 11665.91248717023 11704.404838165055 11742.897220400293 11781.389576201334 11819.881958436572 11858.374326253159 11896.866686860418 11935.359049870785 11973.851427299805 12012.343804728827 12050.836150917434 12089.328530749563 12127.820886550606 12166.313261576517;
        11808.141794411067 11848.280085014305 11888.418346780238 11928.556642189691 11968.694903955624 12008.833187349534 12048.971465937228 12089.109730106267 12129.248003887744 12169.386292087873 12209.524549047586 12249.662842053933 12289.801132657169 12329.939380004449 12370.07766339836 12410.215941986053 12450.354210961312 12490.492489549004 12530.630772942915 12570.769034708848 12610.907310893432 12651.045589481126 12691.183868068818
    ]

    for n in 1:48
        A = rand(n, n)
        B = rand(n, n)
        C = similar(A)
        AB = A * B
        @test ExponentialUtilities.naivemul!(
            C, A, B, axes(C, 1), axes(C, 2), Val(2),
            Val(1)
        ) ≈ AB
        @test ExponentialUtilities.naivemul!(
            C, A, B, axes(C, 1), axes(C, 2), Val(4),
            Val(2)
        ) ≈ AB
        @test ExponentialUtilities.naivemul!(
            C, A, B, axes(C, 1), axes(C, 2), Val(4),
            Val(3)
        ) ≈ AB
        if n ≤ 16
            Am = MMatrix{n, n}(A)
            Bm = MMatrix{n, n}(B)
            Cm = MMatrix{n, n}(A)
            @test ExponentialUtilities.naivemul!(
                Cm, Am, Bm, axes(Cm, 1), axes(Cm, 2),
                Val(2), Val(2)
            ) ≈ AB
            @test ExponentialUtilities.naivemul!(
                Cm, Am, Bm, axes(Cm, 1), axes(Cm, 2),
                Val(4), Val(2)
            ) ≈ AB
            @test ExponentialUtilities.naivemul!(
                Cm, Am, Bm, axes(Cm, 1), axes(Cm, 2),
                Val(4), Val(3)
            ) ≈ AB
        end
    end
    A = @SMatrix rand(7, 7)
    Am = MMatrix(A)
    Aa = Matrix(A)
    @test exp(Aa) ≈ exp_generic(Aa) ≈ exp_generic(Am) ≈ exp_generic(A)
end

@testset "Phi" begin
    # Scalar phi
    K = 4
    z = 0.1
    P = fill(0.0, K + 1)
    P[1] = exp(z)
    for i in 1:K
        P[i + 1] = (P[i] - 1 / factorial(i - 1)) / z
    end
    @test phi(z, K) ≈ P

    # Matrix phi (dense)
    A = [0.1 0.2; 0.3 0.4]
    P = Vector{Matrix{Float64}}(undef, K + 1)
    P[1] = exp(A)
    for i in 1:K
        P[i + 1] = (P[i] - 1 / factorial(i - 1) * I) / A
    end
    @test phi(A, K) ≈ P

    # Matrix phi (Diagonal)
    A = Diagonal([0.1, 0.2, 0.3, 0.4])
    Afull = Matrix(A)
    P = phi(A, K)
    Pfull = phi(Afull, K)
    for i in 1:(K + 1)
        @test Matrix(P[i]) ≈ Pfull[i]
    end
end

@testset "Phi (Al-Mohy--Liu vs reference)" begin
    # Independent reference: phi_0..phi_p are the first block row of exp(W) for
    # the augmented block matrix W = [A E; 0 J] (Al-Mohy--Liu, Theorem 2.1), with
    # E = [I 0 ... 0] and J the nilpotent shift. This is unrelated to the
    # scaling-and-recovering algorithm under test.
    function phi_block_reference(A, p)
        # `local`: without it these assignments capture and clobber the
        # enclosing testset's variables of the same name (closures in a local
        # scope assign to existing outer locals).
        local n = size(A, 1)
        local T = eltype(A)
        W = zeros(T, n * (p + 1), n * (p + 1))
        W[1:n, 1:n] .= A
        for j in 0:(p - 1)
            rb = j * n
            W[(rb + 1):(rb + n), (rb + n + 1):(rb + 2n)] .= Matrix{T}(I, n, n)
        end
        eW = exp(W)
        return [eW[1:n, (j * n + 1):((j + 1) * n)] for j in 0:p]
    end

    # Force the legacy basis-vector path (Sidje/`phiv_dense`) for cross-checking.
    function phi_legacy(A, p)
        local n = size(A, 1)
        local T = eltype(A)
        local caches = (
            Vector{T}(undef, n), Matrix{T}(undef, n, p + 1),
            Matrix{T}(undef, n + p, n + p),
        )
        local out = [Matrix{T}(undef, n, n) for _ in 1:(p + 1)]
        return phi!(out, A, p; caches = caches)
    end

    Random.seed!(20250701)
    testmats = Dict(
        "small 2x2" => [0.1 0.2; 0.3 0.4],
        "random 8x8" => randn(8, 8) ./ 4,
        "nonnormal 10x10" => 3 * (triu(randn(10, 10), 1) + Diagonal(randn(10))),
        "large-norm 6x6" => 6 * randn(6, 6),
        "complex 5x5" => randn(ComplexF64, 5, 5),
        "hessenberg 12x12" => Matrix(hessenberg(randn(12, 12)).H),
        "zero 4x4" => zeros(4, 4),
    )
    for (name, A) in testmats, p in (1, 2, 3, 5)
        ref = phi_block_reference(A, p)
        new = phi(A, p)                 # default path == Al-Mohy--Liu
        leg = phi_legacy(A, p)
        for j in 1:(p + 1)
            @test new[j] ≈ ref[j] rtol = 1.0e-8 atol = 1.0e-12
            @test new[j] ≈ leg[j] rtol = 1.0e-7 atol = 1.0e-10
        end
    end

    # phi_0 must equal the matrix exponential.
    A = randn(9, 9) ./ 3
    @test phi(A, 4)[1] ≈ exp(A)

    # Large p exercises the recurrence form of the backward-error coefficient
    # (naive factorial ratios overflow long before their quotient does).
    A = randn(3, 3)
    P30 = phi(A, 30)
    ref30 = phi_block_reference(A, 30)
    for j in 1:31
        @test P30[j] ≈ ref30[j] rtol = 1.0e-8 atol = 1.0e-13
    end

    for normTs in (1.0e-8, 1.0e-2, 0.5, 1.0, 1.9), p in (60, 200, 500)
        m = 1
        phat = 0
        delta = (p - 1) * (p - phat) / p + 1
        K = 2m + p + 1
        logcoeff_big = -sum(log(big(m + p + j)) for j in 1:m) -
            sum(log(big(m + j)) for j in 1:(m + p + 1))
        ref = Float64(exp((logcoeff_big - big(delta) * log(big(normTs))) / big(K)))
        c = ExponentialUtilities._phi_be_scale(m, p, normTs, delta, K)
        @test isfinite(c)
        @test c ≈ ref rtol = 5.0e-14
    end

    # Preallocated in-place entry point returns phi_j in out[j+1].
    n = 7
    A = randn(n, n) ./ 3
    out = [Matrix{Float64}(undef, n, n) for _ in 1:4]
    phi!(out, A, 3)
    @test out ≈ phi_block_reference(A, 3)

    # Reusable workspace: same result, and reuse is allocation-free (the linear
    # solve runs through the workspace's LinearSolve cache, which owns the LU
    # pivot storage).
    cache = PhiPadeCache(A, 3)
    out2 = [Matrix{Float64}(undef, n, n) for _ in 1:4]
    phi!(out2, A, 3; caches = cache)
    @test out2 ≈ out
    run_phi!(o, M, c) = phi!(o, M, 3; caches = c)
    run_phi!(out2, A, cache)                           # warm up / compile
    @test (@allocated run_phi!(out2, A, cache)) == 0

    # Complex-matrix workspace path, also allocation-free on reuse.
    Ac = randn(ComplexF64, 6, 6) ./ 3
    cachec = PhiPadeCache(Ac, 2)
    outc = [Matrix{ComplexF64}(undef, 6, 6) for _ in 1:3]
    phi!(outc, Ac, 2; caches = cachec)
    @test outc ≈ phi_block_reference(Ac, 2)
    @test cachec.info[] == 0
    run_phic!(o, M, c) = phi!(o, M, 2; caches = c)
    run_phic!(outc, Ac, cachec)
    @test (@allocated run_phic!(outc, Ac, cachec)) == 0

    # Numerical failure must not throw: NaN input yields NaN-filled outputs and
    # a nonzero return code in cache.info[], so adaptive integrators can reject
    # the step instead of aborting.
    Anan = fill(NaN, 5, 5)
    Pnan = phi(Anan, 2)
    @test all(P -> any(!isfinite, P), Pnan)
    cachenan = PhiPadeCache(Anan, 2)
    outnan = [Matrix{Float64}(undef, 5, 5) for _ in 1:3]
    phi!(outnan, Anan, 2; caches = cachenan)
    @test cachenan.info[] != 0
    @test all(P -> all(isnan, P), outnan)
    # ... and a subsequent good call resets the code.
    phi!(outnan, randn(5, 5), 2; caches = cachenan)
    @test cachenan.info[] == 0

    # Wrongly sized workspaces are programmer errors, not numerical failures,
    # and do throw.
    A3 = randn(3, 3)
    out3 = [Matrix{Float64}(undef, 3, 3) for _ in 1:4]
    @test_throws DimensionMismatch phi!(out3, A3, 3; caches = cache)
    cache_p1 = PhiPadeCache(A, 1)
    out11 = [Matrix{Float64}(undef, n, n) for _ in 1:11]
    @test_throws ArgumentError phi!(out11, A, 10; caches = cache_p1)
end

@testset "Phi static arrays (container-preserving)" begin
    Random.seed!(4321)
    function phi_block_reference(A, p)
        local n = size(A, 1)
        local T = eltype(A)
        W = zeros(T, n * (p + 1), n * (p + 1))
        W[1:n, 1:n] .= A
        for j in 0:(p - 1)
            rb = j * n
            W[(rb + 1):(rb + n), (rb + n + 1):(rb + 2n)] .= Matrix{T}(I, n, n)
        end
        eW = exp(W)
        return [eW[1:n, (j * n + 1):((j + 1) * n)] for j in 0:p]
    end
    for N in (3, 5), p in (1, 2, 3)
        A = SMatrix{N, N}(randn(N, N) ./ 3)
        Rm = ExponentialUtilities._phi_almohy_generic(A, p)
        @test all(r -> r isa SMatrix, Rm)        # static in, static out
        ref = phi_block_reference(Matrix(A), p)
        for j in 1:(p + 1)
            @test Matrix(Rm[j]) ≈ ref[j] rtol = 1.0e-8 atol = 1.0e-12
        end
    end
end

@testset "Phi 5-product degree-24+ kernels" begin
    function phi_block_ref(A, p)
        local n = size(A, 1)
        local T = eltype(A)
        W = zeros(T, n * (p + 1), n * (p + 1))
        W[1:n, 1:n] .= A
        for j in 0:(p - 1)
            rb = j * n
            W[(rb + 1):(rb + n), (rb + n + 1):(rb + 2n)] .= Matrix{T}(I, n, n)
        end
        eW = exp(W)
        return [eW[1:n, (j * n + 1):((j + 1) * n)] for j in 0:p]
    end

    # Stored Float64 kernel coefficients expand to a degree-32 polynomial
    # matching phi_p(z) = sum z^j / (j+p)! through z^24.
    function poly_mul_bf(a, b)
        r = zeros(BigFloat, length(a) + length(b) - 1)
        for i in eachindex(a), j in eachindex(b)
            r[i + j - 1] += a[i] * b[j]
        end
        return r
    end
    function poly_lc_bf(Bs, c, o, k)
        r = zeros(BigFloat, maximum(length(Bs[i]) for i in 1:k))
        for i in 1:k
            ci = BigFloat(c[o + i])
            bi = Bs[i]
            for j in eachindex(bi)
                r[j] += ci * bi[j]
            end
        end
        return r
    end
    setprecision(BigFloat, 256) do
        for p in (1, 2, 3)
            inv_s, theta, c = ExponentialUtilities._phi_kernel_data(p)
            is_bf = BigFloat(inv_s)
            Bs = Vector{Vector{BigFloat}}(undef, 7)
            Bs[1] = [BigFloat(1)]
            Bs[2] = [BigFloat(0), is_bf]
            Bs[3] = [BigFloat(0), BigFloat(0), is_bf^2]
            Bs[4] = poly_mul_bf(poly_lc_bf(Bs, c, 0, 3), poly_lc_bf(Bs, c, 3, 3))
            Bs[5] = poly_mul_bf(poly_lc_bf(Bs, c, 6, 4), poly_lc_bf(Bs, c, 10, 4))
            Bs[6] = poly_mul_bf(poly_lc_bf(Bs, c, 14, 5), poly_lc_bf(Bs, c, 19, 5))
            Bs[7] = poly_mul_bf(poly_lc_bf(Bs, c, 24, 6), poly_lc_bf(Bs, c, 30, 6))
            P = poly_lc_bf(Bs, c, 36, 7)
            @test length(P) == 33
            # Coefficient errors at float64 rounding level (~1e-14..1e-13 for large
            # intermediate cancellations at higher degrees).
            max_err = maximum(abs(P[j + 1] * factorial(big(j + p)) - 1) for j in 0:24)
            @test max_err < 1.0e-12
            @test 3.0 < theta < 4.0
        end
    end

    # Accuracy on both sides of the opnorm <= theta kernel guard.
    Random.seed!(322)
    M_rand = randn(8, 8)
    M_rand ./= opnorm(M_rand, 1)
    M_triu = triu(1.0e3 * randn(8, 8), 1) + Diagonal(0.5 * randn(8))
    M_off = zeros(8, 8)
    M_off[1, 8] = 1.0e4
    for i in 1:7
        M_off[i, i] = -0.5 * i
    end
    for p in (1, 2, 3)
        _, theta, _ = ExponentialUtilities._phi_kernel_data(p)
        for A in (
                zeros(4, 4),
                0.99 * theta * M_rand,
                1.01 * theta * M_rand,
                25.0 * M_rand,
                M_triu,
                M_off,
            )
            P = phi(A, p)
            ref = phi_block_ref(A, p)
            for j in 1:(p + 1)
                @test P[j] ≈ ref[j] rtol = 1.0e-11 atol = 1.0e-12
            end
        end
        # Zero-allocation reuse of PhiPadeCache for every p in 1:3
        run_k!(o, M, c) = phi!(o, M, p; caches = c)
        for A in (M_rand, 10.0 * M_rand)
            cache = PhiPadeCache(A, p)
            out = [Matrix{Float64}(undef, 8, 8) for _ in 1:(p + 1)]
            run_k!(out, A, cache)
            @test (@allocated run_k!(out, A, cache)) == 0
        end
        # Static matrices on both sides of the guard stay static and accurate
        M4 = randn(4, 4)
        M4 ./= opnorm(M4, 1)
        for As in (SMatrix{4, 4}(M4), SMatrix{4, 4}(10.0 * M4))
            Rs = ExponentialUtilities._phi_almohy_generic(As, p)
            @test all(r -> r isa SMatrix, Rs)
            refs = phi_block_ref(Matrix(As), p)
            for j in 1:(p + 1)
                @test Matrix(Rs[j]) ≈ refs[j] rtol = 1.0e-10 atol = 1.0e-12
            end
        end
        # Complex static matrix
        Ac = SMatrix{4, 4}(5.0 * randn(ComplexF64, 4, 4) / 4)
        Rc = ExponentialUtilities._phi_almohy_generic(Ac, p)
        @test all(r -> r isa SMatrix, Rc)
        refc = phi_block_ref(Matrix(Ac), p)
        for j in 1:(p + 1)
            @test Matrix(Rc[j]) ≈ refc[j] rtol = 1.0e-10 atol = 1.0e-12
        end
    end
end

@testset "Phi kernel guard on non-normal matrices" begin
    # Independent 512-bit reference: exponential of the augmented matrix by
    # Taylor series with scaling and squaring.
    function phi_bigref(A, p)
        setprecision(BigFloat, 512) do
            n = size(A, 1)
            CT = eltype(A) <: Complex ? Complex{BigFloat} : BigFloat
            W = zeros(CT, n * (p + 1), n * (p + 1))
            W[1:n, 1:n] .= CT.(A)
            for j in 0:(p - 1)
                W[(j * n + 1):(j * n + n), ((j + 1) * n + 1):((j + 1) * n + n)] .= Matrix{CT}(I, n, n)
            end
            k = max(0, ceil(Int, log2(Float64(opnorm(W, 1)))) + 2)
            Y = W / big(2)^k
            E = Matrix{CT}(I, size(W)...)
            term = copy(E)
            for j in 1:60
                term = term * Y / j
                E += term
            end
            for _ in 1:k
                E = E * E
            end
            return [Matrix{CT}(E[1:n, (j * n + 1):((j + 1) * n)]) for j in 0:p]
        end
    end
    jordan_block(::Type{T}, n, d, off) where {T} =
        [i == j ? T(d) : (j == i + 1 ? T(off) : zero(T)) for i in 1:n, j in 1:n]
    # Entrywise relative agreement; entries that are exactly zero in the
    # reference must stay negligible.
    function entrywise_close(P, R; rtol = 1.0e-8)
        return all(eachindex(R)) do i
            R[i] == 0 ? abs(P[i]) <= 1.0e-12 : abs(P[i] - R[i]) <= rtol * abs(R[i])
        end
    end

    all_close(Ps, Rs) = all(j -> entrywise_close(Matrix(Ps[j]), Rs[j]), eachindex(Rs))

    A = jordan_block(Float64, 6, 0.5, 1.0e16)
    Ac = jordan_block(ComplexF64, 6, 0.5 + 0.25im, 1.0e16 * (1 + 1im) / sqrt(2))
    A_benign = [0.1 * sin(i + 2j) for i in 1:6, j in 1:6]
    for p in 1:3
        for M in (A, Ac)
            R = phi_bigref(M, p)
            P = phi(M, p)
            @test all_close(P, R)

            cache = PhiPadeCache(M, p)
            out = [similar(M) for _ in 0:p]
            phi!(out, M, p; caches = cache)
            @test cache.info[] == 0
            @test all_close(out, R)

            # Reusing the cache across kernel / Pade transitions matches
            # fresh evaluations.
            Mb = convert(Matrix{eltype(M)}, A_benign)
            for X in (Mb, M, Mb)
                original = copy(X)
                phi!(out, X, p; caches = cache)
                @test cache.info[] == 0
                @test X == original
                Pf = phi(original, p)
                @test all(j -> isapprox(out[j], Pf[j]), 1:(p + 1))
            end
        end

        Rs = ExponentialUtilities._phi_almohy_generic(SMatrix{6, 6}(A), p)
        @test all(r -> r isa SMatrix, Rs)
        R = phi_bigref(A, p)
        @test all_close(Rs, R)
        Rsc = ExponentialUtilities._phi_almohy_generic(SMatrix{6, 6}(Ac), p)
        Rc = phi_bigref(Ac, p)
        @test all_close(Rsc, Rc)
    end

    # N^2 = 0, so phi_j(d*I + N) = phi_j(d)*I + phi_j'(d)*N with
    # phi_j' = phi_j - j * phi_{j+1}. The power norms stay small while the
    # entries of N are large.
    function nilpotent_ref(N, d, p)
        return setprecision(BigFloat, 256) do
            f(j) = sum(big(d)^k / factorial(big(k + j)) for k in 0:40)
            [Matrix(f(j) * I + (f(j) - j * f(j + 1)) * big.(N)) for j in 0:p]
        end
    end
    normclose(Ps, Rs) = all(j -> norm(Matrix(Ps[j]) - Rs[j]) <= 1.0e-8 * norm(Rs[j]), eachindex(Rs))
    N1 = [1.0 1.0; -1.0 -1.0]
    # The order-1 Pade evaluation itself is inaccurate on the middle case.
    cases = ((1.5, 2.0^-20, 1:3), (65536.0, 2.0^-20, 2:3), (262144.0, 0.0, 1:3))
    for (scale, d, orders) in cases, T in (Float64, ComplexF64)
        N = T.(scale * N1)
        A = N + d * I
        for p in orders
            R = nilpotent_ref(N, d, p)
            @test normclose(phi(A, p), R)
            cache = PhiPadeCache(A, p)
            out = [similar(A) for _ in 0:p]
            for _ in 1:2
                phi!(out, A, p; caches = cache)
                @test cache.info[] == 0
                @test normclose(out, R)
            end
            @test normclose(ExponentialUtilities._phi_almohy_generic(SMatrix{2, 2}(A), p), R)
        end
    end
end

@testset "Static Arrays" begin
    Random.seed!(0)
    for N in (3, 4, 6, 8), t in (0.1, 1.0, 10.0)

        A = I + randn(SMatrix{N, N, Float64}) / 3
        b = randn(SVector{N, Float64})
        # Reference via the dense LAPACK matrix exponential rather than
        # `exp(t * A)` on the SMatrix. StaticArrays' own SMatrix `exp` uses an
        # unbalanced scaling-and-squaring Padé path that loses ~7-9 digits for
        # the larger non-normal cases on some platforms (observed: macOS +
        # Julia prerelease, relerr ~1e-7..1e-5), whereas LAPACK's balanced
        # `exp` is accurate everywhere. Checked against a 512-bit BigFloat
        # `exp(t*A)*b`, the `expv` output here is correct to ~1e-16 on every
        # platform; it was the StaticArrays reference, not `expv`, that drifted.
        # Comparing against the dense reference keeps this a machine-precision
        # (default-tolerance) assertion that still catches real `expv` regressions.
        @test expv(t, A, b) ≈ exp(t * Matrix(A)) * Vector(b)
    end
end

@testset "Arnoldi & Krylov" begin
    Random.seed!(0)
    n = 20
    m = 5
    K = 4
    A = randn(n, n)
    t = 1.0e-2
    b = randn(n)
    direct = exp(t * A) * b
    @test direct ≈ expv(t, A, b; m = m)
    @test direct ≈ expv(t, A, b; m = m, expmethod = ExpMethodHigham2005(false))
    @test direct ≈ kiops(t, A, b)[1]
    P = phi(t * A, K)
    W = fill(0.0, n, K + 1)
    for i in 1:(K + 1)
        W[:, i] = P[i] * b
    end
    Ks = arnoldi(A, b; m = m)
    W_approx = phiv(t, Ks, K)
    @test W ≈ W_approx
    W_approx_kiops3 = kiops(t, A, hcat([b * inv(t)^i for i in 0:(K - 1)]...))
    @test sum(W[:, 1:K], dims = 2) ≈ W_approx_kiops3[1]
    @test_skip begin
        W_approx_kiops4 = kiops(t, A, hcat([b * inv(t)^i for i in 0:K]...))
        @test_broken sum(W[:, 1:(K + 1)], dims = 2) ≈ W_approx_kiops4[1]
        @test sum(W[:, 1:(K + 1)], dims = 2) ≈ W_approx_kiops4[1] atol = 1.0e-2
    end

    # Happy-breakdown in Krylov
    v = normalize(randn(n))
    A = v * v' # A is Idempotent
    Ks = arnoldi(A, b)
    @test Ks.m == 2

    # Test Arnoldi with zero input
    z = zeros(n)
    Ksz = arnoldi(A, z)
    wz = expv(t, A, z; m = m)
    @test norm(wz) == 0.0
    Ksz = KrylovSubspace{Float64}(n, m)
    fill!(Ksz.V, NaN) # `arnoldi!` never fills V for a zero input
    arnoldi!(Ksz, A, z; m = m)
    @test iszero(phiv!(zeros(n, 3), t, Ksz, 2))
    fill!(Ksz.V, NaN)
    arnoldi!(Ksz, randn(n, n), z; m = m)
    @test iszero(phiv!(zeros(n, 3), t, Ksz, 2))
    # A zero Krylov vector, from a zero input or from starting at an equilibrium,
    # takes the whole interval in one step.
    @test iszero(phiv_timestep!(fill(NaN, n, 2), [t / 2, t], A, zeros(n, 3)))
    @test iszero(expv_timestep(t, A, zeros(n)))
    b0 = randn(n)
    @test phiv_timestep(t, A, hcat(b0, -A * b0)) ≈ b0
    @test phiv_timestep(t, zeros(n, n), hcat(b0, zeros(n, 2))) ≈ b0

    # Arnoldi vs Lanczos
    A = Hermitian(randn(n, n))
    Aperm = A + 1.0e-10 * randn(n, n) # no longer Hermitian
    w = expv(t, A, b; m = m)
    wperm = expv(t, Aperm, b; m = m, opnorm = opnorm)
    wkiops = kiops(t, A, b; m = m)[1]
    @test w ≈ wperm
    @test w ≈ wkiops

    # Test Lanczos with zero input
    wz = expv(t, A, z; m = m)
    @test norm(wz) == 0.0

    # Test matrix version of phiv
    n = 30
    A = diagm(-1 => ones(n - 1), 0 => 30 * ones(n), 1 => ones(n - 1))
    t = 0.1
    Q = phiv(t, A, ones(n), 10)
    @test Q[:, 2] ≈ (t * A) \ (exp(t * A) - I) * ones(n)

    # Test reorthogonalisation with large, stiff, non-normal matrix
    Random.seed!(0)
    n = 20
    m = 5
    A = zeros(2n, 2n)
    @views(A[1:n, (n + 1):2n]) .= 1.0e10 .* randn(n, n)
    @views(A[(n + 1):2n, (n + 1):2n]) .= randn(n, n)
    @views(A[1:n, 1:n]) .= randn(n, n)
    b = randn(2n)
    Ks = arnoldi(A, b; m = m, reorth = false)
    V1 = getV(Ks)[:, 1:Ks.m]
    Ks = arnoldi(A, b; m = m, reorth = true)
    V2 = getV(Ks)[:, 1:Ks.m]
    # first vectors are equal
    @test V1[:, 1] ≈ V2[:, 1]
    # non-reorth Arnoldi leads to poor orthogonalisation while reorth keeps this to near machine precision
    @test norm(V1' * V1 - I) > 100eps(Float64) && norm(V2' * V2 - I) < 100eps(Float64)
    @test norm(A * V2 - getV(Ks) * getH(Ks)) < 100eps(Float64) * opnorm(A, 2) * sqrt(Ks.m)
end

struct CheckedIdentity end
Base.size(::CheckedIdentity, ::Integer) = 2
Base.eltype(::CheckedIdentity) = Float32
function LinearAlgebra.mul!(y, ::CheckedIdentity, x)
    workspace = Float32.(x)
    all(isfinite, workspace) || throw(OverflowError("Float32 workspace"))
    return copyto!(y, workspace)
end

@testset "Krylov operator contracts" begin
    # Exact breakdown must not trigger a second product with a huge input.
    b = [1.0, 0.0]
    for herm in (false, true)
        opts = (; ishermitian = herm, reorth = true)
        @test expv(0.25, CheckedIdentity(), b; opts...) ≈ exp(0.25) * b
        @test phiv(0.25, CheckedIdentity(), b, 1; opts...)[:, 2] ≈ (expm1(0.25) / 0.25) * b
    end

    # diag(A, 0) is Hermitian. Lanczos retains both off-diagonals even with iop = 1.
    A = [0.0 1.0; 1.0 0.0]
    augmented = (A, zeros(2, 1))
    for opts in ((;), (; reorth = false), (; ishermitian = true))
        K = KrylovSubspace{Float64}(2, 2, 1)
        arnoldi!(
            K, augmented, (b, zeros(1)); m = 2, l = 1, mu = 0.0, t = 0.0,
            iop = 1, opts...
        )
        H = getH(K)[1:2, 1:2]
        @test H == A
        @test getV(K)[:, 1:2] * exp(H)[:, 1] ≈ [cosh(1.0), sinh(1.0), 0.0]
    end
    @test_throws ArgumentError lanczos!(
        KrylovSubspace{Float64}(2, 2, 1), augmented, (b, zeros(1));
        m = 2, l = 1, mu = 0.0, t = 0.0, reorth = true
    )
end

@testset "Arnoldi and Lanczos reorthogonalization" begin
    # Single-step recurrence check that detects a missing H[i, j] += α update
    A_step = [
        0.0 1.0 0.0 0.0;
        1.0 0.0 0.0 0.0;
        0.0 1.0 1.0 0.0;
        0.0 0.0 1.0 0.0
    ]
    V_step = zeros(4, 4)
    V_step[1, 1] = 1.0
    V_step[2, 2] = 1.0
    V_step[1, 3] = 1 / sqrt(2)
    V_step[3, 3] = 1 / sqrt(2)
    H_step = zeros(4, 3)
    ExponentialUtilities.arnoldi_step!(3, 3, A_step, V_step, H_step; reorth = true)
    @test norm(A_step * V_step[:, 3] - V_step * H_step[:, 3]) <
        20eps(Float64) * norm(A_step * V_step[:, 3])

    # Exact zero residual / happy breakdown at tol = 0 (Arnoldi and Lanczos)
    A_bd = Matrix{Float64}(I, 6, 6)
    A_bd[1, 6] = 1
    b_exact = [1.0; zeros(5)]
    for reorth in (false, true)
        Ks_bd = arnoldi(A_bd, b_exact; m = 2, tol = 0, reorth = reorth)
        @test Ks_bd.m == 1
        @test Ks_bd.wasbreakdown
        @test all(isfinite, getV(Ks_bd))
        @test all(isfinite, getH(Ks_bd))
    end
    w_exact = expv(0.1, A_bd, b_exact; m = 2, tol = 0, reorth = true)
    @test all(isfinite, w_exact)
    @test w_exact ≈ exp(0.1) * b_exact

    b_bd = [ones(5); 0.0]
    w_bd = expv(0.1, A_bd, b_bd; m = 2, tol = 0, reorth = true)
    @test all(isfinite, w_bd)
    @test w_bd ≈ exp(0.1 * A_bd) * b_bd

    Ah_bd = Diagonal([1.0; 2.0:6.0])
    Ksh_bd = arnoldi(Ah_bd, b_exact; m = 2, tol = 0, reorth = true)
    @test Ksh_bd.m == 1
    @test Ksh_bd.wasbreakdown
    @test all(isfinite, getV(Ksh_bd))
    @test all(isfinite, getH(Ksh_bd))
    wh_exact = expv(0.1, Ah_bd, b_exact; m = 2, tol = 0, reorth = true)
    @test all(isfinite, wh_exact)
    @test wh_exact ≈ exp(0.1) * b_exact

    # Real diagonal Hermitian / Lanczos reorthogonalization
    A_diag = Diagonal([1.0e5; 1.0:39.0])
    b_diag = ones(40)
    m_diag = 15
    Ks1 = arnoldi(A_diag, b_diag; m = m_diag, reorth = false)
    V1 = getV(Ks1)[:, 1:m_diag]
    @test norm(V1' * V1 - I) > 1.0

    Ks2 = arnoldi(A_diag, b_diag; m = m_diag, reorth = true)
    V2 = getV(Ks2)[:, 1:m_diag]
    H2 = getH(Ks2)
    @test norm(V2' * V2 - I) < 100eps(Float64)
    @test norm(A_diag * V2 - getV(Ks2) * H2) < 100eps(Float64) * 1.0e5 * sqrt(m_diag)
    @test ishermitian(H2[1:m_diag, 1:m_diag])
    @test expv(1.0e-5, A_diag, b_diag; m = m_diag, reorth = true) ≈
        exp(1.0e-5 * A_diag) * b_diag

    Ks3 = arnoldi(A_diag, b_diag; m = m_diag, ishermitian = false, reorth = true)
    V3 = getV(Ks3)[:, 1:m_diag]
    @test norm(V3' * V3 - I) < 100eps(Float64)

    # Complex Hermitian Lanczos reorthogonalization
    Random.seed!(42)
    Q_c = Matrix(qr(randn(ComplexF64, 40, 40)).Q)
    Ac = Hermitian(Q_c * Diagonal([1.0e6; 1.0:39.0]) * Q_c')
    bc = randn(ComplexF64, 40)
    mc = 20
    Ksc1 = arnoldi(Ac, bc; m = mc, reorth = false)
    Vc1 = getV(Ksc1)[:, 1:mc]
    @test norm(Vc1' * Vc1 - I) > 1.0

    Ksc2 = arnoldi(Ac, bc; m = mc, reorth = true)
    Vc2 = getV(Ksc2)[:, 1:mc]
    @test norm(Vc2' * Vc2 - I) < 100eps(Float64)
    @test norm(Ac * Vc2 - getV(Ksc2) * getH(Ksc2)) < 100eps(Float64) * 1.0e6 * sqrt(mc)

    # Incomplete orthogonalization (iop > 0) and phiv keyword forwarding
    Random.seed!(7)
    An = randn(20, 20) / 5
    bn = randn(20)
    Ks_iop = arnoldi(An, bn; m = 5, iop = 2, reorth = true)
    @test norm(An * getV(Ks_iop)[:, 1:5] - getV(Ks_iop) * getH(Ks_iop)) <
        100eps(Float64) * opnorm(An, 2) * sqrt(5)
    @test phiv(0.1, An, bn, 2; m = 5, reorth = true) ≈
        phiv(0.1, An, bn, 2; m = 5, reorth = false)

    # Adaptive DGKS Lanczos reorthogonalization on clustered/ill-conditioned Float32 and ComplexF32 spectra
    A_clust = Diagonal(Float32[1.0e6; 1 .+ (1:5) .* eps(Float32) .* 16])
    for b_clust in (Float32.(1:6), ComplexF32.(1:6, 6:-1:1))
        Kc = arnoldi(A_clust, b_clust; m = 5, reorth = true)
        Vc = getV(Kc)
        Xc = Vc[:, 1:Kc.m]
        @test norm(Xc' * Xc - I) < 100eps(Float32)
        @test norm(A_clust * Xc - Vc * getH(Kc)) / norm(A_clust) < 100eps(Float32)
    end

    # Targeted one-step Lanczos recurrence check detecting a missing u[j] += coeff(U, c)
    for T_step in (Float64, ComplexF64)
        Ah_step = Hermitian(T_step[2.0 1.0; 1.0 3.0])
        Vh_step = zeros(T_step, 2, 2)
        Vh_step[:, 1] = T_step[1.0 + 1.0e-6, 0.0]
        uh_step = zeros(real(T_step), 1)
        vh_step = zeros(real(T_step), 1)
        ExponentialUtilities.lanczos_step!(
            1, Ah_step, Vh_step, uh_step, vh_step; reorth = true
        )
        @test norm(
            Ah_step * Vh_step[:, 1] - uh_step[1] * Vh_step[:, 1] - vh_step[1] * Vh_step[:, 2]
        ) < 20eps(real(T_step)) * norm(Ah_step * Vh_step[:, 1])
    end

    # With reorthogonalization, augmented operators use Arnoldi and reject Lanczos.
    A_aug = Diagonal([1.0, 2.0])
    B_aug = reshape([0.0, 1.0], 2, 1)
    M_aug = [1.0 0.0 0.0; 0.0 2.0 1.0; 0.0 0.0 0.0]
    K_aug = KrylovSubspace{Float64}(2, 2, 1)
    arnoldi!(
        K_aug, (A_aug, B_aug), ([1.0, 0.0], zeros(1));
        m = 2, l = 1, mu = 1.0, t = 0.0, reorth = true
    )
    V_aug = getV(K_aug)
    @test norm(M_aug * V_aug[:, 1:2] - V_aug * getH(K_aug)[:, 1:2]) < 100eps(Float64)

    K_aug_bad = KrylovSubspace{Float64}(2, 2, 1)
    @test_throws ArgumentError arnoldi!(
        K_aug_bad, (A_aug, B_aug), ([1.0, 0.0], zeros(1));
        m = 2, l = 1, mu = 1.0, t = 0.0, ishermitian = true, reorth = true
    )
    @test_throws ArgumentError lanczos!(
        K_aug_bad, (A_aug, B_aug), ([1.0, 0.0], zeros(1));
        m = 2, l = 1, mu = 1.0, t = 0.0, reorth = true
    )

    # Clustered Float32 spectrum requiring adaptive (>2) reorthogonalization passes
    A_f32_clust = Diagonal(Float32[1.0f8; 16.0f0 .+ mod.(1:127, 2) .* eps(16.0f0)])
    b_f32_clust = randn(Xoshiro(2), Float32, 128)
    for isherm in (true, false)
        K_f32 = arnoldi(A_f32_clust, b_f32_clust; ishermitian = isherm, reorth = true)
        V_f32 = getV(K_f32)
        X_f32 = V_f32[:, 1:K_f32.m]
        @test norm(X_f32' * X_f32 - I) < 100eps(Float32)
        @test norm(A_f32_clust * X_f32 - V_f32 * getH(K_f32)) / norm(A_f32_clust) <
            100eps(Float32)
    end

    # Extreme-condition spectrum (1e20) with tol = 0: depending on BLAS FMA/reduction
    # rounding this either completes m = 15 or breaks down early, and must stay
    # finite, orthonormal, and satisfy the recurrence in both cases.
    A_ext = Diagonal([1.0e20; 1.0:39.0])
    b_ext = ones(40)
    for isherm in (true, false)
        K_ext = arnoldi(A_ext, b_ext; m = 15, tol = 0, ishermitian = isherm, reorth = true)
        V_ext = getV(K_ext)
        X_ext = V_ext[:, 1:K_ext.m]
        @test all(isfinite, V_ext)
        @test all(isfinite, getH(K_ext))
        @test norm(X_ext' * X_ext - I) < 100eps(Float64)
        @test norm(A_ext * X_ext - V_ext * getH(K_ext)) / norm(A_ext) < 100eps(Float64)
    end

    # Scaled-identity invariant-subspace collapse with tol = 0 in Float32 / ComplexF32
    for (A_id, b_id, isherm) in (
            (Diagonal(fill(16.0f0, 27)), randn(Xoshiro(15), Float32, 27), true),
            (Diagonal(fill(ComplexF32(16), 17)), randn(Xoshiro(56), ComplexF32, 17), true),
            (Diagonal(fill(1.0f0, 25)), randn(Xoshiro(92), Float32, 25), false),
        )
        K_id = arnoldi(A_id, b_id; tol = 0, ishermitian = isherm, reorth = true)
        V_id = getV(K_id)
        X_id = V_id[:, 1:K_id.m]
        @test K_id.wasbreakdown
        @test all(isfinite, V_id)
        @test all(isfinite, getH(K_id))
        @test norm(X_id' * X_id - I) < 100eps(Float32)
        @test norm(A_id * X_id - V_id * getH(K_id)) / norm(A_id) < 100eps(Float32)
        w_id = expv(0.25f0, A_id, b_id; tol = 0, ishermitian = isherm, reorth = true)
        @test all(isfinite, w_id)
        @test w_id ≈ exp(0.25f0 * A_id[1, 1]) * b_id
    end

    # Preserve genuine orthogonal residuals even when norm(A * x) >> norm(y)
    s_big = 2.0f0^47
    A_big = Float32[-s_big 1; 1 38 * s_big]
    b_big = Float32[1, 0]
    w_big_ref = exp(inv(Float64(s_big)) * Float64.(A_big)) * Float64.(b_big)
    for isherm in (true, false)
        w_big = expv(inv(s_big), A_big, b_big; ishermitian = isherm, reorth = true)
        @test w_big ≈ Float32.(w_big_ref) rtol = 1.0f-5
    end

    # Identity matrices with tol = 0 and SymTridiagonal LAPACK fallback
    for (T_id, b_id) in ((Float32, Float32[1, 5, 7]), (Float64, [1.0, 6.0, 9.0]))
        A_eye = Diagonal(ones(T_id, 3))
        w_eye = expv(T_id(0.25), A_eye, b_id; tol = 0, reorth = true)
        @test all(isfinite, w_eye)
        @test w_eye ≈ exp(T_id(0.25)) * b_id
    end
    for (T_eig, x_eig) in ((Float32, 2.0f0^-26), (Float64, 2.0^-55))
        M_eig = T_eig[1 x_eig 0; x_eig 1 x_eig; 0 x_eig 1]
        F_eig = ExponentialUtilities._hermitian_eigen!(copy(M_eig))
        @test norm(F_eig.vectors * Diagonal(F_eig.values) * F_eig.vectors' - M_eig) < 100eps(T_eig)
    end

    # Near-floatmin operators collapse subnormal residuals cleanly
    for T_fm in (Float32, Float64)
        A_fm = Diagonal(fill(floatmin(T_fm), 3))
        b_fm = ones(T_fm, 3)
        for isherm in (true, false)
            K_fm = arnoldi(A_fm, b_fm; tol = 0, ishermitian = isherm, reorth = true)
            V_fm = getV(K_fm)
            X_fm = V_fm[:, 1:K_fm.m]
            @test K_fm.wasbreakdown
            @test all(isfinite, V_fm)
            @test norm(X_fm' * X_fm - I) < 100eps(T_fm)
            @test norm(A_fm * X_fm - V_fm * getH(K_fm)) / norm(A_fm) < 100eps(T_fm)
        end
    end

    # Multi-pass DGKS (>4 passes) on extreme operator scale separation
    s32 = 2.0f0^100
    A32_mp = Float32[-s32 0 1; 0 -s32 1; 1 1 74 * s32]
    b32_mp = Float32[1, 1, 0]
    w32_mp_ref = Float32.(exponential!(inv(big(s32)) * big.(A32_mp), ExpMethodGeneric()) * big.(b32_mp))
    for isherm in (true, false)
        K32_mp = arnoldi(A32_mp, b32_mp; m = 3, tol = 0, ishermitian = isherm, reorth = true)
        V32_mp = getV(K32_mp)
        X32_mp = V32_mp[:, 1:K32_mp.m]
        @test K32_mp.m == 2
        @test K32_mp.wasbreakdown
        @test opnorm(X32_mp' * X32_mp - I) < 1.0f-5
        w32_mp = expv(inv(s32), A32_mp, b32_mp; m = 3, tol = 0, ishermitian = isherm, reorth = true)
        @test w32_mp ≈ w32_mp_ref rtol = 1.0f-3
    end

    s64 = 2.0^220
    A64_mp = Float64[-s64 0 1; 0 -s64 1; 1 1 158 * s64]
    b64_mp = Float64[1, 1, 0]
    w64_mp_ref = Float64.(exponential!(inv(big(s64)) * big.(A64_mp), ExpMethodGeneric()) * big.(b64_mp))
    for isherm in (true, false)
        K64_mp = arnoldi(A64_mp, b64_mp; m = 3, tol = 0, ishermitian = isherm, reorth = true)
        V64_mp = getV(K64_mp)
        X64_mp = V64_mp[:, 1:K64_mp.m]
        @test K64_mp.m == 2
        @test K64_mp.wasbreakdown
        @test opnorm(X64_mp' * X64_mp - I) < 1.0e-12
        w64_mp = expv(inv(s64), A64_mp, b64_mp; m = 3, tol = 0, ishermitian = isherm, reorth = true)
        @test w64_mp ≈ w64_mp_ref rtol = 1.0e-11
    end

    # Preserve genuine representable subnormal residuals (e.g. β = floatmin / 2)
    for T_sub in (Float32, Float64, ComplexF32, ComplexF64)
        R_sub = real(T_sub)
        f_sub = floatmin(R_sub)
        A_sub = Diagonal(T_sub[f_sub, 2 * f_sub])
        b_sub = ones(T_sub, 2)
        rtol_sub = R_sub == Float32 ? 1.0f-5 : 1.0e-12
        for isherm in (true, false)
            K_sub = arnoldi(A_sub, b_sub; m = 2, tol = 0, ishermitian = isherm, reorth = true)
            V_sub = getV(K_sub)
            X_sub = V_sub[:, 1:K_sub.m]
            @test K_sub.m == 2
            @test opnorm(X_sub' * X_sub - I) < rtol_sub
            w_sub = expv(inv(f_sub), A_sub, b_sub; m = 2, tol = 0, ishermitian = isherm, reorth = true)
            @test w_sub ≈ T_sub[exp(one(R_sub)), exp(R_sub(2))] rtol = rtol_sub
        end
    end

    # Subnormal residual path on GPU-like arrays (JLArrays disallows scalar indexing)
    f_jl = floatmin(Float32)
    A_jl = JLArray(Matrix(Diagonal(Float32[f_jl, 2 * f_jl])))
    b_jl = JLArray(ones(Float32, 2))
    for isherm in (true, false)
        w_jl = expv(inv(f_jl), A_jl, b_jl; m = 2, tol = 0, ishermitian = isherm, reorth = true)
        @test w_jl isa JLArray
        @test Array(w_jl) ≈ Float32[exp(1.0f0), exp(2.0f0)] rtol = 1.0f-5
    end

    # Subnormal operators near nextfloat(0): rescale before applyA! and projection
    for T_subop in (Float32, Float64, ComplexF32, ComplexF64)
        R_subop = real(T_subop)
        q_subop = nextfloat(zero(R_subop))
        rtol_subop = R_subop == Float32 ? 1.0f-4 : 1.0e-11
        A_sub1 = Diagonal(T_subop[3 * q_subop, 3 * q_subop, 5 * q_subop, 5 * q_subop])
        b_sub1 = ones(T_subop, 4)
        A_sub2 = Diagonal(fill(T_subop(q_subop), 3))
        b_sub2 = T_subop[1, 2, 3]
        for isherm in (true, false)
            K_sub1 = arnoldi(A_sub1, b_sub1; m = 4, tol = 0, ishermitian = isherm, reorth = true)
            X_sub1 = getV(K_sub1)[:, 1:K_sub1.m]
            @test K_sub1.m == 2
            @test K_sub1.wasbreakdown
            @test K_sub1.H[2, 1] ≈ q_subop rtol = rtol_subop
            @test K_sub1.H[1, 1] ≈ 4 * q_subop rtol = rtol_subop
            @test opnorm(X_sub1' * X_sub1 - I) < rtol_subop

            K_sub2 = arnoldi(A_sub2, b_sub2; tol = 0, ishermitian = isherm, reorth = true)
            @test K_sub2.m == 1
            @test K_sub2.wasbreakdown
            @test iszero(K_sub2.H[2, 1])

            if R_subop == Float32
                w_sub1 = expv(inv(Float64(q_subop)), A_sub1, b_sub1; m = 4, tol = 0, ishermitian = isherm, reorth = true)
                @test w_sub1 ≈ T_subop[exp(3.0), exp(3.0), exp(5.0), exp(5.0)] rtol = rtol_subop
                w_sub2 = expv(inv(Float64(q_subop)), A_sub2, b_sub2; tol = 0, ishermitian = isherm, reorth = true)
                @test w_sub2 ≈ exp(1.0) .* b_sub2 rtol = rtol_subop
            end
        end
    end

    q32_jl = nextfloat(0.0f0)
    A32_sub_jl = JLArray(Matrix(Diagonal(Float32[3 * q32_jl, 3 * q32_jl, 5 * q32_jl, 5 * q32_jl])))
    b32_sub_jl = JLArray(ones(Float32, 4))
    for isherm in (true, false)
        w32_sub_jl = expv(inv(Float64(q32_jl)), A32_sub_jl, b32_sub_jl; m = 4, tol = 0, ishermitian = isherm, reorth = true)
        @test w32_sub_jl isa JLArray
        @test Array(w32_sub_jl) ≈ Float32[exp(3.0), exp(3.0), exp(5.0), exp(5.0)] rtol = 1.0f-4
    end

    # Mixed-scale operator overflow guard inside pre-applyA! rescaling
    A_mix = Float32[2.0f0^80 -2.0f0^80; 0 1.0f-30]
    b_mix = Float32[1, 1]
    K_mix = arnoldi(A_mix, b_mix; tol = 0, ishermitian = false, reorth = true)
    @test K_mix.m == 2
    @test all(isfinite, getV(K_mix))
    @test all(isfinite, getH(K_mix))

    # BigFloat extreme scale separation (>64 DGKS passes) and identity collapse
    setprecision(256) do
        s_bf = BigFloat(2)^16384
        c_bf = BigFloat(11365)
        A_bf = BigFloat[-s_bf 0 1; 0 -s_bf 1; 1 1 c_bf * s_bf]
        b_bf = BigFloat[1, 1, 0]
        δ_bf = sqrt((c_bf + 1)^2 + 8 / s_bf^2)
        ref_bf3 = 2 * (exp((c_bf - 1 + δ_bf) / 2) - exp((c_bf - 1 - δ_bf) / 2)) / (s_bf * δ_bf)
        for isherm in (true, false)
            K_bf = arnoldi(A_bf, b_bf; ishermitian = isherm, reorth = true, tol = 0)
            @test K_bf.m == 2
            @test K_bf.wasbreakdown
            @test K_bf.H[2, 1] ≈ sqrt(BigFloat(2))
            w_bf = expv(inv(s_bf), A_bf, b_bf; ishermitian = isherm, reorth = true, tol = 0)
            @test w_bf[3] ≈ ref_bf3 rtol = 1.0e-15
        end

        # Genuine 65-pass BigFloat scale separation
        A_bf6 = diagm([fill(-3 * s_bf, 6); 625 * s_bf])
        A_bf6[1:6, end] .= 1
        A_bf6[end, 1:6] .= 1
        b_bf6 = [ones(BigFloat, 6); zero(BigFloat)]
        for isherm in (true, false)
            K_bf6 = arnoldi(A_bf6, b_bf6; m = 2, tol = 0, ishermitian = isherm, reorth = true)
            @test K_bf6.m == 2
            @test K_bf6.H[2, 1] ≈ sqrt(BigFloat(6))
        end

        # Complex BigFloat extreme scale separation (preserve small imaginary perturbation)
        A_cbf = diagm(fill(-3 * s_bf, 6))
        A_cbf[1, 1] = A_cbf[2, 2] = 0
        A_cbf[1, 2] = A_cbf[2, 1] = -3 * s_bf
        b_cbf = ones(Complex{BigFloat}, 6)
        b_cbf[1] += im / s_bf
        t_cbf = log(s_bf) / (3 * s_bf)
        for isherm in (true, false), tol_cbf in (0, 1.0e-7)
            K_cbf = arnoldi(A_cbf, b_cbf; m = 2, ishermitian = isherm, reorth = true, tol = tol_cbf)
            @test K_cbf.m == 2
            @test K_cbf.H[2, 1] ≈ sqrt(BigFloat(3))
            @test imag.(expv(t_cbf, K_cbf)[1:2]) ≈ [BigFloat(0.5), BigFloat(-0.5)] rtol = 1.0e-12
        end

        A_bf_id = Diagonal(ones(BigFloat, 2))
        b_bf_id = ones(BigFloat, 2)
        for isherm in (true, false)
            K_bf_id = arnoldi(A_bf_id, b_bf_id; ishermitian = isherm, tol = 0, reorth = true)
            @test K_bf_id.m == 1
            @test K_bf_id.wasbreakdown
            @test iszero(K_bf_id.H[2, 1])
        end
    end

    # Float16 identity orthogonality and breakdown
    for isherm in (true, false), tol_f16 in (1.0e-7, 0)
        K_f16 = arnoldi(
            Diagonal(ones(Float16, 3)), ones(Float16, 3);
            tol = tol_f16, ishermitian = isherm, reorth = true
        )
        X_f16 = Float64.(getV(K_f16)[:, 1:K_f16.m])
        @test K_f16.m == 1
        @test K_f16.wasbreakdown
        @test norm(X_f16' * X_f16 - I) < 1.0e-2
    end

    # Scaled identities with nonuniform starting vectors at tol = 0
    for (a_id, b_id) in ((floatmin(Float64), [1.0, 2.0, 3.0]), (16.0, [1.0, 6.0, 9.0]))
        for isherm in (true, false)
            K_uid = arnoldi(Diagonal(fill(a_id, 3)), b_id; ishermitian = isherm, reorth = true, tol = 0)
            @test K_uid.m == 1
            @test K_uid.wasbreakdown
            @test iszero(K_uid.H[2, 1])
        end
    end

    # Mixed-scale operator with hidden representable subnormal orthogonal component
    for T_ms in (Float32, Float64)
        q_ms = nextfloat(zero(T_ms))
        t_ms = T_ms(2)^(T_ms == Float32 ? 40 : 100)
        c_ms = T_ms(T_ms == Float32 ? 80 : 700)
        b_ms = T_ms[1, 1, 1, 1, 0]
        A_ms = diagm(T_ms[-1, -1, -1, -1, c_ms] / t_ms)
        A_ms[5, 1:4] .= q_ms
        A_ms[1:4, 5] .= q_ms
        ref_ms = T_ms == Float32 ? 4.2156447f0 : 3.6246287336069626e8
        rtol_ms = T_ms == Float32 ? 1.0f-4 : 1.0e-11
        for isherm in (true, false), scale_ms in T_ms[1, 2]
            K_ms = arnoldi(scale_ms * A_ms, b_ms; ishermitian = isherm, tol = 0, reorth = true)
            @test K_ms.m == 2
            @test K_ms.wasbreakdown
            @test K_ms.H[2, 1] ≈ scale_ms * 2 * q_ms rtol = rtol_ms
            @test expv(t_ms / scale_ms, K_ms)[5] ≈ ref_ms rtol = rtol_ms
        end
    end

    # ForwardDiff nonfinite / overflowed partials terminate cleanly
    v_dnan = ForwardDiff.Dual(0.0, NaN)
    A_dnan = [one(v_dnan) v_dnan; v_dnan one(v_dnan)]
    b_dnan = [1.0, 0.0]
    A_dovf = fill(ForwardDiff.Dual(1.0, floatmax(Float64)), 4, 4)
    b_dovf = ones(4)
    for isherm in (true, false)
        K_dnan = arnoldi(A_dnan, b_dnan; m = 1, ishermitian = isherm, reorth = true)
        @test isnan(ForwardDiff.partials(getH(K_dnan)[1, 1])[1])
        K_dovf = arnoldi(A_dovf, b_dovf; m = 1, ishermitian = isherm, reorth = true)
        @test !isfinite(ForwardDiff.partials(getH(K_dovf)[1, 1])[1])
    end

    # NaN termination guard
    for isherm in (true, false)
        K_nan = arnoldi(fill(NaN, 2, 2), ones(2); ishermitian = isherm, reorth = true)
        @test all(isnan, getV(K_nan)[:, 2])
    end
end

@testset "Scaled projections retain finite coefficients" begin
    for (T, k, n) in ((Float32, 70, 5), (Float64, 516, 3)), herm in (true, false)
        # Scaling the product to floatmax can make the projection itself overflow.
        s = prevfloat(T(2)^k)
        A = Diagonal(fill(s, n))
        b = ones(T, n)
        K = arnoldi(A, b; m = 2, ishermitian = herm, reorth = true)
        @test all(isfinite, getH(K))
        @test all(isfinite, getV(K))
        @test expv(inv(s), K) ≈ exp(one(T)) * b
    end

    # The previous Lanczos coefficient must also be representable after scaling.
    s = prevfloat(2.0^600)
    b = [1.0, 1.0 + 2.0^(-35)]
    A = Diagonal([s, -s])
    K = arnoldi(A, b; m = 2, reorth = true)
    @test all(isfinite, getH(K))
    @test all(isfinite, getV(K))
    @test phiv(inv(s), K, 1; correct = true)[:, 1] ≈ exp.([1.0, -1.0]) .* b
end

@testset "Reorthogonalization at the limits of the exponent range" begin
    for (T, k, c, l) in ((Float32, 30, 88, 80), (Float64, 100, 700, 600))
        q = nextfloat(zero(T))
        t = T(2)^k
        for herm in (true, false)
            # Roundoff in the first projection can hide the loss of q / 3 in A*x.
            b = [ones(T, 9); zero(T)]
            A = diagm([fill(-T(1.125) / t, 9); T(c) / t])
            A[end, 1:9] .= A[1:9, end] .= q
            # The invariant plane is spanned by b / 3 and the last coordinate.
            g = 3 * Float64(q) * t
            d = hypot((c + 1.125) / 2, g)
            ref = 3g * exp((c - 1.125) / 2) * sinh(d) / d
            for scale in (1, 2)
                K = arnoldi(scale * A, b; m = 2, ishermitian = herm, reorth = true, tol = 0)
                @test K.m == 2
                @test K.H[2, 1] == (3 * scale) * q
                @test expv(t / scale, K)[end] ≈ ref rtol = 100eps(T)
            end

            # Large terms cancel. The first scaling attempt overflows those terms.
            z = T(2)^l
            a = inv(t)
            B = sparse(
                T[
                    -z z -a 0 q
                    z -z 0 -a q
                    -a 0 0 0 q
                    0 -a 0 0 q
                    q q q q c / t
                ]
            )
            b4 = T[1, 1, 1, 1, 0]
            K = arnoldi(B, b4; m = 2, ishermitian = herm, reorth = true, tol = 0)
            @test K.m == 2
            @test K.H[2, 1] == 2q
            @test getV(K)[:, 1] == b4 / 2

            # A large parallel component leaves only a few safe powers of two.
            for (n, spare) in ((4, 1), (4, 4), (16, 5))
                u = [ones(T, n); zero(T)]
                s = ldexp(one(T), exponent(floatmax(T)) - spare)
                C = diagm(-s * u)
                C[end, 1:n] .= C[1:n, end] .= q
                K = arnoldi(C, u; m = 2, ishermitian = herm, reorth = true, tol = 0)
                @test K.H[2, 1] == sqrt(T(n)) * q
            end

            # Two residual entries of q / 2 have norm q / sqrt(2), which rounds to q.
            s = ldexp(one(T), exponent(floatmax(T)) - 5)
            v = T[1, 1, 1, 1, 0, 0]
            D = diagm(-s * v)
            D[5:6, 1] .= D[1, 5:6] .= q
            K = arnoldi(D, v; m = 2, ishermitian = herm, reorth = true, tol = 0)
            @test K.m == 2
            @test K.H[2, 1] == q
        end
    end
end

@testset "PhivCache reuse (issue: cache reallocated every call)" begin
    Random.seed!(0)
    n, m, k = 40, 10, 3
    A = randn(n, n) / 5
    b = randn(n)
    Ks = arnoldi(A, b; m = m)
    w = Matrix{Float64}(undef, n, k + 1)
    cache = ExponentialUtilities.PhivCache(b, m, k + 1)
    phiv!(w, 0.1, Ks, k; cache = cache)
    mem = cache.mem
    phiv!(w, 0.1, Ks, k; cache = cache)
    # A correctly-sized cache must not be reallocated on repeated calls
    @test cache.mem === mem
    # Correctness against the uncached path
    w2 = Matrix{Float64}(undef, n, k + 1)
    phiv!(w2, 0.1, Ks, k)
    @test w ≈ w2
    # An undersized cache must still grow to fit
    smallcache = ExponentialUtilities.PhivCache(b, 2, 1)
    phiv!(w, 0.1, Ks, k; cache = smallcache)
    @test w ≈ w2
end

@testset "exponential! workspace reuse in phiv!/expv!" begin
    Random.seed!(0)
    n, m = 40, 10
    A = randn(n, n) / 5
    b = randn(n)
    Ks = arnoldi(A, b; m = m)
    cache = ExponentialUtilities.PhivCache(b, m, 5)
    # Alternating phi orders (as the ETDRK/EPIRK integrators do) must reuse
    # one workspace per extended-matrix size and stay correct
    for k in (1, 3, 1, 3)
        w = Matrix{Float64}(undef, n, k + 1)
        phiv!(w, 0.1, Ks, k; cache = cache)
        @test w ≈ phiv(0.1, Ks, k)
    end
    entries = cache.expcache
    @test isconcretetype(eltype(entries)) # concretely-typed store, not Vector{Any}
    @test length(entries) == 2 # one per distinct size, not one per call
    # expv! with an ExpvCache reuses its workspace and stays correct
    ecache = ExponentialUtilities.ExpvCache{Float64}(m)
    w1 = zeros(n)
    expv!(w1, 0.1, Ks; cache = ecache)
    entries1 = ecache.expcache
    expv!(w1, 0.1, Ks; cache = ecache)
    @test ecache.expcache === entries1
    @test w1 ≈ expv(0.1, Ks)
end

@testset "get_expcache! keeps workspaces across many sizes (no thrash)" begin
    # Adaptive Krylov (phiv_timestep! with adaptive_krylov) evaluates the reduced
    # matrix exponential at a range of extended-matrix sizes as it adapts the
    # subspace dimension. The workspace store must keep the already-seen sizes
    # warm; wiping it once it exceeds a small bound made the whole working set
    # reallocate every so often, which showed up as multi-KB-per-step allocations
    # at large state sizes. This guards that a size seen earlier is still cached
    # after many distinct sizes have been requested (>16, the old wipe bound).
    m = ExponentialUtilities.ExpMethodHigham2005Base()
    cache = ExponentialUtilities.ExpvCache{Float64}(64)
    ge!(n) = ExponentialUtilities.get_expcache!(cache, zeros(n, n), m)
    first_work = ge!(4)
    for n in 5:34            # 30 further distinct sizes, all past the old bound of 16
        ge!(n)
    end
    # The size-4 workspace must be the very same object, not a reallocated one.
    @test ge!(4) === first_work
    # And a hit for an already-cached size does not allocate.
    A4 = zeros(4, 4)
    ge_hit() = ExponentialUtilities.get_expcache!(cache, A4, m)
    ge_hit()
    @test (@allocated ge_hit()) == 0
end

@testset "kiops element types" begin
    A = [-2.0 1.0; 0.5 -1.0]
    b = [1.0, 0.5]
    ref = exp(0.3 * A) * b
    w32 = kiops(0.3f0, Float32.(A), Float32.(b))[1]
    @test eltype(w32) == Float32
    @test w32 ≈ ref rtol = 1.0e-5
    Ac, bc = A + [0.2im 0.1; -0.1im 0.3im], b .+ [0.5im, -0.2im]
    @test kiops(0.3, Ac, bc)[1] ≈ exp(0.3 * Ac) * bc
    @test kiops(0.3, A, [1, 0])[1] ≈ exp(0.3 * A) * [1.0, 0.0]
end

@testset "Complex Value" begin
    n = 20
    m = 10
    for A in [
            Hermitian(rand(ComplexF64, n, n)),
            Hermitian(rand(n, n)),
            rand(ComplexF64, n, n),
            rand(n, n),
        ]
        for b in [rand(ComplexF64, n), rand(n)], t in [1.0e-2, 1.0e-2im, 1.0e-2 + 1.0e-2im]

            @test exp(t * A) * b ≈ expv(t, A, b; m = m)
        end
    end
    # An exactly Hermitian Hessenberg of complex eltype: a happy breakdown after one
    # step, and a tridiagonal one whose off-diagonals are complex
    b = ones(ComplexF64, 8)
    Ks = KrylovSubspace{ComplexF64, ComplexF64}(8, 8)
    arnoldi!(Ks, Diagonal(ones(ComplexF64, 8)), b)
    @test expv!(similar(b), 1.0, Ks) ≈ exp(1.0) * b
    Ks = KrylovSubspace{ComplexF64, ComplexF64}(8, 4)
    Ks.beta = 2.0
    Ks.V .= Matrix{ComplexF64}(I, 8, 5)
    Ks.H .= 0
    Tm = Matrix(Tridiagonal(ComplexF64[0.3 - 0.4im, 0.1im, 0.2], ComplexF64[1.0, -0.5, 0.25, 2.0], ComplexF64[0.3 + 0.4im, -0.1im, 0.2]))
    Ks.H[1:4, :] .= Tm
    for t in (0.3, 0.3 + 0.2im)
        @test expv!(similar(b), t, Ks) ≈ 2.0 * Ks.V[:, 1:4] * exp(t * Tm)[:, 1]
    end
    Kg = KrylovSubspace{ComplexF64, ComplexF64, JLArray{ComplexF64, 2}}(8, 4)
    Kg.beta = 2.0
    Kg.V .= JLArray(Matrix{ComplexF64}(I, 8, 5))
    Kg.H .= 0
    Kg.H[1:4, :] .= Tm
    for t in (0.3, 0.3 + 0.2im)
        @test Array(expv!(JLArray(zeros(ComplexF64, 8)), t, Kg)) ≈
            2.0 * Matrix{ComplexF64}(I, 8, 4) * exp(t * Tm)[:, 1]
    end
    # a complex cache over a real Hessenberg
    Ar = Matrix(SymTridiagonal([-2.0, -1.0, -3.0, -0.5], [0.4, 0.3, 0.2]))
    br = [1.0, 0.5, -0.2, 0.3]
    Kr = arnoldi(Ar, br; m = 4)
    for t in (0.3, 0.3 + 0.2im)
        @test expv!(zeros(ComplexF64, 4), t, Kr; cache = ExpvCache{ComplexF64}(4)) ≈ exp(t * Ar) * br
    end
end

@testset "Complex-time expv! cache reuse" begin
    rng = MersenneTwister(314)
    n, m = 40, 30
    A = randn(rng, ComplexF64, n, n)
    b = normalize(randn(rng, ComplexF64, n))
    for hermitian in (false, true)
        H = hermitian ? Matrix(Hermitian(A + A')) : A
        Ks = KrylovSubspace{ComplexF64, hermitian ? Float64 : ComplexF64}(n, m)
        arnoldi!(Ks, H, b; m, ishermitian = hermitian)
        for cache in (nothing, ExpvCache{ComplexF64}(2)), t in (0.01im, 0.01 - 0.02im)
            @test expv!(similar(b), t, Ks; cache) ≈ exp(t * H) * b
        end
        if hermitian
            @test expv!(similar(b), -0.01im, Ks; cache = ExpvCache{Float64}(m)) ≈ exp(-0.01im * H) * b
        end
    end

    Ar = real(A)
    br = real(b)
    Kr = arnoldi(Ar, br; m, ishermitian = false)
    for cache in (ExpvCache{Float64}(m), ExpvCache{ComplexF64}(m)), t in (0.01im, 0.01 - 0.02im)
        @test expv!(similar(b), t, Kr; cache) ≈ exp(t * Ar) * br
    end

    Ks = arnoldi(A, b; m, ishermitian = false)
    cache = ExpvCache{ComplexF64}(m)
    w = similar(b)
    alloc_expv(w, t, Ks, cache) = @allocated expv!(w, t, Ks; cache)
    for t in (0.01, -0.01im)
        for _ in 1:3
            alloc_expv(w, t, Ks, cache)
        end
    end
    real_alloc = minimum(alloc_expv(w, 0.01, Ks, cache) for _ in 1:5)
    complex_alloc = minimum(alloc_expv(w, -0.01im, Ks, cache) for _ in 1:5)
    @test complex_alloc <= real_alloc + 4096
    @test complex_alloc <= 8192

    cache = ExpvCache{ComplexF64}(m)
    @test isempty(cache.expcache)
    expv!(w, -0.01im, Ks; cache)
    @test length(cache.expcache) == 1
    workspace = only(cache.expcache)[2]
    expv!(w, -0.02im, Ks; cache)
    @test length(cache.expcache) == 1
    @test only(cache.expcache)[2] === workspace
    @test_throws ArgumentError expv!(w, -0.01im, Ks; cache = zeros(m, m))

    Kzero = arnoldi(A, zero(b); m, ishermitian = false)
    @test iszero(expv!(fill!(w, NaN), -0.01im, Kzero; cache))
end

struct MatrixOnlyExpMethod end
ExponentialUtilities.exponential!(A::Matrix{ComplexF64}, ::MatrixOnlyExpMethod) = exp(A)

struct ComplexF32OnlyExpMethod end
ExponentialUtilities.exponential!(A::StridedMatrix{ComplexF32}, ::ComplexF32OnlyExpMethod) = copyto!(A, exp(A))

struct CacheBufferExpMethod{M} end
ExponentialUtilities.exponential!(A::M, ::CacheBufferExpMethod{M}) where {M} = copyto!(A, exp(Matrix(A)))

struct SharedBufferExpMethod{T}
    mem::Vector{T}
end
function ExponentialUtilities.exponential!(A::StridedMatrix, method::SharedBufferExpMethod)
    @assert pointer(A) == pointer(method.mem)
    for i in axes(A, 1)
        A[i, i] += 1
    end
    return A
end

struct CountingExpMethod
    calls::Base.RefValue{Int}
end
function ExponentialUtilities.exponential!(A, method::CountingExpMethod)
    method.calls[] += 1
    return exp(A)
end

@testset "expv! preserves compatible cache storage" begin
    A = ComplexF64[0 0; 1 0]
    b = ComplexF64[1, 0]
    t = 0.125
    Ks = arnoldi(A, b; m = 2, ishermitian = false)
    cache = ExpvCache{ComplexF64}(2)
    Hcopy = ExponentialUtilities.get_cache(cache, 2)
    expmethod = CacheBufferExpMethod{typeof(Hcopy)}()
    @test expv!(similar(b), t, Ks; cache, expmethod) ≈ b + t * A * b
    @test expv(t, A, b; m = 2, ishermitian = false, cache, expmethod) ≈ b + t * A * b

    calls = Ref(0)
    @test expv(t, Ks; expmethod = CountingExpMethod(calls)) ≈ b + t * A * b
    @test calls[] == 1

    m = 30
    Klarge = KrylovSubspace{ComplexF64}(m + 1, m)
    Klarge.m = m
    Klarge.beta = 1.0
    Klarge.V .= Matrix{ComplexF64}(I, m + 1, m + 1)
    Klarge.H .= 0
    Klarge.H[2, 1] = 1
    cache = ExpvCache{ComplexF64}(m)
    expmethod = SharedBufferExpMethod(cache.mem)
    w = zeros(ComplexF64, m + 1)
    expected = copy(w)
    expected[1] = 1
    expected[2] = t
    alloc_shared(w, t, Ks, cache, expmethod) = @allocated expv!(w, t, Ks; cache, expmethod)
    for _ in 1:3
        alloc_shared(w, t, Klarge, cache, expmethod)
    end
    @test w ≈ expected
    @test minimum(alloc_shared(w, t, Klarge, cache, expmethod) for _ in 1:5) <= 1024
end

@testset "expv! with out-of-place exponential methods" begin
    A = ComplexF64[0 0; 1 0]
    b = ComplexF64[1, 0]
    Ks = arnoldi(A, b; m = 2, ishermitian = false)
    for expmethod in (ExpMethodNative(), ExpMethodGeneric(), MatrixOnlyExpMethod()),
            t in (0.1, 0.1 + 0.2im), cache in (nothing, ExpvCache{ComplexF64}(1))
        @test expv!(similar(b), t, Ks; cache, expmethod) ≈ b + t * A * b
    end

    A32 = ComplexF32[0 0; 1 0]
    b32 = ComplexF32[1, 0]
    Ks32 = arnoldi(A32, b32; m = 2, ishermitian = false)
    t = 0.125
    for cache in (nothing, ExpvCache{ComplexF32}(1))
        expmethod = ComplexF32OnlyExpMethod()
        @test expv!(similar(b32), t, Ks32; cache, expmethod) ≈ b32 + t * A32 * b32
        @test expv(t, A32, b32; m = 2, ishermitian = false, cache, expmethod) ≈ b32 + t * A32 * b32
    end

    A16 = ComplexF16[1 0; 1 1]
    b16 = ComplexF16[1, 0]
    Ks16 = arnoldi(A16, b16; m = 2, ishermitian = false)
    for t in (Float16(0.125), ComplexF16(0.125, 0.25)),
            cache in (nothing, ExpvCache{ComplexF16}(1))
        w = zeros(ComplexF32, 2)
        expected = exp(ComplexF64(t)) * ComplexF64[1, t]
        @test expv!(w, t, Ks16; cache, expmethod = ExpMethodNative()) ≈ expected atol = 12eps(Float32) rtol = 0
    end

    Aint = ComplexF64[1 0; 1 1]
    Ksint = arnoldi(Aint, b; m = 2, ishermitian = false)
    for t in (1, im), expmethod in (ExpMethodNative(), ExpMethodGeneric())
        cache = ExpvCache{Complex{Int}}(1)
        @test expv!(similar(b), t, Ksint; cache, expmethod) ≈ exp(t) * ComplexF64[1, t]
    end
end

@testset "kiops at several output times" begin
    A = [-2.0 1.0; 0.5 -1.0]
    b = [1.0, 0.5]
    for ts in ([0.2, 0.5], [0.2 0.5])
        w = kiops(ts, A, b)[1]
        @test size(w) == (2, 2)
        @test w[:, 1] ≈ exp(0.2 * A) * b
        @test w[:, 2] ≈ exp(0.5 * A) * b
    end
    # enough Krylov substeps that output times are passed between restarts
    n = 60
    A = 50 * Matrix(SymTridiagonal(-2 * ones(n), ones(n - 1)))
    b = collect(range(-1, 1; length = n))
    ts = collect(range(0.5, 5.0; length = 10))
    w, stats = kiops(ts, A, b; mmax = 12)
    @test stats[1] > 1
    @test all(w[:, i] ≈ exp(ts[i] * A) * b for i in eachindex(ts))
end

@testset "Adaptive Krylov" begin
    # Internal time-stepping for Krylov (with adaptation)
    n = 100
    K = 4
    t = 5.0
    tol = 1.0e-7
    A = spdiagm(-1 => ones(n - 1), 0 => -2 * ones(n), 1 => ones(n - 1))
    # This input puts the first Arnoldi step just inside the adaptation acceptance
    # boundary, so it exercises the safety factor on the estimated norm scale.
    B = randn(Random.Xoshiro(14), n, K + 1)
    Phi_half = phi(t / 2 * A, K)
    Phi = phi(t * A, K)
    uhalf_exact = sum((t / 2)^i * Phi_half[i + 1] * B[:, i + 1] for i in 0:K)
    u_exact = sum(t^i * Phi[i + 1] * B[:, i + 1] for i in 0:K)
    U = phiv_timestep([t / 2, t], A, B; adaptive = true, tol = tol)
    @test norm(U[:, 1] - uhalf_exact) / norm(uhalf_exact) < tol
    @test norm(U[:, 2] - u_exact) / norm(u_exact) < tol
    # a sorted range needs no `sort!`, which it does not support
    @test phiv_timestep!(similar(U), range(t / 2, t; length = 2), A, B; adaptive = true, tol = tol) == U
    # p = 0 special case (expv_timestep)
    u_exact = Phi[1] * B[:, 1]
    u = expv_timestep(t, A, B[:, 1]; adaptive = true, tol = tol, opnorm = opnorm)
    @test_nowarn expv_timestep(
        t, A, B[:, 1]; adaptive = true, tol = tol,
        opnorm = opnorm(A, Inf)
    )
    @test norm(u - u_exact) / norm(u_exact) < tol
end

@testset "matrix-free default tolerance (Arnoldi estimate)" begin
    # A matrix wrapper whose `opnorm` throws, but which supports the operations
    # the Krylov time stepper needs. The default tolerance scale is estimated
    # matrix-free from the Arnoldi Hessenberg, so it must run on this operator
    # without ever calling `opnorm`.
    struct NoOpnorm{T, M <: AbstractMatrix{T}} <: AbstractMatrix{T}
        A::M
    end
    Base.size(A::NoOpnorm) = size(A.A)
    Base.getindex(A::NoOpnorm, I...) = getindex(A.A, I...)
    LinearAlgebra.mul!(y, A::NoOpnorm, x) = mul!(y, A.A, x)
    LinearAlgebra.ishermitian(A::NoOpnorm) = ishermitian(A.A)
    LinearAlgebra.opnorm(::NoOpnorm, ::Real) = error("opnorm intentionally unsupported")

    n = 50
    t = 3.0
    tol = 1.0e-7
    Ad = spdiagm(-1 => ones(n - 1), 0 => -2 * ones(n), 1 => ones(n - 1))
    b = randn(n)
    u_exact = exp(Matrix(t * Ad)) * b

    # Default (matrix-free) path is accurate on a matrix that supports opnorm...
    u_def = expv_timestep(t, Ad, b; adaptive = true, tol = tol)
    @test norm(u_def - u_exact) / norm(u_exact) < 1.0e-5

    # ...and runs on an operator with no `opnorm` method at all -- the point of
    # the default no longer evaluating `opnorm(A, Inf)`.
    A = NoOpnorm(Matrix(Ad))
    u_mf = expv_timestep(t, A, b; adaptive = true, tol = tol)
    @test norm(u_mf - u_exact) / norm(u_exact) < 1.0e-5

    # A scalar `opnorm` override still selects the explicit operator-norm path.
    u_ovr = expv_timestep(
        t, A, b; adaptive = true, tol = tol, opnorm = opnorm(Ad, Inf)
    )
    @test norm(u_ovr - u_exact) / norm(u_exact) < 1.0e-5
end

@testset "Krylov for Hermitian matrices" begin
    # Hermitian matrices have real spectra. Ensure that the subspace
    # matrix is representable as a real matrix.

    n = 100
    m = 15
    tol = 1.0e-14

    e = ones(n)
    p = -im * Tridiagonal(-e[2:end], 0e, e[2:end])

    KsA = KrylovSubspace{ComplexF64}(n, m)
    KsL = KrylovSubspace{ComplexF64, Float64}(n, m)

    v = rand(ComplexF64, n)

    arnoldi!(KsA, p, v)
    lanczos!(KsL, p, v)

    AH = view(KsA.H, 1:(KsA.m), 1:(KsA.m))
    LH = view(KsL.H, 1:(KsL.m), 1:(KsL.m))

    @test norm(AH - LH) / norm(AH) < tol
end

@testset "Alternative Lanczos expv Interface" begin
    # Fixed seed so this input exercises the absolute bound.
    Random.seed!(903)
    n = 300
    m = 30

    A = Hermitian(rand(n, n))
    b = rand(ComplexF64, n)
    dt = 0.1

    atol = 1.0e-10
    rtol = 1.0e-10
    # Assertion below is absolute-only; request the same from the solver so the
    # stopping rule is atol (not atol + rtol*norm(b)).
    w = expv(-im, dt * A, b, m = m, tol = atol, rtol = 0.0, mode = :error_estimate)

    function fullexp(A, v)
        # a distinct name: assigning to `w` here would capture and overwrite
        # the testset-local `w` above, making the comparison below vacuous
        wfull = similar(v)
        eA = exp(A)
        mul!(wfull, eA, v)
        wfull
    end

    w′ = fullexp(-im * dt * A, b)

    δw = norm(w - w′)
    @test δw < atol
    @test δw / abs(1.0e-16 + norm(w)) < rtol

    z = zeros(ComplexF64, n)
    wz = expv(-im, dt * A, z, m = m, tol = atol, rtol = rtol, mode = :error_estimate)
    @test norm(wz) == 0
end

@testset "Preallocated symmetric tridiagonal eigensolver" begin
    using ExponentialUtilities: StegrCache, expT!, symtridiag_eigen!

    function tridiag_case(R, n)
        α = randn(R, n)
        β = randn(R, n)
        return α, β, SymTridiagonal(α, β[1:(n - 1)])
    end

    # measured inside functions so the calls are statically dispatched; at
    # testset scope the loop variables are boxed and the dispatch itself allocates
    alloc_eigen(d, e, Z) = @allocated symtridiag_eigen!(d, e, Z)
    alloc_expT(α, β, t, cache) = @allocated expT!(α, β, t, cache)

    Random.seed!(5)
    @testset "matches eigen ($R, n=$n)" for R in (Float64, Float32), n in (1, 2, 3, 7, 30)
        α, β, T = tridiag_case(R, n)
        d = copy(α)
        e = copy(β)
        Z = Matrix{R}(I, n, n)
        symtridiag_eigen!(d, e, Z)
        @test sort(d) ≈ eigvals(T)
        @test Z' * Z ≈ I
        @test Z * Diagonal(d) * Z' ≈ Matrix(T)
        @test alloc_eigen(d, e, Z) == 0
    end

    @testset "degenerate matrices" begin
        # already diagonal, and clusters of equal eigenvalues
        for T in (
                SymTridiagonal([1.0, 2.0, 3.0], [0.0, 0.0]),
                SymTridiagonal(fill(2.0, 5), zeros(4)),
                SymTridiagonal([1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0]),
            )
            n = size(T, 1)
            d = copy(T.dv)
            e = vcat(T.ev, 0.0)
            Z = Matrix{Float64}(I, n, n)
            symtridiag_eigen!(d, e, Z)
            @test sort(d) ≈ eigvals(T)
            @test Z * Diagonal(d) * Z' ≈ Matrix(T)
        end
    end

    @testset "expT! ($T)" for T in (Float64, ComplexF64, Float32, ComplexF32)
        R = real(T)
        n = 30
        cache = StegrCache(T, n)
        t = T <: Complex ? -im * R(0.7) : R(0.7)
        for j in (1, 2, 5, 13, n)
            α, β, Tj = tridiag_case(R, j)
            α0, β0 = copy(α), copy(β)
            expT!(α, β, t, cache)
            @test α == α0
            @test β == β0
            ref = exp(t * Matrix(Tj))[:, 1]
            @test cache.v[1:j] ≈ ref rtol = 100 * eps(R) * j
        end
        α, β, _ = tridiag_case(R, n)
        @test alloc_expT(α, β, t, cache) == 0
    end
end

@testset "expv error-estimate mode preserves the input array type" begin
    # JLArrays is the reference GPUArrays backend and disallows scalar indexing, so a
    # host-backed Krylov basis makes these calls throw rather than silently work.
    Random.seed!(11)
    n = 120
    A = Matrix(Hermitian(rand(n, n))) ./ 10
    b = rand(ComplexF64, n)
    kw = (m = 30, tol = 1.0e-10, rtol = 1.0e-10, mode = :error_estimate)
    wref = expv(-im, A, b; kw...)

    w = expv(-im, JLArray(A), JLArray(b); kw...)
    @test w isa JLArray
    @test Array(w) ≈ wref rtol = 1.0e-10

    # the in-place entry point with an explicitly device-resident subspace
    Ks = KrylovSubspace{ComplexF64, Float64, JLArray{ComplexF64, 2}}(n, 30)
    wd = JLArray(similar(b))
    expv!(
        wd, -im, JLArray(A), JLArray(b), Ks, get_subspace_cache(Ks);
        atol = 1.0e-10, rtol = 1.0e-10, ishermitian = true
    )
    @test Array(wd) ≈ wref rtol = 1.0e-10
end

module ExternalMatrixFreeOperator
    using LinearAlgebra
    export Operator

    struct Operator{T, M <: AbstractMatrix{T}}
        data::M
    end

    Base.eltype(::Operator{T}) where {T} = T
    Base.size(A::Operator, dim::Integer) = size(A.data, dim)
    LinearAlgebra.mul!(y::AbstractVector, A::Operator, x::AbstractVector) =
        mul!(y, A.data, x)
    LinearAlgebra.ishermitian(A::Operator) = ishermitian(A.data)
end

@testset "Matrix-free operator generic interface" begin
    Random.seed!(123)
    n = 20
    for ishermitian in (false, true)
        A = rand(ComplexF64, n, n)
        M = ishermitian ? A'A : A
        Op = ExternalMatrixFreeOperator.Operator(M)
        b = rand(ComplexF64, n)
        Ks = arnoldi(Op, b; ishermitian, tol = 1.0e-12)
        pv = phiv(0.01, Ks, 2)
        pv′ = hcat(map(A -> A * b, phi(0.01Op.data, 2))...)

        @test pv ≈ pv′ atol = 1.0e-12
        @test expv(0.01, Op, b; m = n, ishermitian) ≈ exp(0.01M) * b atol = 1.0e-12
    end
end

@testset "Issue 206 - Double64 with pade order 13" begin
    using ExponentialUtilities: pade_order_for_type, _needs_higher_order

    # Double64 has ~106 bits precision, which is > 64 so _needs_higher_order returns true,
    # but pade_order_for_type returns 13, which previously caused infinite recursion
    @test _needs_higher_order(Double64) == true
    @test pade_order_for_type(Double64) == 13

    # Test that exponential! doesn't cause infinite recursion with matrices
    # (The original issue used vectors which have additional opnorm issues)
    A = Double64[1.0 0.5; 0.5 1.0]
    A_float = [Float64(A[i, j]) for i in 1:2, j in 1:2]
    result_matrix = exponential!(copy(A), ExpMethodGeneric{Val{13}()}())
    expected = exp(A_float)
    result_float = [Float64(result_matrix[i, j]) for i in 1:2, j in 1:2]
    @test result_float ≈ expected rtol = 1.0e-14

    # Test with default ExpMethodGeneric() as well
    result_default = exponential!(copy(A), ExpMethodGeneric())
    result_default_float = [Float64(result_default[i, j]) for i in 1:2, j in 1:2]
    @test result_default_float ≈ expected rtol = 1.0e-14

    # Test scalar case (which doesn't need opnorm)
    scalar_result = exponential!(Double64(1.0), ExpMethodGeneric{Val{13}()}())
    @test Float64(scalar_result) ≈ exp(1.0) rtol = 1.0e-14
end

@testset "Krylov cache reuse is non-allocating and size-independent" begin
    # Regression guard for the workspace-reuse fixes (PhivCache/ExpvCache no
    # longer reallocate the phiv/exp scratch buffers on every call). AllocCheck's
    # static check_allocs cannot certify this: the workspace is allocated lazily
    # on the first cache miss and reused afterwards, which is a runtime/temporal
    # property invisible to static analysis (and LinearSolve/BLAS/the dynamic
    # dispatch over the heterogeneous expcache store are flagged regardless). The
    # meaningful invariant is instead measured at runtime: after warmup the
    # per-call allocation is a small constant that does NOT grow with the problem
    # size n. Before the fix it scaled as O(n^2) plus a LinearSolve init per call.
    m = 30

    # Deterministic, non-symmetric operator so arnoldi takes the general (Higham)
    # path rather than the Lanczos/eigen path that the workspace fix does not touch.
    mkA(n) = [
        i == j ? -2.0 : 0.1 / (1 + abs(i - j)) * (i < j ? 1.0 : 0.5)
            for i in 1:n, j in 1:n
    ]

    # `minimum` over repeated calls filters one-off JIT/first-execution
    # allocations; the buffers are all preallocated before the measured loop.
    function phiv_alloc(n; k = 3)
        A = mkA(n)
        b = [1.0 / i for i in 1:n]
        Ks = arnoldi(A, b; m = m)
        w = Matrix{Float64}(undef, n, k + 1)
        cache = ExponentialUtilities.PhivCache(b, m, k + 1)
        for _ in 1:3
            phiv!(w, 0.1, Ks, k; cache = cache)
        end
        return minimum(@allocated(phiv!(w, 0.1, Ks, k; cache = cache)) for _ in 1:5)
    end

    function expv_alloc(n)
        A = mkA(n)
        b = [1.0 / i for i in 1:n]
        Ks = arnoldi(A, b; m = m)
        w = zeros(n)
        cache = ExponentialUtilities.ExpvCache{Float64}(m)
        for _ in 1:3
            expv!(w, 0.1, Ks; cache = cache)
        end
        return minimum(@allocated(expv!(w, 0.1, Ks; cache = cache)) for _ in 1:5)
    end

    function phiv_timestep_alloc(n; p = 1)
        A = mkA(n)
        B = [1.0 / (i + j) for i in 1:n, j in 1:(p + 1)]
        u = zeros(n)
        caches = ExponentialUtilities._phiv_timestep_caches(u, m, p)
        kws = (; m = m, caches = caches, tau = 0.0, tol = 1.0e-7, adaptive = false)
        for _ in 1:3
            phiv_timestep!(u, 0.05, A, B; kws...)
        end
        return minimum(@allocated(phiv_timestep!(u, 0.05, A, B; kws...)) for _ in 1:5)
    end

    # Structural reuse check -- the primary, version- and dependency-independent
    # guard. After warmup, repeated calls must neither grow the exponential!
    # workspace store nor swap out the flat scratch buffer. This directly tests
    # the fixes for per-call PhivCache buffer reallocation and per-call workspace
    # reallocation (which a byte count cannot reliably catch, since a reallocated
    # workspace is a size-independent ~15 KB constant that varies by Julia and
    # LinearSolve version).
    @testset "workspace and scratch buffers keep their identity across calls" begin
        A = mkA(300)
        b = [1.0 / i for i in 1:300]
        Ks = arnoldi(A, b; m = m)

        w = Matrix{Float64}(undef, 300, 4)
        pcache = ExponentialUtilities.PhivCache(b, m, 4)
        phiv!(w, 0.1, Ks, 3; cache = pcache)  # warm
        pmem = pointer(pcache.mem)
        pworkspaces = length(pcache.expcache)
        for _ in 1:5
            phiv!(w, 0.1, Ks, 3; cache = pcache)
        end
        @test pointer(pcache.mem) == pmem              # flat buffer not reallocated
        @test length(pcache.expcache) == pworkspaces   # no new workspace per call

        wv = zeros(300)
        ecache = ExponentialUtilities.ExpvCache{Float64}(m)
        expv!(wv, 0.1, Ks; cache = ecache)  # warm
        emem = pointer(ecache.mem)
        eworkspaces = length(ecache.expcache)
        for _ in 1:5
            expv!(wv, 0.1, Ks; cache = ecache)
        end
        @test pointer(ecache.mem) == emem
        @test length(ecache.expcache) == eworkspaces
    end

    # Size-independence: equal per-call allocation at a small and a large n proves
    # the scratch buffers do not scale with the problem size (before the fix this
    # scaled as O(n^2)/call). Holds on every Julia version and platform.
    #
    # No absolute byte ceiling is asserted: the per-call constant is 0 on modern
    # x86 but a few KB where the compiler does not fully optimize the very large
    # (~1200-character) concrete workspace-cache type (Julia 1.10, and some macOS
    # builds). That constant is size-independent and does not indicate a
    # reallocation regression -- the structural check above is the guard for that.
    for f in (phiv_alloc, expv_alloc, phiv_timestep_alloc)
        f(32)                         # compile the whole path before measuring
        @test f(64) == f(1024)        # independent of n -> buffers reused
    end
end

@testset "ExpMethodHigham2005Base across BlasFloat types" begin
    # exponential!(_, ExpMethodHigham2005Base) is defined for every
    # `T <: BlasFloat`. The Padé coefficients are stored once as `Float64` tuples
    # and converted to `T` in `_pade_evaluate!`, and the balancing workspace is
    # element-type specific. Exercise all four types across every Padé
    # norm range (the scale factor selects the branch) plus the scaling-squaring
    # path, checking against a high-precision reference.
    meth = ExpMethodHigham2005Base()
    Random.seed!(7)
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = real(T) == Float32 ? 1.0f-4 : 1.0e-11
        for scale in (3.0, 1.5, 0.5, 0.1, 0.005)  # C13, C9, C7, C5, C3 branches
            n = 40
            A0 = T <: Complex ? (randn(real(T), n, n) + im * randn(real(T), n, n)) :
                randn(T, n, n)
            A = T(scale) .* A0 ./ opnorm(A0, 1)
            ref = exp(Matrix{ComplexF64}(A))
            E = exponential!(copy(A), meth)
            @test E isa Matrix{T}
            @test norm(ComplexF64.(E) - ref) / norm(ref) < tol
        end
    end
end
