# Certified 5-product polynomial kernels for phi_1, phi_2, and phi_3.
#
# Each kernel evaluates a degree-32 polynomial using 5 matrix-matrix products
# whose Taylor expansion agrees with phi_p(A) = sum_{j>=0} A^j / (j+p)!
# through A^24 (compared to degree 12 for 5-product Paterson--Stockmeyer).
#
# Scheme form (with Y = A_s / s_k):
#   B_0 = I, B_1 = Y, B_2 = Y * Y                               (product 1)
#   B_{k+1} = (sum_{j<=k} a_{kj} B_j) * (sum_{j<=k} b_{kj} B_j) (products 2..5)
#   phi_p(A_s) ≈ sum_{j<=6} c_j B_j
#
# Coefficients (MIT license) from Frostbyrne/matrix-exp-schemes
# (DOI: 10.5281/zenodo.24943348), cert/phi{1,2,3}_m5d24.json.
# Each certificate was verified by an interval Krawczyk existence proof and
# independent exact-rational expansion (and re-verified in 256-bit BigFloat).
#
# Note: theta_fwd is the forward truncation threshold
#   max { x : sum_{j>24} |p_j - c_j| x^j <= u * sum c_j x^j }, u = 2^-53.

const _PHI1_KERNEL_INV_S = 0.11324999999999999
const _PHI1_KERNEL_THETA = 3.373210047396051
const _PHI1_KERNEL_PARAMS = (
    # a2
    -0.01455266029264375,
    0.05670688981271553,
    -1.4567568147300622,
    # b2
    -1.844638335312268,
    0.8367515913200207,
    0.3895548246426472,
    # a3
    -0.3582594857409512,
    -0.7521126592921932,
    -1.0394197320071874,
    0.22047265807197008,
    # b3
    1.1071278723101674,
    -0.6778909061040954,
    -3.2786445338432064,
    0.9217205730179786,
    # a4
    -1.0000474977885967,
    -0.8253386510290434,
    -4.566761538279047,
    0.7213130711140477,
    -0.20564054564542877,
    # b4
    -0.6542995427349343,
    -1.6212757064962044,
    -2.462530502870582,
    0.5535098516021585,
    -0.32707461876330785,
    # a5
    2.013973096757754,
    10.252134350546603,
    7.402583146198192,
    -0.8842618140290519,
    5.6936154824452645,
    0.25900290130891085,
    # b5
    -0.3941807886554776,
    2.0680825550869812,
    7.095219504438112,
    -1.2543754255694366,
    1.531193305364981,
    1.1194425723493557,
    # c
    0.10402831505800109,
    2.712297780496326,
    -4.072194457592164,
    2.2889472607094032,
    -0.005017259348565769,
    1.7728957108494936,
    0.25286041333863823,
)

const _PHI2_KERNEL_INV_S = 0.11324999999999999
const _PHI2_KERNEL_THETA = 3.6873482739364194
const _PHI2_KERNEL_PARAMS = (
    # a2
    -0.8569509810655297,
    -0.3395829696867406,
    -0.16400040095091414,
    # b2
    -0.21840471930619573,
    0.02573001054653418,
    -0.7705538811404254,
    # a3
    -2.2427531150201045,
    -0.3681312751123452,
    0.22069103773006382,
    -1.2889756053800865,
    # b3
    0.20129264675797945,
    -0.6643431474277006,
    0.4756627862251516,
    -0.9426376166801419,
    # a4
    0.825753765996815,
    -1.7058719693513769,
    -0.49291597988165514,
    -1.7953399556257374,
    -0.5737335763332727,
    # b4
    0.725964242810032,
    0.6802340698777197,
    -0.389130534033871,
    0.1791778239105719,
    -0.4930651528754594,
    # a5
    -0.11180827062328183,
    1.0455077951059375,
    -1.4920115765731752,
    -0.6955518827699286,
    -2.115710203312532,
    -0.6210030479268874,
    # b5
    3.9504122319721806,
    2.365194570141404,
    -4.324364067662282,
    4.631373989628454,
    -3.095469449356022,
    -0.07869181365407418,
    # c
    0.7635510726408072,
    -3.038140501831702,
    3.194095781103778,
    1.533924918862794,
    5.077055339472294,
    1.0808470593035382,
    0.373387358591504,
)

const _PHI3_KERNEL_INV_S = 0.11324999999999999
const _PHI3_KERNEL_THETA = 3.9048066051272894
const _PHI3_KERNEL_PARAMS = (
    # a2
    -0.0010037191458754206,
    -0.5022744980336697,
    -4.0384431873219535,
    # b2
    -8.556271095212228e-7,
    -0.01328173498193114,
    -0.014766655170405091,
    # a3
    -1.6674095647526748e-7,
    0.5656021621964334,
    1.7873128014428867,
    5.1479899307767605,
    # b3
    -0.11710387400081089,
    -0.4772792788283189,
    0.2807446094340093,
    -1.1440498670987203,
    # a4
    -0.04956194674822679,
    1.2679724985532626,
    -0.5172438742137077,
    -5.35259632894136,
    0.6132838275601739,
    # b4
    0.9746842803236049,
    5.015931274983989,
    1.5164773797974822,
    5.332659850239629,
    -0.23629431721066033,
    # a5
    -16.781965475042284,
    -1.906393413827506,
    -9.11747691767619,
    -5.149878276989195,
    1.6674786254370872,
    1.5215226297163158,
    # b5
    -5.536534866276727,
    8.206987010362527,
    8.585628240449438,
    5.5425815248167,
    -2.492956199863402,
    -0.7015866872880648,
    # c
    1.2099080296586515,
    -1.0538933478428258,
    -0.45275641847928955,
    6.0408930456602485,
    0.07612721235984589,
    0.001250853327601623,
    -0.011247280556145572,
)

@inline function _phi_kernel_data(p::Integer)
    return if p == 1
        (_PHI1_KERNEL_INV_S, _PHI1_KERNEL_THETA, _PHI1_KERNEL_PARAMS)
    elseif p == 2
        (_PHI2_KERNEL_INV_S, _PHI2_KERNEL_THETA, _PHI2_KERNEL_PARAMS)
    else
        (_PHI3_KERNEL_INV_S, _PHI3_KERNEL_THETA, _PHI3_KERNEL_PARAMS)
    end
end

# Recovery forms phi_0 = A_s phi_1 + I and squares s times, which loses about
# 2^s * eps(Float64) of relative accuracy on entries that are small next to
# ||A||_1. Beyond _PHI_KERNEL_SMAX the scaling is not certified and the caller
# uses the Pade path (info == 1).
const _PHI_KERNEL_SMAX = 24

@inline _phi_kernel_certify_s(s::Integer) = s <= _PHI_KERNEL_SMAX ? (s, 0) : (s, 1)

# Select scaling exponent s for the 5-product degree-24+ kernel using
# Al-Mohy--Liu's alpha_r sequence (r_max = 5) so highly non-normal matrices
# avoid overscaling. Short-circuits when opnorm(A, 1) <= theta (no matrix
# products needed since alpha_r <= opnorm(A, 1)). Returns (s, info) with info
# 0 for certified scaling, -1 for a non-finite input and 1 when s exceeds
# _PHI_KERNEL_SMAX.
function _phi_kernel_select_s!(cache::PhiPadeCache, A::AbstractMatrix, theta::Float64)
    nA = opnorm(A, 1)
    isfinite(nA) || return 0, -1
    nA <= theta && return 0, 0
    r_max = 5
    eta = cache.eta
    mul!(cache.pow1, A, A)
    eta[1] = opnorm(cache.pow1, 1)^(1 / 2)
    cur, oth = cache.pow1, cache.pow2
    for j in 2:r_max
        mul!(oth, cur, A)
        eta[j] = opnorm(oth, 1)^(1 / (j + 1))
        cur, oth = oth, cur
    end
    alpha = Inf
    for j in 1:(r_max - 1)
        aj = max(eta[j], eta[j + 1])
        aj < alpha && (alpha = aj)
    end
    scale_val = (alpha > 0 && isfinite(alpha)) ? min(nA, alpha) : nA
    scale_val <= theta && return 0, 0
    return _phi_kernel_certify_s(max(ceil(Int, log2(scale_val / theta)), 0))
end

function _phi_kernel_select_s(A::AbstractMatrix, theta::Float64)
    nA = opnorm(A, 1)
    isfinite(nA) || return 0, -1
    nA <= theta && return 0, 0
    r_max = 5
    eta = Vector{Float64}(undef, r_max)
    P = A * A
    eta[1] = opnorm(P, 1)^(1 / 2)
    for j in 2:r_max
        P = P * A
        eta[j] = opnorm(P, 1)^(1 / (j + 1))
    end
    alpha = Inf
    for j in 1:(r_max - 1)
        aj = max(eta[j], eta[j + 1])
        aj < alpha && (alpha = aj)
    end
    scale_val = (alpha > 0 && isfinite(alpha)) ? min(nA, alpha) : nA
    scale_val <= theta && return 0, 0
    return _phi_kernel_certify_s(max(ceil(Int, log2(scale_val / theta)), 0))
end

@inline function _phi_kcomb3!(dst, c, o, B1, B2)
    c0, c1, c2 = c[o + 1], c[o + 2], c[o + 3]
    @. dst = c1 * B1 + c2 * B2
    @inbounds for d in 1:size(dst, 1)
        dst[d, d] += c0
    end
    return dst
end

@inline function _phi_kcomb4!(dst, c, o, B1, B2, B3)
    c0, c1, c2, c3 = c[o + 1], c[o + 2], c[o + 3], c[o + 4]
    @. dst = c1 * B1 + c2 * B2 + c3 * B3
    @inbounds for d in 1:size(dst, 1)
        dst[d, d] += c0
    end
    return dst
end

@inline function _phi_kcomb5!(dst, c, o, B1, B2, B3, B4)
    c0, c1, c2, c3, c4 = c[o + 1], c[o + 2], c[o + 3], c[o + 4], c[o + 5]
    @. dst = c1 * B1 + c2 * B2 + c3 * B3 + c4 * B4
    @inbounds for d in 1:size(dst, 1)
        dst[d, d] += c0
    end
    return dst
end

@inline function _phi_kcomb6!(dst, c, o, B1, B2, B3, B4, B5)
    c0, c1, c2, c3, c4, c5 = c[o + 1], c[o + 2], c[o + 3], c[o + 4], c[o + 5], c[o + 6]
    @. dst = c1 * B1 + c2 * B2 + c3 * B3 + c4 * B4 + c5 * B5
    @inbounds for d in 1:size(dst, 1)
        dst[d, d] += c0
    end
    return dst
end

@inline function _phi_kcomb7!(dst, c, o, B1, B2, B3, B4, B5, B6)
    c0, c1, c2, c3, c4, c5, c6 = c[o + 1], c[o + 2], c[o + 3], c[o + 4], c[o + 5], c[o + 6],
        c[o + 7]
    @. dst = c1 * B1 + c2 * B2 + c3 * B3 + c4 * B4 + c5 * B5 + c6 * B6
    @inbounds for d in 1:size(dst, 1)
        dst[d, d] += c0
    end
    return dst
end

# In-place evaluation of the 5-product degree-24+ kernel for phi_p(A_s),
# writing the scaled matrix A_s into cache.As and phi_p(A_s) into out_p.
# Returns (s, info) where info == 0 on success, -1 on non-finite input/output
# and 1 when the scaling is not certified.
function _phi_almohy_kernel_eval!(out_p::AbstractMatrix, A::AbstractMatrix, p::Integer, cache::PhiPadeCache)
    inv_s, theta, c = _phi_kernel_data(p)
    s, info = _phi_kernel_select_s!(cache, A, theta)
    info == 0 || return s, info
    As = cache.As
    @. As = A / exp2(s)
    Y = cache.tmp
    @. Y = As * inv_s
    B2, B3, B4, B5, B6 = cache.Apow[2], cache.Apow[3], cache.Apow[4], cache.Apow[5],
        cache.Apow[6]
    L, R = cache.Nm, cache.Dm
    mul!(B2, Y, Y)
    _phi_kcomb3!(L, c, 0, Y, B2)
    _phi_kcomb3!(R, c, 3, Y, B2)
    mul!(B3, L, R)
    _phi_kcomb4!(L, c, 6, Y, B2, B3)
    _phi_kcomb4!(R, c, 10, Y, B2, B3)
    mul!(B4, L, R)
    _phi_kcomb5!(L, c, 14, Y, B2, B3, B4)
    _phi_kcomb5!(R, c, 19, Y, B2, B3, B4)
    mul!(B5, L, R)
    _phi_kcomb6!(L, c, 24, Y, B2, B3, B4, B5)
    _phi_kcomb6!(R, c, 30, Y, B2, B3, B4, B5)
    mul!(B6, L, R)
    _phi_kcomb7!(out_p, c, 36, Y, B2, B3, B4, B5, B6)
    all(isfinite, out_p) || return s, -1
    return s, 0
end

# Out-of-place container-preserving counterpart (e.g. for SMatrix inputs).
function _phi_kernel_eval(As::AbstractMatrix, p::Integer)
    inv_s, _, c = _phi_kernel_data(p)
    B0 = one(As)
    B1 = As .* inv_s
    B2 = B1 * B1
    L2 = c[1] * B0 + c[2] * B1 + c[3] * B2
    R2 = c[4] * B0 + c[5] * B1 + c[6] * B2
    B3 = L2 * R2
    L3 = c[7] * B0 + c[8] * B1 + c[9] * B2 + c[10] * B3
    R3 = c[11] * B0 + c[12] * B1 + c[13] * B2 + c[14] * B3
    B4 = L3 * R3
    L4 = c[15] * B0 + c[16] * B1 + c[17] * B2 + c[18] * B3 + c[19] * B4
    R4 = c[20] * B0 + c[21] * B1 + c[22] * B2 + c[23] * B3 + c[24] * B4
    B5 = L4 * R4
    L5 = c[25] * B0 + c[26] * B1 + c[27] * B2 + c[28] * B3 + c[29] * B4 + c[30] * B5
    R5 = c[31] * B0 + c[32] * B1 + c[33] * B2 + c[34] * B3 + c[35] * B4 + c[36] * B5
    B6 = L5 * R5
    return c[37] * B0 + c[38] * B1 + c[39] * B2 + c[40] * B3 + c[41] * B4 +
        c[42] * B5 + c[43] * B6
end
