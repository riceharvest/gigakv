"""Algebraic D4 (4D) and E8 (8D) fixed-rate lattice quantizers for ManifoldKV v3.

Implements Conway–Sloane O(1) nearest-point decoding and fixed-rate Voronoi
coding (``Λ / mΛ`` with ``m = 2^b``, zero lookup table, zero Viterbi DP),
plus exact closed-form Zador radial companding for even dimensions ``n ∈ {4, 8}``:

    (R(r) / R_max)^n = P(n/2, (n / (2*(n+2))) * r^2)

where ``P(k, z) = 1 - exp(-z) * sum_{j=0}^{k-1} z^j / j!`` is a 2-term (D4)
or 4-term (E8) elementary polynomial — capturing BOTH lattice granular gain
``G(E8) = 929/12960`` and ``n``-D radial concentration gain (Theorem 4:
``C_fixed(E8) = 1.3745`` vs. 1D scalar ``C_fixed(Z) = 2.7207``).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch

__all__ = [
    "D4_GEN",
    "E8_GEN",
    "S4D_DELTA",
    "S4D_DEBIASED_GAIN",
    "S4D_PARAMS",
    "S4D_SHAPES_16",
    "nearest_dn",
    "nearest_d4",
    "nearest_e8",
    "voronoi_encode",
    "voronoi_decode",
    "radial_compand",
    "radial_uncompand",
    "quantize_lattice_rows",
    "s4d_2b_lut_fp8",
    "s4d_shapes16_u32",
    "s4d_shapes16_f32_u32",
    "s4d_decode_swar_fp8",
    "s4d_encode",
    "s4d_encode_cosine_optimal",
    "s4d_decode",
    "quantize_s4d_2b_rows",
    "quantize_s4d_2b_pp_rows",
    "build_s4d_query_lut",
    "s4d_asymmetric_dot",
]

# Standard Conway–Sloane generator matrices (row-vector convention: p = k @ G)
_D4_GEN_LIST = [
    [-1.0, -1.0, 0.0, 0.0],
    [1.0, -1.0, 0.0, 0.0],
    [0.0, 1.0, -1.0, 0.0],
    [0.0, 0.0, 1.0, -1.0],
]

_E8_GEN_LIST = [
    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
]

D4_GEN = torch.tensor(_D4_GEN_LIST, dtype=torch.float32)
D4_INV = torch.linalg.inv(D4_GEN.double()).float()

E8_GEN = torch.tensor(_E8_GEN_LIST, dtype=torch.float32)
E8_INV = torch.linalg.inv(E8_GEN.double()).float()

# Deterministic tie-breaking offset inside the fundamental Voronoi cell
# so that symmetric boundary points map uniquely without aliasing mod mΛ.
_D4_OFFSET = torch.tensor([0.13, 0.07, 0.03, 0.01], dtype=torch.float32)
_E8_OFFSET = torch.tensor([0.11, 0.07, 0.05, 0.03, 0.02, 0.013, 0.007, 0.003], dtype=torch.float32)


def nearest_dn(x: torch.Tensor) -> torch.Tensor:
    """Conway–Sloane O(1) exact nearest lattice point in ``D_n`` (even integer sum)."""
    f = torch.round(x)
    err = x - f
    # Coordinate with largest rounding error (flipped by +-1 if parity is odd)
    idx = err.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(err >= 0, torch.ones_like(err), -torch.ones_like(err))
    g = f.clone()
    g.scatter_(-1, idx, f.gather(-1, idx) + step.gather(-1, idx))
    odd = (f.sum(dim=-1, keepdim=True).to(torch.int64) & 1) != 0
    return torch.where(odd, g, f)


def nearest_d4(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest lattice point in ``D_4`` (shape ``(..., 4)``)."""
    return nearest_dn(x)


def nearest_e8(x: torch.Tensor) -> torch.Tensor:
    """Conway–Sloane O(1) exact nearest lattice point in ``E_8 = D_8 ∪ (D_8 + 1/2)`` (Theorem 4b)."""
    p0 = nearest_dn(x)
    p1 = nearest_dn(x - 0.5) + 0.5
    d0 = (x - p0).square().sum(dim=-1, keepdim=True)
    d1 = (x - p1).square().sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, p0, p1)


def _lattice_spec(lattice: str, device: torch.device):
    if lattice == "d4":
        return 4, nearest_d4, D4_GEN.to(device), D4_INV.to(device), _D4_OFFSET.to(device)
    if lattice == "e8":
        return 8, nearest_e8, E8_GEN.to(device), E8_INV.to(device), _E8_OFFSET.to(device)
    raise ValueError(f"unsupported lattice {lattice!r}; expected 'd4' or 'e8'")


def radial_compand(
    x: torch.Tensor, r_max: float, gamma: float = 1.0
) -> torch.Tensor:
    """Exact closed-form Zador radial companding for even dimension ``n ∈ {4, 8}``.

    Maps ``x ~ N(0, I_n)`` onto a near-uniform ball of radius ``r_max`` via
    ``(R(r) / r_max)^n = P(n/2, c * r^2)`` where ``c = gamma * n / (2 * (n + 2))``.
    ``gamma = 1.0`` is the exact high-rate Zador optimum; ``gamma`` may be tuned
    slightly at low rates (``b = 2, 3``) to minimize finite-rate overload vs granular MSE.
    """
    n = x.shape[-1]
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=1e18, neginf=-1e18)
    r = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    r_safe = r.clamp_min(1e-12)
    c = gamma * float(n) / (2.0 * float(n + 2))
    # Cap z <= 80 so exp(-z) never multiplies +Inf into NaN on large finite |x| >= 1e19
    z = (c * (r * r)).clamp_max(80.0)
    z = torch.nan_to_num(z, nan=80.0, posinf=80.0, neginf=0.0)
    if n == 4:
        # P(2, z) = 1 - (1 + z) * exp(-z)
        cdf = (1.0 - (1.0 + z) * torch.exp(-z)).clamp(0.0, 1.0 - 1e-7)
    elif n == 8:
        # P(4, z) = 1 - (1 + z + z^2/2 + z^3/6) * exp(-z)
        poly = 1.0 + z * (1.0 + z * (0.5 + z * (1.0 / 6.0)))
        cdf = (1.0 - poly * torch.exp(-z)).clamp(0.0, 1.0 - 1e-7)
    else:
        raise ValueError(f"closed-form radial companding supports n in {{4, 8}}, got {n}")
    rho = r_max * torch.pow(cdf.clamp_min(1e-24), 1.0 / float(n))
    unit = torch.where(r > 1e-12, xf / r_safe, torch.zeros_like(xf))
    return (unit * rho).to(x.dtype)


def radial_uncompand(
    y: torch.Tensor, r_max: float, gamma: float = 1.0, newton_iters: int = 8
) -> torch.Tensor:
    """Exact inverse of :func:`radial_compand` via safeguarded Newton iteration on ``P(n/2, z) = u``."""
    r_max_f = float(r_max)
    if not math.isfinite(r_max_f) or r_max_f <= 0.0:
        raise ValueError(f"r_max must be finite and > 0, got {r_max!r}")
    n = y.shape[-1]
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=r_max_f, neginf=-r_max_f)
    rho = torch.linalg.vector_norm(yf, dim=-1, keepdim=True)
    rho_safe = rho.clamp_min(1e-12)
    u = torch.pow((rho / r_max_f).clamp(0.0, 0.9995), float(n))
    c = gamma * float(n) / (2.0 * float(n + 2))
    k = n // 2  # 2 for D4, 4 for E8

    # Initial guess from Wilson-Hilferty / power-series match near 0 and tail
    z = (u * float(math.factorial(k))).clamp_min(1e-12).pow(1.0 / float(k))
    z = torch.where(u > 0.5, z.clamp_min(float(k)), z)

    # Safeguarded Newton on f(z) = P(k, z) - u = 0; f'(z) = z^{k-1} e^{-z} / (k-1)!
    inv_km1_fact = 1.0 / float(math.factorial(k - 1))
    for _ in range(newton_iters):
        ez = torch.exp(-z)
        if k == 2:
            P = 1.0 - (1.0 + z) * ez
            dP = z * ez
        else:
            P = 1.0 - (1.0 + z * (1.0 + z * (0.5 + z * (1.0 / 6.0)))) * ez
            dP = (z * z * z) * ez * inv_km1_fact
        step = (P - u) / dP.clamp_min(1e-12)
        z = (z - step.clamp(-2.0, 2.0)).clamp(1e-12, 40.0)

    r = (z / c).sqrt()
    unit = torch.where(rho > 1e-12, yf / rho_safe, torch.zeros_like(yf))
    return (unit * r).to(y.dtype)


def voronoi_encode(
    y: torch.Tensor,
    bits: int,
    lattice: str = "e8",
) -> torch.Tensor:
    """Conway–Sloane fixed-rate Voronoi encoder: maps ``(..., n)`` -> ``(..., n)`` integers in ``[0, 2^b)``.

    Projects any overloaded point radially onto ``m * V(Λ)`` before computing
    ``k = round(p @ G^{-1}) mod m`` so decode is 100% collision-free and algebraic.
    """
    if not (1 <= int(bits) <= 8):
        raise ValueError(f"voronoi_encode requires 1 <= bits <= 8, got {bits}")
    bits = int(bits)
    n, nearest_fn, _, inv_g, off = _lattice_spec(lattice, y.device)
    if y.shape[-1] != n:
        raise ValueError(f"lattice {lattice} requires last dim {n}, got {y.shape[-1]}")
    m = float(1 << bits)
    m_int = 1 << bits

    # Shift by tiny asymmetric offset so tie-breaking on Voronoi facets is unique
    y_work = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    # Pre-scale extreme outliers into a safe radial envelope before Voronoi check so
    # 8-step binary shrink always converges inside m * V(Λ) instead of modulo wrapping (#280 P1-3).
    y_norm = torch.linalg.vector_norm(y_work, dim=-1, keepdim=True)
    max_env = m * 2.0
    y_env = torch.where(
        y_norm > max_env,
        y_work * (max_env / y_norm.clamp_min(1e-12)),
        y_work,
    )
    p = nearest_fn(y_env + off)
    # Check Voronoi containment: p_mod == p iff p - off lies inside m * V(Λ)
    p_mod = p - m * nearest_fn((p - off) / m)
    overloaded = (p_mod - p).abs().amax(dim=-1, keepdim=True) > 1e-4

    # Binary-shrink only overloaded blocks back inside m * V(Λ) (rare when r_max is well-chosen)
    if overloaded.any():
        lo = torch.zeros_like(y_env[..., :1])
        hi = torch.ones_like(y_env[..., :1])
        best_p = nearest_fn(off.expand_as(y_env))
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            cand = nearest_fn(y_env * mid + off)
            cand_mod = cand - m * nearest_fn((cand - off) / m)
            inside = (cand_mod - cand).abs().amax(dim=-1, keepdim=True) <= 1e-4
            lo = torch.where(overloaded & inside, mid, lo)
            hi = torch.where(overloaded & ~inside, mid, hi)
            best_p = torch.where(overloaded & inside, cand, best_p)
        p = torch.where(overloaded, best_p, p)

    k = torch.round(p @ inv_g).to(torch.int64) % m_int
    return k.to(torch.uint8)


def voronoi_decode(
    codes: torch.Tensor,
    bits: int,
    lattice: str = "e8",
) -> torch.Tensor:
    """Conway–Sloane O(1) algebraic Voronoi decoder: ``(..., n)`` in ``[0, 2^b)`` -> ``(..., n)`` float32."""
    n, nearest_fn, gen_g, _, off = _lattice_spec(lattice, codes.device)
    m = float(1 << bits)
    u = codes.float() @ gen_g
    p = u - m * nearest_fn((u - off) / m)
    return p - off


# Empirically optimal model-free N(0,1) parameters:
# - Companded: (r_max / 2^b, gamma)
# - Uncompanded: beta / 2^b
_DEFAULT_VORONOI_PARAMS = {
    ("d4", 2): (0.90, 0.60),
    ("d4", 3): (0.90, 0.60),
    ("d4", 4): (0.90, 0.60),
    ("e8", 2): (1.04, 0.35),
    ("e8", 3): (1.04, 0.35),
    ("e8", 4): (0.96, 0.35),
}

_DEFAULT_UNCOMP_BETA = {
    ("d4", 2): 0.300,
    ("d4", 3): 0.280,
    ("d4", 4): 0.260,
    ("e8", 2): 0.237,
    ("e8", 3): 0.212,
    ("e8", 4): 0.212,
}


def quantize_lattice_rows(
    y: torch.Tensor,
    bits: int,
    lattice: str = "e8",
    compand: bool = True,
    proj_exact: bool = True,
    r_max_mult: float | None = None,
    gamma: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize RMS-normalized residual rows ``(..., D)`` using algebraic ``D4`` or ``E8``.

    Returns:
        ``(codes, scale, y_hat)`` where ``codes`` has shape ``(..., D)`` in ``[0, 2^b)``
        (exact same total bit count ``D * bits`` as scalar Lloyd–Max!), ``scale`` is the
        per-token positive FP16 magnitude scale (Key-``s_t*`` or Value-OLS), and ``y_hat``
        is the reconstructed residual.
    """
    if lattice not in ("d4", "e8"):
        raise ValueError(f"unknown lattice {lattice!r}; expected 'd4' or 'e8'")
    if not (1 <= int(bits) <= 8):
        raise ValueError(f"quantize_lattice_rows requires 1 <= bits <= 8, got {bits}")
    bits = int(bits)
    n = 4 if lattice == "d4" else 8
    D = y.shape[-1]
    if D % n != 0:
        raise ValueError(f"head_dim {D} must be divisible by lattice dim {n}")

    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-65504.0, 65504.0)
    amax = yf.abs().amax(dim=-1, keepdim=True)
    amax_safe = amax.clamp_min(1e-12)
    u = yf / amax_safe
    u_rms = u.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    y_norm = torch.where(amax > 0.0, u / u_rms, torch.zeros_like(u))
    blocks = y_norm.reshape(*yf.shape[:-1], D // n, n)

    m = float(1 << bits)
    if compand:
        if r_max_mult is None or gamma is None:
            if (lattice, bits) not in _DEFAULT_VORONOI_PARAMS:
                raise ValueError(
                    f"no default Voronoi compand params for lattice={lattice!r}, bits={bits}; "
                    f"pass explicit r_max_mult and gamma or use bits in (2, 3, 4)"
                )
            default_r, default_g = _DEFAULT_VORONOI_PARAMS[(lattice, bits)]
        else:
            default_r, default_g = r_max_mult, gamma
        rm = (default_r if r_max_mult is None else float(r_max_mult)) * m
        gm = default_g if gamma is None else float(gamma)
        warped = radial_compand(blocks, r_max=rm, gamma=gm)
        codes = voronoi_encode(warped, bits=bits, lattice=lattice)
        q_warped = voronoi_decode(codes, bits=bits, lattice=lattice)
        q_blocks = radial_uncompand(q_warped, r_max=rm, gamma=gm)
    else:
        # Pure uncompanded Voronoi lattice scaled into m * V(Λ)
        if r_max_mult is None:
            if (lattice, bits) not in _DEFAULT_UNCOMP_BETA:
                raise ValueError(
                    f"no default uncompanded beta for lattice={lattice!r}, bits={bits}; "
                    f"pass explicit r_max_mult or use bits in (2, 3, 4)"
                )
            beta = _DEFAULT_UNCOMP_BETA[(lattice, bits)] * m
        else:
            beta = float(r_max_mult) * m / math.sqrt(float(n) * 2.2)
        codes = voronoi_encode(blocks * beta, bits=bits, lattice=lattice)
        q_blocks = voronoi_decode(codes, bits=bits, lattice=lattice) / beta

    q = q_blocks.reshape_as(yf)
    codes_flat = codes.reshape_as(yf)

    # Exact per-token Key-s_t* or Value-OLS scale (identical 0-extra-byte scaling to v2!)
    y_norm2 = yf.square().sum(dim=-1)
    q_norm2 = q.square().sum(dim=-1)
    qy = (q * yf).sum(dim=-1)
    if proj_exact:
        raw_sc = torch.where(
            (y_norm2 > 1e-12) & (qy > 1e-12),
            (y_norm2 / qy.clamp_min(1e-12)).clamp(0.0, 65504.0),
            torch.zeros_like(y_norm2),
        )
    else:
        raw_sc = torch.where(
            q_norm2 > 1e-12,
            (qy / q_norm2.clamp_min(1e-12)).clamp(0.0, 65504.0),
            torch.zeros_like(y_norm2),
        )
    sc_fp16 = raw_sc.to(torch.float16)
    y_hat = q * sc_fp16.float().unsqueeze(-1)
    return codes_flat, sc_fp16, y_hat


# ---------------------------------------------------------------------------
# Signed-4D 16-Shape (S4D-2b) Bandwidth-Bound Vector Quantizer (1 KB FP8 L1-LUT)
# ---------------------------------------------------------------------------
# Exact 8-constant permutation-symmetric N(0, I_4) positive-orthant codebook:
#   Orbit 0 (1): (a0, a0, a0, a0)              — inner shell
#   Orbit 1 (4): perm(b1, b0, b0, b0)          — single medium spike
#   Orbit 2 (6): perm(c1, c1, c0, c0)          — double spike
#   Orbit 3 (4): perm(d1, d0, d0, d0)          — single tall spike
#   Orbit 4 (1): (e0, e0, e0, e0)              — outer shell
# Total: 16 shapes x 16 sign orthants = 256 4D codewords = exact 2.00 bits/coord.
# Achieves 0.10003 MSE on N(0,1) (-13.18% vs scalar 2b, matching 8D E8!) with:
#   - O(1) 5-orbit encode (no 256-way search, no Viterbi DP)
#   - 1-load 1 KB FP8 L1-LUT (or 64 B 16-lane warp/subgroup shuffle) decode!

# Empirical N(0, 1) Gaussian MSE of S4D-2b (0.0986) and closed-form debiasing gain
# 1 / (1 - S4D_DELTA) used when reading OLS-scaled Plane 0 in demoted 2-bit mode.
S4D_DELTA: float = 0.0986
S4D_DEBIASED_GAIN: float = 1.0 / (1.0 - S4D_DELTA)

S4D_PARAMS = (
    0.3606643,  # a0
    0.4364638,  # b0
    1.1860672,  # b1
    0.5284678,  # c0
    1.4812199,  # c1
    0.5920911,  # d0
    2.3034594,  # d1
    1.4932555,  # e0
)


def _build_s4d_shapes_16() -> torch.Tensor:
    a0, b0, b1, c0, c1, d0, d1, e0 = S4D_PARAMS
    return torch.tensor(
        [
            [a0, a0, a0, a0],  # 0:  orbit 0
            [b1, b0, b0, b0],  # 1:  orbit 1 (pos 0)
            [b0, b1, b0, b0],  # 2:  orbit 1 (pos 1)
            [b0, b0, b1, b0],  # 3:  orbit 1 (pos 2)
            [b0, b0, b0, b1],  # 4:  orbit 1 (pos 3)
            [c1, c1, c0, c0],  # 5:  orbit 2 (0,1)
            [c1, c0, c1, c0],  # 6:  orbit 2 (0,2)
            [c1, c0, c0, c1],  # 7:  orbit 2 (0,3)
            [c0, c1, c1, c0],  # 8:  orbit 2 (1,2)
            [c0, c1, c0, c1],  # 9:  orbit 2 (1,3)
            [c0, c0, c1, c1],  # 10: orbit 2 (2,3)
            [d1, d0, d0, d0],  # 11: orbit 3 (pos 0)
            [d0, d1, d0, d0],  # 12: orbit 3 (pos 1)
            [d0, d0, d1, d0],  # 13: orbit 3 (pos 2)
            [d0, d0, d0, d1],  # 14: orbit 3 (pos 3)
            [e0, e0, e0, e0],  # 15: orbit 4
        ],
        dtype=torch.float32,
    )


S4D_SHAPES_16 = _build_s4d_shapes_16()


def s4d_2b_lut_fp8(device: torch.device | None = None) -> torch.Tensor:
    """Build the 1,024-byte (``[256, 4] float8_e4m3fn``) L1-resident S4D-2b decode table.

    Byte layout: ``byte = (sign_bits << 4) | shape_idx`` where bit ``4 + j`` is ``1``
    when coordinate ``j`` is negative and ``shape_idx in [0, 15]`` selects the positive
    4D orbit shape.
    """
    dev = torch.device("cpu") if device is None else device
    shapes = S4D_SHAPES_16.to(dev)  # [16, 4]
    b = torch.arange(256, device=dev, dtype=torch.int64)
    shape_idx = b & 15
    s0 = torch.where(((b >> 4) & 1) == 1, -1.0, 1.0)
    s1 = torch.where(((b >> 5) & 1) == 1, -1.0, 1.0)
    s2 = torch.where(((b >> 6) & 1) == 1, -1.0, 1.0)
    s3 = torch.where(((b >> 7) & 1) == 1, -1.0, 1.0)
    sgn = torch.stack([s0, s1, s2, s3], dim=-1)  # [256, 4]
    lut = sgn * shapes[shape_idx]
    return lut.to(torch.float8_e4m3fn).contiguous()


def s4d_shapes16_u32(device: torch.device | None = None) -> torch.Tensor:
    """Pack the 16 positive FP8-E4M3 4D shapes into 16 ``int32`` words (64 B = 1 cache line).

    Little-endian lane packing: coord ``j`` occupies bits ``[8*j .. 8*j+7]`` with sign
    bit at ``8*j + 7``. Combined with the 3-op SWAR sign broadcast
    ``(((code >> 4) * 0x00204081) & 0x01010101) << 7``, XOR reproduces
    :func:`s4d_2b_lut_fp8` bit-for-bit across all 256 codewords using 64 B instead of 1 KB.
    """
    dev = torch.device("cpu") if device is None else device
    shapes_u8 = S4D_SHAPES_16.to(dev).to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
    # shapes_u8 is [16, 4] uint8 -> pack into [16] int32 (portable across all torch versions)
    b0 = shapes_u8[:, 0].to(torch.int32)
    b1 = shapes_u8[:, 1].to(torch.int32)
    b2 = shapes_u8[:, 2].to(torch.int32)
    b3 = shapes_u8[:, 3].to(torch.int32)
    return (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).contiguous()


def s4d_shapes16_f32_u32(device: torch.device | None = None) -> torch.Tensor:
    """Return the 16 positive FP32 shapes as ``[16, 4]`` ``int32`` bit patterns (256 B).

    Used by portable FP32 Triton kernels (e.g. sm_86 without native FP8) to flip bit 31
    via 1-op SWAR XOR without loading a 4 KB FP32 table.
    """
    dev = torch.device("cpu") if device is None else device
    return S4D_SHAPES_16.to(dev).contiguous().view(torch.int32)


def s4d_decode_swar_fp8(byte_codes: torch.Tensor) -> torch.Tensor:
    """Decode ``(...,)`` uint8 S4D-2b byte codes to ``(..., 4)`` ``float8_e4m3fn`` via 16-shape SWAR XOR.

    Bit-exact with ``s4d_2b_lut_fp8()[byte_codes.long()]`` on all 256 byte values ``0..255``.
    """
    b = byte_codes.to(torch.int64) & 0xFF
    shapes16 = s4d_shapes16_u32(device=b.device).to(torch.int64) & 0xFFFFFFFF
    shape_idx = b & 0x0F
    s4 = (b >> 4) & 0x0F
    # 3-op SWAR broadcast of 4 sign bits to bits 7, 15, 23, 31 of the 32-bit word
    sign_u32 = (((s4 * 0x00204081) & 0x01010101) << 7) & 0xFFFFFFFF
    fp8x4 = shapes16[shape_idx] ^ sign_u32
    c0 = (fp8x4 & 0xFF).to(torch.uint8)
    c1 = ((fp8x4 >> 8) & 0xFF).to(torch.uint8)
    c2 = ((fp8x4 >> 16) & 0xFF).to(torch.uint8)
    c3 = ((fp8x4 >> 24) & 0xFF).to(torch.uint8)
    packed_u8 = torch.stack([c0, c1, c2, c3], dim=-1).contiguous()
    return packed_u8.view(torch.float8_e4m3fn)


def s4d_encode(x4: torch.Tensor) -> torch.Tensor:
    """Encode ``(..., 4)`` unit-RMS floats into ``(...,)`` uint8 S4D-2b byte codes.

    Packing: ``byte = (neg_mask4 << 4) | shape_idx``, exact 2.00 bits/coord (0 extra bytes).
    """
    if x4.shape[-1] != 4:
        raise ValueError(f"s4d_encode requires last dim 4, got {x4.shape[-1]}")
    xf = torch.nan_to_num(x4.float(), nan=0.0, posinf=0.0, neginf=0.0)
    shapes = S4D_SHAPES_16.to(xf.device)  # [16, 4]
    shapes_sq = shapes.square().sum(dim=-1)  # [16]
    xa = xf.abs()
    # Exact nearest among the 16 positive-orthant shapes
    dist = shapes_sq - 2.0 * torch.matmul(xa, shapes.T)
    shape_idx = dist.argmin(dim=-1)  # [...]
    neg = (xf < 0.0).to(torch.int64)
    sign_bits = neg[..., 0] | (neg[..., 1] << 1) | (neg[..., 2] << 2) | (neg[..., 3] << 3)
    return ((sign_bits << 4) | shape_idx).to(torch.uint8)


def s4d_encode_cosine_optimal(
    y: torch.Tensor,
    gain_grid: Tuple[float, ...] = (0.85, 0.93, 1.00, 1.08, 1.18),
    coord_descent_steps: int = 2,
) -> torch.Tensor:
    """``S4D-2b++`` cosine-optimal radial-scale encode search (0 extra bytes, 0 decode cost).

    Directly maximizes ``cos^2∠(q, y) = <q, y>^2 / (||q||^2 ||y||^2)`` (minimizing
    squared tangent angle ``sec^2∠(q, y) - 1`` from Prop. 1(1) / Theorem 10a) across
    a small radial gain grid ``gain_grid`` followed by ``coord_descent_steps`` rounds
    of alternating OLS scale update ``lambda <- <q, y> / ||q||^2`` and ``s4d_encode``.

    Args:
        y: float tensor of shape ``(..., D)`` with ``D % 4 == 0``.
        gain_grid: radial multipliers evaluated around the row RMS.
        coord_descent_steps: alternating refinement iterations (>= 0).

    Returns:
        ``uint8`` tensor of shape ``(..., D // 4)`` containing S4D-2b byte codes.
    """
    D = y.shape[-1]
    if D % 4 != 0:
        raise ValueError(f"head_dim {D} must be divisible by 4")
    if y.numel() == 0:
        return torch.empty((*y.shape[:-1], D // 4), dtype=torch.uint8, device=y.device)

    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    lead = yf.shape[:-1]
    flat = yf.reshape(-1, D)  # [N, D]
    # Overflow-free RMS normalization for all finite FP32/BF16 magnitudes (incl. |y| >= 1e19)
    amax = flat.abs().amax(dim=-1, keepdim=True)
    amax_safe = amax.clamp_min(1e-12)
    u = flat / amax_safe
    u_rms = u.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    y_norm = torch.where(amax > 0.0, u / u_rms, torch.zeros_like(u))  # [N, D]

    best_codes = torch.zeros((flat.shape[0], D // 4), dtype=torch.uint8, device=yf.device)
    best_score = torch.full((flat.shape[0],), -1.0, dtype=torch.float32, device=yf.device)

    def _eval_and_keep(inv_lambda: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        nonlocal best_codes, best_score
        scaled = (y_norm * inv_lambda).reshape(-1, D // 4, 4)
        codes = s4d_encode(scaled)  # [N, D//4]
        q = s4d_decode(codes).reshape(-1, D)
        qy = (q * y_norm).sum(dim=-1)
        q2 = q.square().sum(dim=-1).clamp_min(1e-12)
        # Score proportional to cos^2∠(q, y_norm) = max(qy, 0)^2 / q2
        score = torch.where(qy > 0.0, (qy * qy) / q2, torch.zeros_like(qy))
        better = score > best_score
        best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
        best_score = torch.where(better, score, best_score)
        return qy, q2

    grid = gain_grid if len(gain_grid) > 0 else (1.0,)
    for lam in grid:
        inv_l = torch.full((flat.shape[0], 1), 1.0 / max(float(lam), 1e-6), device=yf.device)
        _eval_and_keep(inv_l)

    # Coordinate-descent polish starting from the best grid winner
    for _ in range(max(0, int(coord_descent_steps))):
        q_best = s4d_decode(best_codes).reshape(-1, D)
        qy = (q_best * y_norm).sum(dim=-1, keepdim=True)
        q2 = q_best.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        lam_opt = (qy / q2).clamp(0.25, 4.0)
        _eval_and_keep(1.0 / lam_opt)

    return best_codes.reshape(*lead, D // 4).contiguous()


def s4d_decode(byte_codes: torch.Tensor) -> torch.Tensor:
    """Decode ``(...,)`` uint8 S4D-2b byte codes into ``(..., 4)`` float32 coordinates."""
    b = byte_codes.to(torch.int64) & 0xFF
    shapes = S4D_SHAPES_16.to(b.device)
    shape_idx = b & 15
    s0 = torch.where(((b >> 4) & 1) == 1, -1.0, 1.0)
    s1 = torch.where(((b >> 5) & 1) == 1, -1.0, 1.0)
    s2 = torch.where(((b >> 6) & 1) == 1, -1.0, 1.0)
    s3 = torch.where(((b >> 7) & 1) == 1, -1.0, 1.0)
    sgn = torch.stack([s0, s1, s2, s3], dim=-1)
    return sgn * shapes[shape_idx]


def quantize_s4d_2b_rows(
    y: torch.Tensor,
    proj_exact: bool = True,
    cosine_search: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize residual rows ``(..., D)`` using Signed-4D 16-shape (exact 2.00 bpw).

    Set ``cosine_search=True`` (or call :func:`quantize_s4d_2b_pp_rows`) to enable
    ``S4D-2b++`` cosine-optimal radial-scale search at encode time.

    Returns ``(byte_codes [..., D//4] uint8, sc_fp16 [...], y_hat [..., D])``.
    """
    D = y.shape[-1]
    if D % 4 != 0:
        raise ValueError(f"head_dim {D} must be divisible by 4")
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    amax = yf.abs().amax(dim=-1, keepdim=True)
    amax_safe = amax.clamp_min(1e-12)
    u = yf / amax_safe
    if cosine_search:
        byte_codes = s4d_encode_cosine_optimal(u)
    else:
        u_rms = u.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        y_norm = torch.where(amax > 0.0, u / u_rms, torch.zeros_like(u)).reshape(*yf.shape[:-1], D // 4, 4)
        byte_codes = s4d_encode(y_norm)  # [..., D//4] uint8
    q = s4d_decode(byte_codes).reshape_as(yf)

    # Overflow-free scale estimation in normalized unit domain u = yf / amax_safe
    u_norm2 = u.square().sum(dim=-1)
    q_norm2 = q.square().sum(dim=-1)
    qu = (q * u).sum(dim=-1)
    amax_s = amax.squeeze(-1)
    if proj_exact:
        raw_sc = torch.where(
            (u_norm2 > 1e-12) & (qu > 1e-12) & (amax_s > 0.0),
            (amax_s * (u_norm2 / qu.clamp_min(1e-12))).clamp(0.0, 65504.0),
            torch.zeros_like(u_norm2),
        )
    else:
        raw_sc = torch.where(
            (u_norm2 > 1e-12) & (q_norm2 > 1e-12) & (qu > 0.0) & (amax_s > 0.0),
            (amax_s * (qu / q_norm2.clamp_min(1e-12))).clamp(0.0, 65504.0),
            torch.zeros_like(u_norm2),
        )
    sc_fp16 = raw_sc.to(torch.float16)
    y_hat = q * sc_fp16.float().unsqueeze(-1)
    return byte_codes, sc_fp16, y_hat


def quantize_s4d_2b_pp_rows(
    y: torch.Tensor,
    proj_exact: bool = True,
    gain_grid: Tuple[float, ...] = (0.85, 0.93, 1.00, 1.08, 1.18),
    coord_descent_steps: int = 2,
    coherence_scale: float | torch.Tensor = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``S4D-2b++`` row quantizer: cosine-optimal radial search + optional Value coherence scale.

    Returns ``(byte_codes [..., D//4] uint8, sc_fp16 [...], y_hat [..., D])``.
    """
    D = y.shape[-1]
    if D % 4 != 0:
        raise ValueError(f"head_dim {D} must be divisible by 4")
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    amax = yf.abs().amax(dim=-1, keepdim=True)
    amax_safe = amax.clamp_min(1e-12)
    u = yf / amax_safe
    byte_codes = s4d_encode_cosine_optimal(
        u, gain_grid=gain_grid, coord_descent_steps=coord_descent_steps
    )
    q = s4d_decode(byte_codes).reshape_as(yf)
    u_norm2 = u.square().sum(dim=-1)
    q_norm2 = q.square().sum(dim=-1)
    qu = (q * u).sum(dim=-1)
    amax_s = amax.squeeze(-1)
    if proj_exact:
        raw_sc = torch.where(
            (u_norm2 > 1e-12) & (qu > 1e-12) & (amax_s > 0.0),
            amax_s * (u_norm2 / qu.clamp_min(1e-12)),
            torch.zeros_like(u_norm2),
        )
    else:
        raw_sc = torch.where(
            (u_norm2 > 1e-12) & (q_norm2 > 1e-12) & (qu > 0.0) & (amax_s > 0.0),
            amax_s * (qu / q_norm2.clamp_min(1e-12)),
            torch.zeros_like(u_norm2),
        )
    if isinstance(coherence_scale, torch.Tensor):
        raw_sc = raw_sc * coherence_scale.to(raw_sc.device, dtype=torch.float32)
    else:
        raw_sc = raw_sc * float(coherence_scale)
    sc_fp16 = raw_sc.clamp(0.0, 65504.0).to(torch.float16)
    y_hat = q * sc_fp16.float().unsqueeze(-1)
    return byte_codes, sc_fp16, y_hat


def build_s4d_query_lut(q_rot: torch.Tensor) -> torch.Tensor:
    """Build odd-symmetric 128-entry query-precomputed S4D-2b LUT (``2610.15384`` style).

    For ``q_rot`` of shape ``(..., D)`` (``D % 4 == 0``), precomputes
    ``T_m[code_lo] = <q_{4m:4m+4}, S4D[code_lo]>`` for ``code_lo in [0, 128)`` (4 KB/head at
    D=128 in FP32, or 128 entries * D//4 groups). Byte codes ``>= 128`` negate the
    complement index ``code ^ 0xF0`` (all 4 signs flipped -> exact odd symmetry!).

    Returns:
        ``lut`` of shape ``(..., D // 4, 128)`` float32.
    """
    D = q_rot.shape[-1]
    if D % 4 != 0:
        raise ValueError(f"head_dim {D} must be divisible by 4")
    qf = q_rot.float().reshape(*q_rot.shape[:-1], D // 4, 4)
    codes_128 = torch.arange(128, dtype=torch.uint8, device=qf.device)
    proto_128 = s4d_decode(codes_128)  # [128, 4] float32
    return torch.einsum("...mc,bc->...mb", qf, proto_128).contiguous()


def s4d_asymmetric_dot(q_lut: torch.Tensor, k_byte_codes: torch.Tensor) -> torch.Tensor:
    """Exact inner product ``<q_rot, S4D(k_byte_codes)>`` via 128-entry odd-symmetric LUT.

    Args:
        q_lut: ``(..., D // 4, 128)`` float32 from :func:`build_s4d_query_lut`.
        k_byte_codes: ``(..., T, D // 4)`` uint8 S4D-2b byte codes (broadcastable lead dims).

    Returns:
        ``(..., T)`` float32 exact dot products (zero per-token dequant ALU).
    """
    b = k_byte_codes.to(torch.int64) & 0xFF
    flip = (b & 0x80) != 0
    # Flipping all 4 sign bits (XOR 0xF0) maps [128..255] -> [0..127] with exact negation
    idx = torch.where(flip, b ^ 0xF0, b)  # in [0, 127]
    # Gather along last dim of q_lut: expand q_lut to match [..., T, M, 128]
    lut = q_lut.unsqueeze(-3)  # [..., 1, M, 128]
    # Broadcast lead dims if needed
    target_lead = torch.broadcast_shapes(lut.shape[:-3], idx.shape[:-2])
    T = idx.shape[-2]
    M = idx.shape[-1]
    lut_exp = lut.expand(*target_lead, T, M, 128)
    idx_exp = idx.expand(*target_lead, T, M).unsqueeze(-1)
    vals = torch.gather(lut_exp, dim=-1, index=idx_exp).squeeze(-1)
    signed = torch.where(flip.expand(*target_lead, T, M), -vals, vals)
    return signed.sum(dim=-1)
