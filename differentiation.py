import numpy as np
import math
from numpy.polynomial.chebyshev import chebval
import torch
# torch.set_printoptions(precision=20, sci_mode=False)


def chebval_torch(x: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
    """
    Evaluate a Chebyshev series at points x using PyTorch (Clenshaw algorithm).
    Notes
    -----
    - Series is interpreted as: f(x) = 0.5*a0 + sum_{k=1}^{N-1} a_k * T_k(x).
    - Uses Clenshaw recurrence; numerically stable.
    - Gradients flow through (Torch ops only).
    """
    if coef.ndim == 1:
        N = coef.shape[0]
        if N == 0:
            raise ValueError("coef must have length >= 1")
        # Prepare b_{N+1} and b_{N} as zeros with same dtype/device as x
        b_kplus1 = torch.zeros_like(x, dtype=x.dtype, device=x.device)
        b_kplus2 = torch.zeros_like(x, dtype=x.dtype, device=x.device)

        # Loop from N-1 down to 1
        for k in range(N - 1, 0, -1):
            b_k = coef[k].to(x.dtype) + 2.0 * x * b_kplus1 - b_kplus2
            b_kplus2, b_kplus1 = b_kplus1, b_k

        # Final combination: a0 + x*b_1 - b_2
        return coef[0].to(x.dtype) + x * b_kplus1 - b_kplus2



def get_cheb_coef_torch(pvals: torch.Tensor) -> torch.Tensor:
    if pvals.ndim != 1:
        raise ValueError("pvals must be a 1D tensor.")
    N = pvals.shape[0]
    if N < 2:
        raise ValueError("pvals must have length >= 2 for mirroring.")

    device = pvals.device
    dtype = pvals.dtype

    # Mirror interior points: [p0, p1, ..., p_{N-1}, p_{N-2}, ..., p1]
    v = torch.cat([pvals, pvals[1:-1].flip(0)], dim=0)
    # === MPS-safe path: do FFT on CPU (complex supported there) ===
    # v_cpu = v.detach().to('cpu', dtype=torch.float32)   # high precision on CPU
    # v_cpu = v_cpu.to(torch.float64)
    # V_cpu = torch.fft.fft(v_cpu)                        # complex64/128 on CPU
    # a_cpu = V_cpu[:N]
    V = torch.fft.fft(v)                        # complex64/128 on CPU
    a = V[:N]

    # print('fft result')
    # print(a)
    # Normalisation (match your original NumPy implementation)
    denom_edge = 2.0 * (N - 1)
    a0 = a[0] / denom_edge
    aN = a[-1] / denom_edge
    a_mid = a[1:-1] / (N - 1) if N > 1 else a[1:-1]

    a_comp = torch.cat([a0.unsqueeze(0), a_mid, aN.unsqueeze(0)], dim=0)
    return a_comp.real


# def get_cheb_coef_numpy(pvals):
#     N = len(pvals)
#     print(pvals)
#     print(pvals.shape)
#     v = np.concatenate([pvals, pvals[-2:0:-1]])  # mirror
#     V = np.fft.fft(v) 
#     a = V[:N].astype(np.complex128)  
    
#     a[0] /= (2.0 * (N-1))   
#     a[-1] /= (2.0 * (N-1)) 
#     if N > 1:
#         a[1:-1] /= (N-1)

#     # assert np.all(a.imag == 0)
#     return a.real

def cheb_derivative_coeffs_wrap(a, times=1):
    out = a
    for _ in range(times):
        out = cheb_derivative_coeffs(out)
    return out


def cheb_derivative_coeffs(a):
    """
    Compute Chebyshev coefficients of the derivative p'(x) when
    p(x) = sum_{k=0}^N a[k] * T_k(x).

    Implements recurrence (Battles & Trefethen 2004, eq. (6.3)):
        b_{k-1} = b_{k+1} + 2*k*a[k],   for k = N, ..., 2
        b_0 = b_2/2 + a_1
        b_N = b_{N+1} = 0
    Returns:
        b[0..N-1]  (since derivative has degree N-1)
    """

    # a has length N+1
    N = len(a) - 1

    # Allocate b[0..N], but only b[0..N-1] are used finally
    b = np.zeros_like(a)

    # Apply recurrence from k = N down to k = 2
    # b[k+1] is valid only if k+1 <= N, otherwise treat as 0
    for k in range(N, 1, -1):
        if k + 1 <= N:
            b[k-1] = b[k+1] + 2.0 * k * a[k]
        else:
            b[k-1] = 2.0 * k * a[k]

    # Special formula for k = 0:
    # b0 = b2/2 + a1
    b[0] = b[2] / 2.0 + a[1]

    # Return only b[0..N-1]
    return b[:N]


def get_second_derivative(u, x_eval):
    coef = get_cheb_coef_torch(u)
    second_derivative_coef = cheb_derivative_coeffs_wrap(coef, times=2)
    second_derivative = chebval(x_eval, second_derivative_coef)
    return second_derivative

