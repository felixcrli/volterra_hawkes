"""
Psi Approximation Methods for Hawkes Processes
----------------------------------------------

Implements multiple numerical methods for approximating ψ(t) in the expression:
    exp(μ ∫₀ᵗ F(ψ(t-s)) ds),
which appears in the characteristic function of the integrated intensity
of a Hawkes process.

Method 1:
---------
- ψ(0) = 0,  β(0) = 0
- β(i) = Σ_{j=0}^{i-2} ∫_{t_{i-j-1}}^{t_{i-j}} K(s) ds * F(ψ(j+1), w)
- ψ(i) = -K₀ w - K₀ + β(i) - LambertW(-K₀ exp(β(i) - K₀ w - K₀))

where:
    K₀ = ∫₀^{Δt} K(s) ds
    w = constant
    β(1) = 0
    ψ(1) = -w K₀ - K₀ - LambertW(-K₀ exp(-w K₀ - K₀))

Method 2:
---------
Uses second-order Taylor expansion to avoid LambertW.
Computes increments Δψ(i+1) = ψ(i+1) - ψ(i) from a quadratic formula.
"""

# ========================= #
#         Imports           #
# ========================= #
import numpy as np
from scipy.special import lambertw
from volterra_hawkes.kernel.kernels import Kernel

# ========================= #
#    Helper Functions       #
# ========================= #
def F(x: float, w: float = 0.1) -> float:
    """Nonlinear function F(x) = -w + exp(x) - 1."""
    return -w + np.exp(x) - 1


def F_quadratic(x: float, w: float = 0.1) -> float:
    """Quadratic approximation of F(x): F ≈ -w + x + x² / 2."""
    return -w + x + (x**2) / 2


def psi_update_lambertw(K_0: float, w: float, beta_i: float) -> float:
    """Update ψ using the Lambert W formulation."""
    return (
        -K_0 * w
        - K_0
        + beta_i
        - lambertw(-K_0 * np.exp(beta_i - K_0 * w - K_0)).real
    )


def compute_beta_i(i: int, psi: np.ndarray, F_func, array_k_i: np.ndarray, w: float) -> float:
    """
    Compute β(i) term.

    Parameters
    ----------
    i : int
        Current index.
    psi : np.ndarray
        Array of ψ values.
    F_func : callable
        Function F to apply.
    array_k_i : np.ndarray
        Precomputed kernel integrals.
    w : float
        Constant.

    Returns
    -------
    float
        β(i) value.
    """
    if i in (0, 1):
        return 0.0
    return sum(array_k_i[i - j - 1] * F_func(psi[j + 1], w) for j in range(i - 1))

# ========================= #
#        Method 1           #
# ========================= #
def compute_psi_method1(grid: np.ndarray, n: int, kernel: Kernel, w: float) -> np.ndarray:
    """
    Compute ψ using Method 1 (Lambert W method).

    Parameters
    ----------
    grid : np.ndarray
        Time discretization points.
    n : int
        Number of time points.
    kernel : Kernel
        Kernel object with integrated_kernel method.
    w : float
        Constant parameter in F.

    Returns
    -------
    np.ndarray
        Array of ψ values.
    """
    delta_t = grid[1]
    K_0 = kernel.integrated_kernel(delta_t)

    array_k_i = np.array([
        kernel.integrated_kernel(grid[i + 1]) - kernel.integrated_kernel(grid[i])
        for i in range(n - 1)
    ])

    psi = np.zeros(n)
    psi[0] = 0.0
    psi[1] = (-K_0 * w - K_0 - lambertw(-K_0 * np.exp(-K_0 * w - K_0))).real

    for i in range(2, n):
        beta_i = compute_beta_i(i, psi, F, array_k_i, w)
        psi[i] = psi_update_lambertw(K_0, w, beta_i)

    return psi

# ========================= #
#        Method 2           #
# ========================= #
def compute_psi_method2(grid: np.ndarray, n: int, kernel: Kernel, w: float) -> np.ndarray:
    """
    Compute ψ using Method 2 (Taylor expansion avoiding Lambert W).

    Parameters
    ----------
    grid : np.ndarray
        Time discretization points.
    n : int
        Number of time points.
    kernel : Kernel
        Kernel object with integrated_kernel method.
    w : float
        Constant parameter in F.

    Returns
    -------
    np.ndarray
        Array of ψ values.
    """
    delta_t = grid[1]
    K_0 = kernel.integrated_kernel(delta_t)

    array_k_i = np.array([
        kernel.integrated_kernel(grid[i + 1]) - kernel.integrated_kernel(grid[i])
        for i in range(n - 1)
    ])

    psi = np.zeros(n)

    for i in range(n - 1):
        beta_i = compute_beta_i(i + 1, psi, F, array_k_i, w)
        exp_psi_i = np.exp(psi[i])
        c = beta_i - psi[i] + K_0 * (-w - 1 + exp_psi_i)

        delta_1 = (
            (1 - K_0 * exp_psi_i)
            + np.sqrt((K_0 * exp_psi_i - 1)**2 - 2 * K_0 * exp_psi_i * c)
        ) / (K_0 * exp_psi_i)

        delta_2 = (
            (1 - K_0 * exp_psi_i)
            - np.sqrt((K_0 * exp_psi_i - 1)**2 - 2 * K_0 * exp_psi_i * c)
        ) / (K_0 * exp_psi_i)

        delta_next = delta_1 if delta_1 < 0 else delta_2
        psi[i + 1] = psi[i] + delta_next

    return psi

# ========================= #
#  Method 2 with Quadratic  #
# ========================= #
def compute_psi_method2_F_quadratic(grid: np.ndarray, n: int, kernel: Kernel, w: float) -> np.ndarray:
    """
    Compute ψ using Method 2 with quadratic F approximation.

    Parameters
    ----------
    grid : np.ndarray
        Time discretization points.
    n : int
        Number of time points.
    kernel : Kernel
        Kernel object with integrated_kernel method.
    w : float
        Constant parameter in F.

    Returns
    -------
    np.ndarray
        Array of ψ values.
    """
    delta_t = grid[1]
    K_0 = kernel.integrated_kernel(delta_t)

    array_k_i = np.array([
        kernel.integrated_kernel(grid[i + 1]) - kernel.integrated_kernel(grid[i])
        for i in range(n - 1)
    ])

    psi = np.zeros(n)

    for i in range(n - 1):
        beta_i = compute_beta_i(i + 1, psi, F_quadratic, array_k_i, w)
        c = (K_0 - 1)**2 - 2 * K_0 * (beta_i - K_0 * w)

        delta_1 = ((1 - K_0) + np.sqrt(c)) / K_0
        delta_2 = ((1 - K_0) - np.sqrt(c)) / K_0

        delta_next = delta_1 if delta_1 < 0 else delta_2
        psi[i + 1] = delta_next

    return psi