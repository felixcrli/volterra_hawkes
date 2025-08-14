#%%
"""
Benchmarking and Error Analysis for Psi Approximation Methods
-------------------------------------------------------------

This module provides benchmarking utilities to:
- Measure the error convergence of Method 2 against Method 1.
- Compare the accuracy of the quadratic approximation.
- Estimate the convergence rate (alpha) via log-log regression.
- Compare computational times between Method 1 and Method 2.
"""

# ========================= #
#         Imports            #
# ========================= #
import numpy as np
from scipy.stats import linregress
from time import time
from typing import Callable

from Riccati_methods import (
    compute_psi_method1,
    compute_psi_method2,
    compute_psi_method2_F_quadratic,
)
from volterra_hawkes.kernel.kernels import *

# ========================= #
#   Error Convergence Tests  #
# ========================= #
def benchmark_method2_F_exp(
    kernel: Kernel,
    w: float = 0.1,
    deltas: np.ndarray = np.linspace(0.1, 1e-5, 1000),
    n_ref: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compare Method 2 (F exponential) vs. Method 1 for shrinking Δt.

    Parameters
    ----------
    kernel : Kernel
        Kernel object with integrated_kernel method.
    w : float
        Constant parameter in F.
    deltas : np.ndarray
        Array of Δt values to test.
    n_ref : int
        Number of reference steps for Method 1.

    Returns
    -------
    tuple
        (deltas, absolute_errors, relative_errors)
    """
    abs_errors = []
    rel_errors = []

    for delta_t in deltas:
        # Reference (high-resolution) computation with Method 1
        grid_ref = np.linspace(0, delta_t, n_ref)
        psi_ref_value = compute_psi_method1(grid_ref, n_ref, kernel, w)[-1]

        # Single-step Method 2
        grid_coarse = np.array([0.0, delta_t])
        psi_approx_value = compute_psi_method2(grid_coarse, 2, kernel, w)[-1]

        abs_error = np.abs(psi_ref_value - psi_approx_value)
        abs_errors.append(abs_error)
        rel_errors.append(abs_error / np.abs(psi_ref_value) if psi_ref_value != 0 else abs_error)

    return deltas, np.array(abs_errors), np.array(rel_errors)


def benchmark_method2_F_quadratic(
    kernel: Kernel,
    w: float = 0.1,
    deltas: np.ndarray = np.linspace(1e-3, 1e-7, 1000),
    n_ref: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compare quadratic F approximation over shrinking Δt.

    Parameters
    ----------
    kernel : Kernel
        Kernel object with integrated_kernel method.
    w : float
        Constant parameter in F.
    deltas : np.ndarray
        Array of Δt values to test.
    n_ref : int
        Number of reference steps for Method 2 quadratic.

    Returns
    -------
    tuple
        (deltas, absolute_errors, relative_errors)
    """
    abs_errors = []
    rel_errors = []

    for delta_t in deltas:
        # Reference (high-resolution) computation
        grid_ref = np.linspace(0, delta_t, n_ref)
        psi_ref_value = compute_psi_method2_F_quadratic(grid_ref, n_ref, kernel, w)[-1]

        # Single-step quadratic method
        grid_coarse = np.array([0.0, delta_t])
        psi_approx_value = compute_psi_method2_F_quadratic(grid_coarse, 2, kernel, w)[-1]

        abs_error = psi_ref_value - psi_approx_value
        abs_errors.append(abs_error)
        rel_errors.append(abs_error / np.abs(psi_ref_value) if psi_ref_value != 0 else abs_error)

    return deltas, np.array(abs_errors), np.array(rel_errors)


def compute_error_n_steps(
    kernel: Kernel,
    w: float = 0.1,
    T: float = 1,
    ref_steps: int = 5000,
    n_steps: np.ndarray = np.arange(100, 1000, 100)
) -> np.ndarray:
    """
    Compute absolute error for different coarse grid sizes.

    Parameters
    ----------
    kernel : Kernel
        Kernel object with integrated_kernel method.
    w : float
        Constant parameter in F.
    T : float
        Final simulation time.
    ref_steps : int
        Steps for high-resolution reference computation.
    n_steps : np.ndarray
        Array of coarse grid sizes to test.

    Returns
    -------
    np.ndarray
        Absolute errors for each coarse grid size.
    """
    if not isinstance(kernel, Kernel):
        raise TypeError("kernel must be an instance of Kernel class")

    grid_ref = np.linspace(0, T, ref_steps)
    psi_ref_value = compute_psi_method2_F_quadratic(grid_ref, ref_steps, kernel, w)[-1]

    abs_errors = []
    for n in n_steps:
        grid_coarse = np.linspace(0, T, n)
        psi_approx_value = compute_psi_method2_F_quadratic(grid_coarse, n, kernel, w)[-1]
        abs_errors.append(abs(psi_ref_value - psi_approx_value))

    return np.array(abs_errors)

# ========================= #
#    Regression Utilities    #
# ========================= #
def compute_alpha(deltas: np.ndarray, errors: np.ndarray) -> float:
    """
    Estimate convergence rate α from log-log regression.

    Parameters
    ----------
    deltas : np.ndarray
        Δt values tested.
    errors : np.ndarray
        Corresponding error values.

    Returns
    -------
    float
        Estimated slope (convergence rate α).
    """
    log_deltas = np.log(deltas)
    log_errors = np.log(errors)
    slope, *_ = linregress(log_deltas, log_errors)
    return slope

# ========================= #
#  Computation Time Compare  #
# ========================= #

def benchmark_computation_time(
    method_1: Callable,
    args_1: tuple = (),
    method_2: Callable = None,
    args_2: tuple = (),
) -> tuple[float, float]:
    """
    Compare execution times of two arbitrary functions with their own arguments.

    Parameters
    ----------
    method_1 : callable
        First function to benchmark.
    args_1 : tuple
        Positional arguments for method_1.
    method_2 : callable
        Second function to benchmark.
    args_2 : tuple
        Positional arguments for method_2.

    Returns
    -------
    tuple
        (time_method1, time_method2) in seconds.
    """

    # Method 1
    start_time = time()
    method_1(*args_1)
    time_method1 = time() - start_time

    # Method 2
    start_time = time()
    method_2(*args_2)
    time_method2 = time() - start_time

    return time_method1, time_method2
