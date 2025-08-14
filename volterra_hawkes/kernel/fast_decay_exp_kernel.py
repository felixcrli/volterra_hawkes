import numpy as np
from dataclasses import dataclass

from .kernel import Kernel

from scipy.special import erf

@dataclass
class Fast_decay_kernel(Kernel):
    """
    Fast decay kernel K(t) = c * exp(-lam / t^2).
    """
    c: float = 1
    lam: float = 1

    def __call__(self, t):
        return self.c * np.exp(-self.lam / t**2)

    def integrated_kernel(self, t):
        '''integral from 0 to t of K(s) ds'''
        if np.isclose(self.lam, 0):
            return self.c * t
        else:
            return (self.c * np.sqrt(np.pi) / (2 * self.lam**0.5)) * (erf(np.sqrt(self.lam) / t) - 1)

    def double_integrated_kernel(self, t):
        raise NotImplementedError("Double integrated kernel not defined for Fast_decay_kernel")

    @property
    def resolvent(self) -> Kernel:
        raise NotImplementedError("Resolvent not defined for Fast_decay_kernel")

    def inv_kernel(self, x):
        raise NotImplementedError("Inverse kernel not defined for Fast_decay_kernel")

    def inv_integrated_kernel(self, x):
        raise NotImplementedError("Inverse integrated kernel not defined for Fast_decay_kernel")

    def inv_double_integrated_kernel(self, x):
        raise NotImplementedError
