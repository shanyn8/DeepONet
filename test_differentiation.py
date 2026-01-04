import math
import unittest
import numpy as np
from numpy.linalg import norm
import torch
from numpy.polynomial.chebyshev import chebpts2, chebfit, chebval, Chebyshev

torch.set_printoptions(precision=20, sci_mode=False)

from differentiation import (
    get_cheb_coef_torch,
    chebval_torch,
    cheb_derivative_coeffs_wrap,
    cheb_derivative_coeffs,
    get_second_derivative
)

from train_model import (
    cheb_sensors,
)

def get_matlab_exp_coef(device, dtype):
    return torch.tensor([
                            1.266065877752008,
                            1.130318207984970,
                            0.271495339534077,
                            0.044336849848664,
                            0.005474240442094,
                            0.000542926311914,
                            0.000044977322954,
                            0.000003198436462,
                            0.000000199212481,
                            0.000000011036772,
                            0.000000000550590,
                            0.000000000024980,
                            0.000000000001039,
                            0.000000000000040,
                            0.000000000000001
                        ], device=device, dtype=dtype)

class DifferentiationTests(unittest.TestCase):

    def test_get_cheb_coef_double_precision(self):
        N_sensors = 15
        x_N = cheb_sensors(N_sensors, device='cpu', dtype=torch.float64)
        pvals = torch.exp(x_N)
        coef = get_cheb_coef_torch(pvals)
        matlab_exp_coefs = get_matlab_exp_coef(device=coef.device, dtype=coef.dtype)
        self.assertTrue(
            torch.allclose(coef, matlab_exp_coefs, atol=1e-15)
        )


    def test_get_cheb_coef_single_precision(self):
        N_sensors = 15
        x_N = cheb_sensors(N_sensors, device='cpu', dtype=torch.float32)
        pvals = torch.exp(x_N)
        coef = get_cheb_coef_torch(pvals)
        matlab_exp_coefs = get_matlab_exp_coef(device=coef.device, dtype=coef.dtype)
        self.assertTrue(
            torch.allclose(coef, matlab_exp_coefs, atol=1e-7)
        )

    def test_chebval_torch(self):
        N_sensors = 15
        x_N = cheb_sensors(N_sensors, device='cpu', dtype=torch.float64)
        pvals = torch.exp(x_N)
        coef = get_cheb_coef_torch(pvals)

        N_eval_sensors = 50
        x_new = cheb_sensors(N_eval_sensors, device='cpu', dtype=torch.float64)
        # print(x_new.shape, x_new.device, x_new.dtype)
        f_cheb_eval_torch = chebval_torch(x_new, coef)
        f_eval = torch.exp(x_new)
        # print(f_eval - f_cheb_eval_torch)
        err = torch.max(torch.abs(f_eval - f_cheb_eval_torch)).item()
        self.assertLess(err, 1e-10, f"Cheb eval max error: {err}")


