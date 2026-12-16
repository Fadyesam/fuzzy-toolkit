# important libraries :- make sure to install them .

import numpy as np
import skfuzzy as fuzz

# 1.universe: Generates a 1D array of temperature values from start to stop with increment step to define the domain.
# بالبلدي هنعمل فضاء العينة
def create_universe(start=0.0, stop=50.0, step=0.1):
    return np.arange(start, stop + step, step)

# Membership Functions
def calc_trimf(x , a , b , c):
    return fuzz.trimf(x , [a,b,c])
def calc_trapmf(x , a , b , c, d):
    return fuzz.trapmf(x , [a,b,c,d])
def calc_gaussmf(x , mean, sigma):
    return fuzz.gaussmf(x , mean, sigma)

# حساب قيم ال Membership functions

def membership_degree(x_value, mf_type, params):
    mf_type = mf_type.lower().strip()

    if mf_type == "trimf":
        a, b, c = params
        x = np.linspace(min(a, x_value) - 1, max(c, x_value) + 1, 50)
        mf = calc_trimf(x, a, b, c)
    elif mf_type == "trapmf":
        a, b, c, d = params
        x = np.linspace(min(a, x_value) - 1, max(d, x_value) + 1, 50)
        mf = calc_trapmf(x, a, b, c, d)
    elif mf_type == "gaussmf":
        mean, sigma = params
        x = np.linspace(min(mean - 4 * sigma, x_value) - 1, max(mean + 4 * sigma, x_value) + 1, 50)
        mf = calc_gaussmf(x, mean, sigma)
    else:
        raise ValueError("Invalid fuzzy membership type")

    return float(fuzz.interp_membership(x, mf, x_value))
