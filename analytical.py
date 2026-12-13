"""Independent continuum solutions for verification."""
import numpy as np
from wing_parameters import L,D,mu,qfinal
beta = 1.875104068711961/L
omega = beta**2*np.sqrt(D/mu)
period = 2*np.pi/omega
def shape(x):
    """First cantilever eigenfunction, normalized to one at the tip."""
    factor = (np.cosh(beta*L)+np.cos(beta*L))/(np.sinh(beta*L)+np.sin(beta*L))
    def raw(x):
        return np.cosh(beta*x)-np.cos(beta*x)-factor*(np.sinh(beta*x)-np.sin(beta*x))
    return raw(x)/raw(L)
def free(x,t,amplitude=0.033):
    return amplitude*shape(x)*np.cos(omega*t)
def static(x,q=qfinal):
    return q*x*x*(6*L*L-4*L*x+x*x)/(24*D)
