"""SI parameters from the idealized wing model."""
import numpy as np
L = 5.3721
c = 1.6002
rho_air = 1.225
CL = 1.6
Vfinal = 39.1

# Skin and spar, respectively. Prescribed cross-section data.
E = np.array([70e9, 68e9])
A = np.array([0.019603185, 0.0011146993])
y = np.array([0.7895697, 0.48306])
z = np.array([0.0226504, 0.0511264])
I1 = np.array([4.441076225e-3, 3.206191525e-6])
I2 = np.array([1.044585257e-4, 3.34409796e-9])
a = np.array([0.040597619, 1.0])
b = np.array([0.999175577, 0.0])
Iyy = I1*a*a + I2*b*b
Izz = I1*b*b + I2*a*a
Iyz = -(I1-I2)*a*b
ystar = np.sum(E*A*y)/np.sum(E*A)
zstar = np.sum(E*A*z)/np.sum(E*A)
Dyy = np.sum(E*(Iyy+A*(z-zstar)**2))
Dzz = np.sum(E*(Izz+A*(y-ystar)**2))
Dyz = np.sum(E*(Iyz+A*(y-ystar)*(z-zstar)))
D = Dyy-Dyz**2/Dzz
mu = 2700*np.sum(A)  # common nominal Al density, assumed
qfinal = 0.5*rho_air*Vfinal**2*c*CL
wstatic = qfinal*L**4/(8*D)
ramps = np.array([0.025, 0.05, 0.15, 0.25, 0.5, 1.0])

def velocity(t, tr):
    return Vfinal*np.clip(np.asarray(t)/tr, 0, 1)

def load(t, tr):
    return 0.5*rho_air*c*CL*velocity(t,tr)**2
