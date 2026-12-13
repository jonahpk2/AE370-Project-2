"""Centered finite differences and implicit trapezoid, implemented directly."""
import numpy as np
from scipy.sparse import lil_matrix, diags, eye
from scipy.sparse.linalg import splu
from scipy.linalg import eigh
from wing_parameters import L, D, mu

def spatial_operator(N):
    """N intervals; unknown w_1,...,w_N. Root and tip ghosts eliminated."""
    if N < 4:
        raise ValueError("N must be at least 4")
    h = L/N
    K = lil_matrix((N,N))
    for i in range(N):
        for offset, coeff in zip(range(-2,3),[1,-4,6,-4,1]):
            j = i+offset
            if 0 <= j < N:
                K[i,j] = coeff
    # root w_0=0, w_{-1}=w_1; free tip w''=w'''=0
    K[0,0] = 7
    K[-2,-2] = 5
    K[-2,-1] = -2
    K[-1,-3] = 2
    K[-1,-2] = -4
    K[-1,-1] = 2
    return np.linspace(h,L,N), (D/(mu*h**4))*K.tocsc()

def modes(N):
    """Independent eigendecomposition of the spatial operator (not a time integrator)."""
    x,B = spatial_operator(N)
    m = np.ones(N); m[-1] = 0.5
    s = np.sqrt(m)
    S = s[:,None]*B.toarray()/s[None,:]
    vals,vecs = eigh(S)
    return x, np.sqrt(vals), vecs/s[:,None]

def march(N, dt, tf, q, w0=None, v0=None, store=True):
    """March w'=v, v'=q/mu-Bw; q is scalar uniform line load in N/m."""
    x,B = spatial_operator(N)
    steps = int(round(tf/dt))
    if not np.isclose(steps*dt,tf,rtol=0,atol=1e-12):
        raise ValueError("tf must be a multiple of dt")
    t = np.arange(steps+1)*dt
    w = np.zeros(N) if w0 is None else np.array(w0,dtype=float).copy()
    v = np.zeros(N) if v0 is None else np.array(v0,dtype=float).copy()
    I = eye(N,format='csc')
    C = (dt*dt/4)*B
    lu = splu(I+C)
    R = I-C
    Q = np.broadcast_to(np.asarray(q(t),dtype=float),t.shape)/mu
    hist = np.empty((steps+1,N)) if store else None
    if store: hist[0] = w
    for j in range(steps):
        wn = lu.solve(R@w+dt*v+(dt*dt/4)*(Q[j]+Q[j+1]))
        v = 2*(wn-w)/dt-v
        w = wn
        if store: hist[j+1] = w
    return x,t,hist if store else w
