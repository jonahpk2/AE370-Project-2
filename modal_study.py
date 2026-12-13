"""Independent continuum modal reference and dense FD amplification sweep.
No finite-difference matrices or time integrators enter the modal reference.
"""
from pathlib import Path
import csv
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wing_parameters import L,D,mu,qfinal,wstatic,ramps,load
from beam_solver import march
from analytical import period

FIG=Path(__file__).resolve().parent/'figures'
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.22,
                     'axes.spines.top':False,'axes.spines.right':False})

@lru_cache(None)
def modes_continuum(M):
    a=np.array([brentq(lambda z: np.cos(z)+1/np.cosh(z),
                       (i-.5)*np.pi-.7,(i-.5)*np.pi+.7)
                for i in range(1,M+1)])
    om=(a/L)**2*np.sqrt(D/mu)
    # Stable form of cosh(z)-sigma*sinh(z): avoids subtraction
    # of huge nearly equal terms for high-order modes.
    delta=(np.sin(a)-np.cos(a)-np.exp(-a))/(np.sinh(a)+np.sin(a))
    return a,om,delta

def modal_shapes(x,M):
    a,_,delta=modes_continuum(M)
    z=np.asarray(x)[:,None]*a[None,:]/L
    return (.5*delta*np.exp(z)+.5*(2-delta)*np.exp(-z)
            -np.cos(z)+(1-delta)*np.sin(z))

@lru_cache(None)
def projection(M):
    s,weights=roots_legendre(max(256,8*M))
    x=(s+1)*L/2; weights=weights*L/2
    ph=modal_shapes(x,M)
    return (qfinal/mu)*(weights@ph)/(weights@(ph*ph))

def response(x,t,tr,M=64):
    """Closed-form modal convolution for a quadratic ramp and constant hold."""
    _,om,_=modes_continuum(M)
    b=projection(M)
    t=np.asarray(t); s=np.minimum(t,tr)[:,None]
    # 1-cos = 2 sin^2, numerically stable near t=0.
    U=b/tr**2*(s*s/om**2-4*np.sin(om*s/2)**2/om**4)
    mask=t>tr
    if np.any(mask):
        r=b/tr**2*(tr**2/om**2-4*np.sin(om*tr/2)**2/om**4)
        v=b/tr**2*(2*tr/om**2-2*np.sin(om*tr)/om**3)
        th=(t[mask]-tr)[:,None]*om
        U[mask]=b/om**2+(r-b/om**2)*np.cos(th)+(v/om)*np.sin(th)
    return U@modal_shapes(np.asarray(x),M).T

def save(fig,name):
    fig.tight_layout();fig.savefig(FIG/name,bbox_inches='tight');plt.close(fig)
def main():
    lines=[]; records=[]
    dt=.00025
    for tr in ramps:
        x,t,w=march(100,dt,tr+1,lambda t:load(t,tr))
        a32=response(x,t,tr,32); a64=response(x,t,tr,64)
        err=np.max(np.abs(w[:,-1]-a64[:,-1]))/wstatic*100
        field=np.max(np.sqrt(np.mean((w-a64)**2,axis=1)))/wstatic*100
        trunc=np.max(np.abs(a32[:,-1]-a64[:,-1]))/wstatic*100
        peak=100*abs(w[:,-1].max()-a64[:,-1].max())/a64[:,-1].max()
        records.append([tr,err,field,trunc,peak])
        lines.append(f'{tr:.3f} & {err:.4f} & {field:.4f} & {peak:.4f} & {trunc:.2e}')
        if tr==ramps[0]:
            fig,ax=plt.subplots(1,2,figsize=(7,2.8))
            ax[0].plot(t,a64[:,-1]*1e3,color='#d27838',lw=2,label='64-mode continuum')
            ax[0].plot(t,w[:,-1]*1e3,'--',color='#245786',lw=1,label='Finite difference')
            ax[0].set(xlabel='Time (s)',ylabel='Tip displacement (mm)',title='Fastest ramp')
            ax[0].legend(frameon=False,fontsize=8)
            ax[1].plot(t,(w[:,-1]-a64[:,-1])*1e6,color='#245786')
            ax[1].set(xlabel='Time (s)',ylabel='FD minus modal (µm)',title='Signed tip error')
            save(fig,'modal_verification.pdf')
    (FIG/'modal_rows.tex').write_text(''.join(s+' '+chr(92)*2+'\n' for s in lines))
    data=np.array(records)
    np.savetxt(FIG/'modal_errors.csv',data,delimiter=',',header='ramp_s,max_tip_error_percent_static,max_field_rms_percent_static,modal32_vs64_tip_percent_static,peak_error_percent_modal',comments='')
    print('Modal benchmark',data,flush=True)
    # Align every ramp endpoint exactly to the production time grid.
    sweep=np.arange(100,4001,25)*dt # 157 points; step 0.00625 s
    vals=[]
    for j,tr in enumerate(sweep):
        _,_,w=march(100,dt,tr+1,lambda t:load(t,tr))
        vals.append(w[:,-1].max()/wstatic)
    vals=np.asarray(vals)
    np.savetxt(FIG/'dense_daf.csv',np.column_stack((sweep,sweep/period,vals)),delimiter=',',header='ramp_s,ramp_over_period,daf',comments='')
    fig,ax=plt.subplots(figsize=(6.5,3.1))
    ax.plot(sweep/period,vals,color='#245786',label='157 numerical ramp cases')
    ind=[np.argmin(abs(sweep-r)) for r in ramps]
    ax.scatter(sweep[ind]/period,vals[ind],color='#b15d24',zorder=3,label='Six original cases')
    ax.axhline(1.05,color='#777777',ls='--',label='5% overshoot')
    ax.set(xlabel=r'Ramp duration / first natural period, $t_r/T_1$',ylabel='Dynamic amplification factor',ylim=(1,2.02))
    ax.legend(frameon=False,fontsize=8)
    save(fig,'dense_daf.pdf')
    mins=np.where((vals[1:-1]<vals[:-2]) & (vals[1:-1]<vals[2:]))[0]+1
    print('dense range',len(sweep),vals.min(),vals.max(),'local minima',[(float(sweep[i]),float(vals[i])) for i in mins],flush=True)
    macro=lambda k,v: chr(92)+'newcommand{'+chr(92)+k+'}{'+v+'}\n'
    (FIG/'modal_summary.tex').write_text(''.join(macro(k,v) for k,v in {
        'ModalTipError':f'{data[:,1].max():.3f}',
        'ModalFieldError':f'{data[:,2].max():.3f}',
        'ModalTruncError':f'{data[:,3].max():.2e}',
        'ModalPeakError':f'{data[:,4].max():.3f}',
        'SweepCount':str(len(sweep)),
        'SweepMin':f'{vals.min():.3f}'
    }.items()))
if __name__=='__main__':
    main()
