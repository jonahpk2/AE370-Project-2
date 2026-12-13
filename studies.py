"""Run all verification and loading studies; regenerate report figures/tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
from scipy.signal import find_peaks
from wing_parameters import *
from beam_solver import march, spatial_operator, modes
from analytical import free, static, omega, period, shape

ROOT = Path(__file__).resolve().parent
FIG = ROOT/'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.22,
                     'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False})
def gridnorm(e,N):
    return np.sqrt(L/N*np.sum(e**2))
def orders(errors):
    return np.r_[np.nan,np.log2(np.array(errors[:-1])/np.array(errors[1:]))]
def fmt_order(x):
    return '--' if np.isnan(x) else f'{x:.3f}'
def rows(name, lines):
    (FIG/name).write_text(''.join(line+' '+chr(92)*2+'\n' for line in lines))
def save(fig,name):
    fig.tight_layout(); fig.savefig(FIG/name, bbox_inches='tight'); plt.close(fig)
def curve(ax,h,e,label):
    h,e=np.array(h),np.array(e)
    ax.loglog(h,e,'o-',label=label,color='#245786')
    ax.loglog(h,e[0]*(h/h[0])**2,'--',label='Second-order guide',color='#777777')
    ax.set_ylabel(r'Grid norm of error ($\mathrm{m}^{3/2}$)')
    ax.legend(frameon=False)

def verification():
    Ns=[25,50,100,200]
    tf=.1; err=[]; freqs=[]; stat=[]
    for n in Ns:
        x,B=spatial_operator(n)
        _,_,w=march(n,1e-5,tf,lambda t:0,free(x,0),store=False)
        err.append(gridnorm(w-free(x,tf),n))
        freqs.append(modes(n)[1][0]/(2*np.pi))
        ws=spsolve(B,np.full(n,qfinal/mu))
        stat.append(abs(ws[-1]-wstatic)/wstatic*100)
    dts=[.004,.002,.001,.0005,.00025]
    n=100; x,om,phi=modes(n)
    p=.033*phi[:,0]/phi[-1,0]; er=[]
    for dt in dts:
        _,_,w=march(n,dt,tf,lambda t:0,p,store=False)
        er.append(gridnorm(w-p*np.cos(om[0]*tf),n))
    print('space',list(zip(Ns,err,orders(err),freqs,stat)))
    print('time',list(zip(dts,er,orders(er))))
    rows('space_rows.tex',[f'{n} & {L/n:.5f} & {e:.4e} & {fmt_order(o)} & {f:.5f} & {s:.4f}' for n,e,o,f,s in zip(Ns,err,orders(err),freqs,stat)])
    rows('time_rows.tex',[f'{dt:.5f} & {e:.4e} & {fmt_order(o)}' for dt,e,o in zip(dts,er,orders(er))])
    fig,ax=plt.subplots(1,2,figsize=(7,3.0))
    curve(ax[0],L/np.array(Ns),err,'Continuum benchmark'); ax[0].set_xlabel(r'$\Delta x$ (m)'); ax[0].set_title('Spatial refinement')
    curve(ax[1],dts,er,'Semi-discrete benchmark'); ax[1].set_xlabel(r'$\Delta t$ (s)'); ax[1].set_title('Temporal refinement')
    save(fig,'convergence.pdf')

def run_case(n,dt,tr):
    x,t,w=march(n,dt,tr+1,lambda t:load(t,tr))
    tip=w[:,-1]; k=np.argmax(tip); hold=t>=tr-1e-12
    # Peak-to-peak residual, measured over the one-second hold.
    residual=(tip[hold].max()-tip[hold].min())/2
    peaks,_=find_peaks(tip[hold], prominence=max(residual*.1,1e-10))
    f=1/np.mean(np.diff(t[hold][peaks])) if len(peaks)>=2 else np.nan
    return x,t,w,np.array([tip[k],t[k],tip[k]/wstatic,residual,f])

def main():
    verification()
    grids=[(50,.0005),(100,.00025),(200,.000125)]
    metrics=[]; cases=[]
    for n,dt in grids:
        rr=[]; ds=[]
        for tr in ramps:
            x,t,w,m=run_case(n,dt,tr)
            rr.append(m)
            if n==100: ds.append((x,t,w,m))
        metrics.append(np.array(rr))
        if n==100: cases=ds
    metrics=np.array(metrics)
    rel=100*np.abs(metrics[:-1,:,0]-metrics[1:,:,0])/metrics[1:,:,0]
    print('max refinement differences %',rel.max(axis=1))
    print('metrics production',metrics[1])
    rows('mesh_rows.tex',[f'{grids[i][0]} & {grids[i][1]:.6f} & {grids[i+1][0]} & {grids[i+1][1]:.6f} & {rel[i].max():.4f}' for i in range(2)])
    rows('case_rows.tex',[f'{tr:.3f} & {Vfinal/tr:.2f} & {m[0]*1000:.2f} & {m[1]:.4f} & {m[2]:.4f} & {(m[2]-1)*100:.2f} & {m[3]*1000:.2f}' for tr,m in zip(ramps,metrics[1])])
    with (FIG/'case_results.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['ramp_s','acceleration_m_s2','peak_m','peak_time_s','DAF','hold_half_range_m','estimated_frequency_Hz'])
        for tr,m in zip(ramps,metrics[1]): wr.writerow([tr,Vfinal/tr,*m])
    # Quasi-static comparison from longest ramp, at the end of ramp.
    x,t,w,m=cases[-1]; k=np.argmin(abs(t-1))
    e=gridnorm(w[k]-static(x),100)/gridnorm(static(x),100)*100
    print('slow end ramp',w[k,-1]*1000,'field error %',e,'f',metrics[1,:,4])
    fig,ax=plt.subplots(1,2,figsize=(7,3))
    x,t,w,m=cases[3]; tr=ramps[3]
    ax[0].plot(t,velocity(t,tr),color='#245786',label='Velocity')
    ay=ax[0].twinx(); ay.plot(t,load(t,tr)/1000,color='#b15d24',label='Lift'); ay.set_ylabel('Distributed lift (kN/m)',color='#b15d24')
    ax[0].set(xlabel='Time (s)',ylabel='Velocity (m/s)',title='Prescribed ramp'); ax[0].set_ylim(0,43); ay.set_ylim(0,2.65)
    ax[0].axvline(tr,color='gray',ls=':')
    ax[1].plot(t,w[:,-1]*1000,color='#245786',label='Dynamic tip')
    ax[1].plot(t,static(L,load(t,tr))*1000,'--',color='#b15d24',label='Instantaneous static')
    ax[1].axvline(tr,color='gray',ls=':'); ax[1].set(xlabel='Time (s)',ylabel='Tip deflection (mm)',title='Transient response'); ax[1].legend(frameon=False,fontsize=8)
    save(fig,'baseline.pdf')
    fig,ax=plt.subplots(figsize=(6.2,2.7))
    xx=np.r_[0,x]
    for tt in [0.05,0.15,0.25,m[1]]:
        k=np.argmin(abs(t-tt))
        ax.plot(xx,np.r_[0,w[k]]*1000,label=f't = {t[k]:.3f} s')
    ax.plot(xx,static(xx)*1000,'k--',label='Final static')
    ax.set(xlabel='Spanwise position (m)',ylabel='Deflection (mm)'); ax.legend(frameon=False,ncol=2,fontsize=8)
    save(fig,'shapes.pdf')
    fig,ax=plt.subplots(1,2,figsize=(7,3))
    for tr,(x,t,w,m) in zip(ramps,cases):
        ax[0].plot(t,w[:,-1]*1000,label=f'{tr:g} s')
    ax[0].axhline(wstatic*1000,ls='--',color='black',lw=1,label='Static')
    ax[0].set(xlabel='Time (s)',ylabel='Tip deflection (mm)',title='All ramp durations')
    ax[0].legend(frameon=False,fontsize=7,ncol=2)
    ax[1].plot(ramps/period,metrics[1,:,2],'o-',color='#245786')
    ax[1].axhline(1,ls='--',color='black',lw=1)
    ax[1].set(xlabel=r'$t_r/T_1$',ylabel='Dynamic amplification factor',title='Peak amplification')
    save(fig,'comparison.pdf')
    macro=lambda k,v: chr(92)+'newcommand{'+chr(92)+k+'}{'+v+'}\n'
    (FIG/'summary.tex').write_text(''.join(macro(k,v) for k,v in {
       'StaticTip':f'{wstatic*1000:.2f}', 'FirstFreq':f'{omega/(2*np.pi):.3f}', 'FirstPeriod':f'{period:.4f}',
       'FineChange':f'{rel[1].max():.4f}', 'CoarseChange':f'{rel[0].max():.4f}',
       'SlowTip':f'{cases[-1][2][np.argmin(abs(cases[-1][1]-1)),-1]*1000:.2f}',
       'SlowError':f'{e:.3f}', 'FastPeak':f'{metrics[1,0,0]*1000:.2f}',
       'FastDAF':f'{metrics[1,0,2]:.3f}', 'SlowDAF':f'{metrics[1,-1,2]:.3f}',
       'BasePeak':f'{metrics[1,3,0]*1000:.2f}', 'BaseDAF':f'{metrics[1,3,2]:.3f}',
       'FastFreq':f'{metrics[1,0,4]:.3f}'
    }.items()))
if __name__=='__main__':
    main()
