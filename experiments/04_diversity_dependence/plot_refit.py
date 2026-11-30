"""Plot refit results (grid on). Usage: python plot_refit.py results_refit_11-30-2026"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1]+"/refit_results.json")); rows=[r for r in d['rows'] if r['clip']]; th=d['theory']
rho=[r['rho'] for r in rows]; old=[0.5189,0.5370,0.6640,0.6480,0.7286,0.8634,0.7217]
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
def line(a,key,lab,c):
    m=[r[key+'_seed_mean'] for r in rows]; s=[r[key+'_seed_sd'] for r in rows]
    a.errorbar(rho,m,yerr=s,marker='o',label=lab,color=c,capsize=3)
line(ax[0],'legacy_a_Kpow_plus_b','legacy fit a·K^-α+b on RMSE (20 seeds, mean±sd)','C0')
ax[0].plot(rho,[t['legacy_a_Kpow_plus_b'] for t in th],'--',color='C0',label='same fit on noise-free theory')
ax[0].plot(rho,old,'x',color='k',ms=9,label='committed table (1 seed)')
line(ax[0],'local_elast_16_256','local elasticity of RMSE, K 16-256','C3')
ax[0].plot(rho,[t['local_elast_16_256'] for t in th],'--',color='C3',label='theory')
ax[0].set_xlabel('rho'); ax[0].set_ylabel('exponent'); ax[0].set_title('Two different "exponents"'); ax[0].grid(True,ls=':'); ax[0].legend(fontsize=7)
line(ax[1],'mse_beta_free','MSE = f + A·K^-β: fitted β (20 seeds)','C2')
ax[1].axhline(1,color='gray',ls='--',label='theory β=1'); ax[1].set_ylim(0.5,1.8)
ax[1].set_xlabel('rho'); ax[1].set_ylabel('β'); ax[1].set_title('Exponent of the reducible MSE'); ax[1].grid(True,ls=':'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[1]+"/exp4_refit_exponents.png",dpi=140)
