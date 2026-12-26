from pathlib import Path
s=Path('run_custom_v4.py').read_text()
def rep(a,b):
 global s
 assert s.count(a)==1, a
 s=s.replace(a,b,1)
rep('def rhs(model,y):','''def rhs(model,y):
 if model.startswith('rd'):
  d=len(y); dx=1/(d+1); p=np.pad(y,1)
  return .01/dx**2*(p[:-2]-2*y+p[2:])+y*(1-y)''')
rep('def jac(model,s):','''def jac(model,s):
 if model.startswith('rd'):
  d=len(s); a=.01*(d+1)**2
  return np.diag(1-2*s-2*a)+a*(np.eye(d,k=1)+np.eye(d,k=-1))''')
rep("def initial(model):return np.array([1.,1.] if model=='stiff' else [2.,-1.,1.])", """def initial(model):
 if model.startswith('rd'):
  d=int(model[2:]); x=np.arange(1,d+1)/(d+1)
  return .5*np.sin(np.pi*x)+.1*np.sin(2*np.pi*x)
 return np.array([1.,1.] if model=='stiff' else [2.,-1.,1.])""")
rep("choices=['stiff','financial']", "choices=['stiff','financial','rd4','rd8','rd16','rd32','rd64']")
rep('        used_seeds = []','''        used_seeds = []
        diag = {}
        old_info = None''')
rep('old_theta,old_b,old_J = record','old_theta,old_b,old_J,old_u,old_scale = record')
rep('                    temporal_theta = old_theta.copy()','''                    old_info = (old_b,old_J,old_u,old_scale)
                    temporal_theta = old_theta.copy()''')
rep('                    if residual < best_rho:', '''                    padded_rho = float(np.linalg.norm(scale*Ju-bp)/bn)
                    if attempt == 0 and updates == 0:
                        diag.update(initial_quantum_cost=cost,
                                    initial_reconstructed_cost=padded_rho**2,
                                    initial_rho=residual,
                                    initial_accepted=int(residual<=eta))
                        if old_info is not None:
                            ob,oJ,ou,oscale=old_info
                            obp=np.zeros(D); obp[:d]=ob
                            oJp=np.eye(D); oJp[:d,:d]=oJ
                            obn=np.linalg.norm(obp)
                            oldrho=np.linalg.norm(oJp@(oscale*ou)-obp)/obn
                            R=obn/bn
                            Db=np.linalg.norm(bp-obp)/bn
                            Dj=np.linalg.norm(Jp-oJp,2)*abs(oscale)/bn
                            bound=R*oldrho+Db+Dj
                            old_on_new=Jp@ou
                            old_on_new_rho=np.linalg.norm(old_on_new*(old_on_new@bp)/(old_on_new@old_on_new)-bp)/bn
                            diag.update(previous_padded_rho=oldrho,R=R,Db=Db,Dj=Dj,
                                theoretical_bound=bound, transferred_direction_rho=old_on_new_rho,
                                transfer_fidelity=float(np.clip((u@ou)**2,0,1)),
                                bound_violation=int(old_on_new_rho>bound+1e-10),
                                bound_predicts_acceptance=int(bound<=eta))
                    if residual < best_rho:''')
rep('                                J.copy()\n                            )','                                J.copy(), u.copy(), scale\n                            )')
rep('                            jac_change=jac_change\n                        )','                            jac_change=jac_change,\n                            final_padded_rho=padded_rho,\n                            **diag\n                        )')
rep("            failure_reason='VQLS residual criterion not met'", "            **diag,\n            failure_reason='VQLS residual criterion not met'")
rep('            if vqls is not None and retry>0:vqls.theta_prev=None','            if vqls is not None and (retry>0 or method in (\'fixed_warm\',\'adaptive_warm\')):vqls.theta_prev=None')
Path('run_custom_g89.py').write_text(s)
r=Path('cluster_task_v4.py').read_text().replace('results_v4','results_g89').replace('run_custom_v4.py','run_custom_g89.py')
Path('cluster_task_g89.py').write_text(r)
b=Path('benchmark_v4.sbatch').read_text().replace('logs_v4','logs_g89').replace('cluster_task_v4.py','cluster_task_g89.py').replace('NewtonVQLS','NewtonG89')
Path('benchmark_g89.sbatch').write_text(b)
for p in ['logs_g89','results_g89','manifests_g89']:Path(p).mkdir(exist_ok=True)
