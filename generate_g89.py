import json
from pathlib import Path
out=Path('manifests_g89');out.mkdir(exist_ok=True)
def job(group,model,scheme,alpha,N,h,seed,method,eta,noise=0):
 return dict(group=group,model=model,scheme=scheme,alpha=alpha,N=N,h=h,T=round(N*h,12),seed=seed,method=method,name={'fixed':'F','fixed_temporal':'FT','fixed_warm':'FW','classical':'CLASSICAL'}[method]+str(round(eta*100)),fixed_eta=eta,noise=noise,layers=3,eta_min=.02,eta_max=.3,eta_c=.9,eta_gamma=.25,exploration=.1)
def save(name,rows):
 for i,r in enumerate(rows):r['id']=i
 (out/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows));print(name,len(rows))
g8=[job('G8',m,s,a,100,.02,seed,method,eta,p) for m,s,a in [('stiff','BDF2',1),('financial','BDF2',1),('financial','GL',.8)] for seed in [11,23,37] for method in ['fixed','fixed_temporal'] for eta in [.5,.9] for p in [0,.01]]
g9=[job('G9','rd'+str(d),'BDF2',1,100,.02,seed,method,.9) for d in [4,8,16,32,64] for seed in [11,23,37] for method in ['fixed','fixed_warm','fixed_temporal']]
refs=[job('G9_classical','rd'+str(d),'BDF2',1,100,.02,11,'classical',.9) for d in [4,8,16,32,64]]
smoke=[dict(r,N=3,T=.06,group='smoke') for r in g9 if r['seed']==11]+[dict(r,N=3,T=.06,group='smoke') for r in g8 if r['seed']==11 and r['fixed_eta']==.9 and r['method']=='fixed_temporal']
for name,rows in [('G8',g8),('G9',g9),('G9_classical',refs),('smoke',smoke)]:save(name,rows)
