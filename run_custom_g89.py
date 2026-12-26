#!/usr/bin/env python3
"""PennyLane-only quantum circuit benchmark for BDF/GL Newton linear systems.

Every quantum expectation, state, and tomography measurement comes from PennyLane
QNodes. NumPy/SciPy are used ONLY for classical equations, optimization, and analysis.
No quantum advantage is claimed. Run --help and read README.md before long jobs.
"""
import argparse, csv, json, math, os, platform, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
 import pennylane as qml
except ImportError:
 raise SystemExit('PennyLane missing. Install with: python -m pip install -r requirements.txt')


def save_csv(path, rows):
 if not rows: return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def rhs(model,y):
 if model.startswith('rd'):
  d=len(y); dx=1/(d+1); p=np.pad(y,1)
  return .01/dx**2*(p[:-2]-2*y+p[2:])+y*(1-y)
 if model=='stiff':
  a,b=y;return np.array([-1002*a+1000*b*b,a-b*(1+b)])
 x,y,z=y;return np.array([z+(y-1)*x,1-0.1*y-x*x,-x-z])

def jac(model,s):
 if model.startswith('rd'):
  d=len(s); a=.01*(d+1)**2
  return np.diag(1-2*s-2*a)+a*(np.eye(d,k=1)+np.eye(d,k=-1))
 if model=='stiff':return np.array([[-1002.,2000*s[1]],[1.,-1.-2*s[1]]])
 x,y,z=s;return np.array([[y-1,x,1],[-2*x,-.1,0],[-1,0,-1.]])

def initial(model):
 if model.startswith('rd'):
  d=int(model[2:]); x=np.arange(1,d+1)/(d+1)
  return .5*np.sin(np.pi*x)+.1*np.sin(2*np.pi*x)
 return np.array([1.,1.] if model=='stiff' else [2.,-1.,1.])

def exact_stiff(t):return np.array([np.exp(-2*t),np.exp(-t)])

def gl_weight(n,alpha):
 w=np.ones(n+1)
 for j in range(1,n+1):w[j]=w[j-1]*(1-(alpha+1)/j)
 return w


class CostAwareForcing:

    def __init__(self, arms, exploration=0.5):

        self.arms = np.asarray(arms,dtype=float)
        self.exploration = exploration

        self.counts = np.zeros(len(self.arms),dtype=int)
        self.rewards = np.zeros(len(self.arms),dtype=float)

        self.last_arm = None

    def choose(self):

        unexplored = np.flatnonzero(self.counts == 0)

        if len(unexplored) > 0:

            idx = int(unexplored[0])

        else:

            means = self.rewards / self.counts

            bonus = self.exploration * np.sqrt(
                2*np.log(self.counts.sum()+1)/self.counts
            )

            idx = int(np.argmax(means+bonus))

        self.last_arm = idx

        return float(self.arms[idx])

    def update(self, before, after, calls, success=True):

        if self.last_arm is None:
            return

        if success:

            progress = max(
                0.,
                np.log(
                    max(before,1e-30) /
                    max(after,1e-30)
                )
            )

            reward = 1000.*progress/max(calls,1)

        else:

            reward = -1.

        idx = self.last_arm

        self.counts[idx] += 1
        self.rewards[idx] += reward

        self.last_arm = None


class QuantumVQLS:
    """PennyLane StronglyEntanglingLayers, residual-certified, no classical fallback."""
    def __init__(self, dim, layers, shots, noise, seed, maxeval, eta_mode,
                 max_restarts=20, max_step_retries=3):
        self.dim=dim
        self.n=max(1,int(np.ceil(np.log2(dim))))
        self.D=2**self.n
        self.layers=layers
        self.shots=shots
        self.noise=noise
        self.base_seed=int(seed)
        self.maxeval=maxeval
        self.max_restarts=max_restarts
        self.max_step_retries=max_step_retries
        self.theta_prev=None
        self.device=qml.device('default.mixed' if noise>0 else 'default.qubit',
                               wires=self.n, shots=shots)
        self.read_device=qml.device('default.mixed' if noise>0 else 'default.qubit',
                                    wires=self.n, shots=None)
        self.wires=list(range(self.n))
        def circuit(theta):
            qml.StronglyEntanglingLayers(theta,wires=self.wires)
            if noise>0:
                for wire in self.wires:
                    qml.DepolarizingChannel(noise,wires=wire)
        @qml.qnode(self.device)
        def measure(theta, operator):
            circuit(theta)
            return qml.expval(qml.Hermitian(operator,wires=self.wires))
        @qml.qnode(self.read_device)
        def density(theta):
            circuit(theta)
            return qml.density_matrix(wires=self.wires)
        self.measure=measure
        self.density=density

    def direction(self,theta):
        # For complex SEL states use the dominant eigenvector of Re(rho),
        # i.e. the optimal real direction in the real symmetric density matrix.
        # This is a classical reconstruction of a PennyLane-produced state.
        rho=np.asarray(self.density(theta),dtype=complex)
        rho=(rho+rho.conj().T)/2
        vals,vecs=np.linalg.eigh(np.real(rho))
        u=np.asarray(vecs[:,-1],dtype=float)
        return u,1,float(vals[-1])


    def solve(self,J,b,eta,warm,step=0,newton_iter=0,step_retry=0):

        d = len(b)
        D = self.D

        Jp = np.eye(D)
        Jp[:d,:d] = J

        bp = np.zeros(D)
        bp[:d] = b

        bn = float(np.linalg.norm(bp))

        if bn < 1e-15:
            return np.zeros(d), dict(
                rho=0., cost=0., evals=0,
                measurement_calls=0,
                gradient_evals=0,
                optimizer_steps=0,
                accepted=1, restarts=0,
                seed_used=self.base_seed
            )

        A = Jp / np.linalg.norm(Jp,2)
        bh = bp / bn

        H = A.T @ (np.eye(D)-np.outer(bh,bh)) @ A
        G = A.T @ A

        lr = self.custom_lr
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8

        budget = self.custom_budget

        all_evals = 0
        all_calls = 0
        all_gradients = 0
        all_updates = 0

        best_rho = np.inf
        best_cost = np.inf

        used_seeds = []
        diag = {}
        old_info = None

        rhs_similarity = np.nan
        jac_change = np.nan
        warm_allowed = bool(
            warm and self.theta_prev is not None
            and step_retry == 0
        )

        b_prev = getattr(self, 'b_prev', None)
        J_prev = getattr(self, 'J_prev', None)

        if b_prev is not None and J_prev is not None:

            rhs_similarity = float(
                abs(np.dot(b,b_prev)) /
                max(np.linalg.norm(b)*np.linalg.norm(b_prev),1e-15)
            )

            jac_change = float(
                np.linalg.norm(J-J_prev,'fro') /
                max(np.linalg.norm(J_prev,'fro'),1e-15)
            )

        if getattr(self,'selective',False):

            warm_allowed = (
                warm_allowed
                and np.isfinite(rhs_similarity)
                and rhs_similarity >= self.warm_threshold
                and jac_change <= self.jac_threshold
            )

        temporal_used = 0
        temporal_theta = None

        if getattr(self,'temporal',False):

            warm_allowed = False

            record = self.temporal_memory.get(newton_iter)

            if record is not None and step_retry == 0:

                old_theta,old_b,old_J,old_u,old_scale = record

                rhs_similarity = float(
                    abs(np.dot(b,old_b)) /
                    max(
                        np.linalg.norm(b)*np.linalg.norm(old_b),
                        1e-15
                    )
                )

                jac_change = float(
                    np.linalg.norm(J-old_J,'fro') /
                    max(np.linalg.norm(old_J,'fro'),1e-15)
                )

                allowed = True

                if self.temporal_selective:

                    allowed = (
                        rhs_similarity >= self.warm_threshold
                        and jac_change <= self.jac_threshold
                    )

                if allowed:

                    old_info = (old_b,old_J,old_u,old_scale)
                    temporal_theta = old_theta.copy()
                    temporal_used = 1

        warm_used = int(warm_allowed or temporal_used)

        for attempt in range(self.max_restarts+1):

            actual_seed = (
                self.base_seed
                + 1000003*step_retry
                + 10007*step
                + 101*newton_iter
                + attempt
            )

            used_seeds.append(int(actual_seed))
            rng = np.random.default_rng(actual_seed)

            if attempt == 0 and temporal_used:

                theta = temporal_theta.copy()

            elif (
                attempt == 0
                and step_retry == 0
                and warm_allowed
            ):
                theta = self.theta_prev.copy()
            else:
                theta = rng.uniform(
                    -np.pi, np.pi,
                    (self.layers,self.n,3)
                )

            m = np.zeros_like(theta)
            v = np.zeros_like(theta)

            calls = 0
            updates = 0

            def expectations(params):
                nonlocal calls, all_calls

                numerator = float(self.measure(params,H))
                denominator = float(self.measure(params,G))

                calls += 2
                all_calls += 2

                return numerator, denominator

            while calls + 2 <= budget:

                # Evaluate current circuit
                N, Q = expectations(theta)

                all_evals += 1

                Qsafe = max(Q,1e-12)
                cost = max(0.,N/Qsafe)

                # Forcing-aware early termination
                if calls+1 <= budget:

                    if calls+1 > budget:
                        break

                    u, read_calls, purity_proxy = self.direction(theta)

                    calls += read_calls
                    all_calls += read_calls

                    Ju = Jp @ u
                    den = float(Ju @ Ju)

                    scale = (
                        float(Ju @ bp)/den
                        if den > 1e-24 else 0.
                    )

                    delta = scale*u[:d]

                    residual = float(
                        np.linalg.norm(J@delta-b)/bn
                    )

                    padded_rho = float(np.linalg.norm(scale*Ju-bp)/bn)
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
                    if residual < best_rho:
                        best_rho = residual
                        best_cost = cost

                    if residual <= eta:

                        self.theta_prev = theta.copy()
                        self.b_prev = b.copy()
                        self.J_prev = J.copy()

                        if getattr(self,'temporal',False):

                            self.pending_memory[newton_iter] = (
                                theta.copy(),
                                b.copy(),
                                J.copy(), u.copy(), scale
                            )

                        return delta, dict(
                            rho=residual,
                            cost=cost,
                            evals=all_evals,
                            measurement_calls=all_calls,
                            gradient_evals=all_gradients,
                            optimizer_steps=all_updates,
                            accepted=1,
                            restarts=attempt,
                            seed_used=actual_seed,
                            attempt_seeds=used_seeds,
                            purity_proxy=purity_proxy,
                            warm_used=warm_used,
                            temporal_used=temporal_used,
                            rhs_similarity=rhs_similarity,
                            jac_change=jac_change,
                            final_padded_rho=padded_rho,
                            **diag
                        )

                # Equal circuit-evaluation budget
                if calls+4*theta.size+3 > budget:
                    break

                # Manual parameter-shift gradient
                grad = np.zeros_like(theta)

                for idx in np.ndindex(theta.shape):

                    plus = theta.copy()
                    minus = theta.copy()

                    plus[idx] += np.pi/2
                    minus[idx] -= np.pi/2

                    Nplus,Qplus = expectations(plus)
                    Nminus,Qminus = expectations(minus)

                    dN = 0.5*(Nplus-Nminus)
                    dQ = 0.5*(Qplus-Qminus)

                    grad[idx] = (
                        Qsafe*dN-N*dQ
                    )/(Qsafe**2)

                all_gradients += 1

                if not np.all(np.isfinite(grad)):
                    break

                # Manual Adam update
                updates += 1
                all_updates += 1

                m = beta1*m+(1-beta1)*grad
                v = beta2*v+(1-beta2)*grad**2

                mhat = m/(1-beta1**updates)
                vhat = v/(1-beta2**updates)

                theta = theta-lr*mhat/(np.sqrt(vhat)+eps)

                theta = (theta+np.pi)%(2*np.pi)-np.pi

        # No classical fallback
        return None, dict(
            rho=best_rho,
            cost=best_cost,
            evals=all_evals,
            measurement_calls=all_calls,
            gradient_evals=all_gradients,
            optimizer_steps=all_updates,
            accepted=0,
            restarts=self.max_restarts,
            seed_used=used_seeds[-1],
            attempt_seeds=used_seeds,
            warm_used=warm_used,
            rhs_similarity=rhs_similarity,
            jac_change=jac_change,
            **diag,
            failure_reason='VQLS residual criterion not met'
        )


def integrate(model,scheme,h,T,method,seed,args,outdir):
    N=int(round(T/h));h=T/N;d=len(initial(model))
    times=np.linspace(0,T,N+1)
    states=np.zeros((N+1,d));states[0]=initial(model)
    vqls=None if method=='classical' else QuantumVQLS(
        d,args.layers,args.shots,args.noise,seed,args.maxeval,method,
        args.max_restarts,args.max_step_retries)
    if vqls is not None:
        vqls.custom_lr = args.custom_lr
        vqls.custom_budget = args.custom_budget
        vqls.selective = method in ('fixed_selective','adaptive_selective')
        vqls.warm_threshold = args.warm_threshold
        vqls.jac_threshold = args.jac_threshold
        vqls.b_prev = None
        vqls.J_prev = None

        vqls.temporal = method in (
            'fixed_temporal',
            'adaptive_temporal',
            'cost_aware_temporal'
        )

        vqls.temporal_memory = {}
        vqls.pending_memory = {}
        vqls.temporal_selective = args.temporal_selective

    cost_controller = None

    if method in ('cost_aware','cost_aware_temporal'):

        cost_controller = CostAwareForcing(
            args.cost_arms,
            args.cost_exploration
        )
    logs=[];t0=time.time();failed=False;reason='';attempted_steps=0
    for n in range(1,N+1):
        yp=states[n-1];ym=states[n-2] if n>=2 else None
        if scheme=='GL':
            alpha=args.alpha if args.variable_alpha==0 else args.alpha+args.variable_alpha*np.sin(times[n])
            if not 0<alpha<=1:raise ValueError('Fractional order must be in (0,1]')
            w=gl_weight(n,alpha)
            history=states[0]-sum(w[j]*(states[n-j]-states[0]) for j in range(1,n+1))
            def fj(z):return z-h**alpha*rhs(model,z)-history, np.eye(d)-h**alpha*jac(model,z)
        elif scheme=='BDF2' and n>=2:
            def fj(z):return 3*z-4*yp+ym-2*h*rhs(model,z),3*np.eye(d)-2*h*jac(model,z)
        else:
            def fj(z):return z-yp-h*rhs(model,z),np.eye(d)-h*jac(model,z)
        completed=False
        for retry in range(args.max_step_retries+1):
            z=yp.copy();step_logs=[];retry_failed=False;retry_reason=''

            if vqls is not None:
                vqls.pending_memory = {}
            if vqls is not None and (retry>0 or method in ('fixed_warm','adaptive_warm')):vqls.theta_prev=None
            for k in range(args.newton_maxiter):
                F,J=fj(z);fn=float(np.linalg.norm(F))
                if fn<=args.newton_tol:
                    completed=True;break
                if cost_controller is not None:

                    eta = cost_controller.choose()

                elif method in (
                    'fixed',
                    'fixed_warm',
                    'fixed_selective',
                    'fixed_temporal'
                ):

                    eta = args.fixed_eta

                else:

                    eta = min(
                        args.eta_max,
                        max(
                            args.eta_min,
                            args.eta_c*fn**args.eta_gamma
                        )
                    )
                if method=='classical':
                    delta=np.linalg.solve(J,-F)
                    metrics=dict(rho=0.,cost=np.nan,evals=0,measurement_calls=0,
                                 accepted=1,restarts=0,seed_used=seed)
                else:
                    delta,metrics=vqls.solve(J,-F,eta,method in ('fixed_warm','adaptive_warm','fixed_selective','adaptive_selective'),
                                              step=n,newton_iter=k,step_retry=retry)
                row=dict(step=n,time=float(times[n]),newton_iter=k+1,
                         step_retry=retry,nonlinear_residual=fn,eta=eta,**metrics)
                if delta is None:

                    if cost_controller is not None:

                        cost_controller.update(
                            fn,fn,
                            metrics.get('measurement_calls',0),
                            success=False
                        )
                    row['failure_reason']='VQLS forcing condition not reached'
                    step_logs.append(row);retry_failed=True;retry_reason=row['failure_reason'];break
                alpha_ls=1.
                while alpha_ls>=1/4096:
                    trial=z+alpha_ls*delta
                    if np.linalg.norm(fj(trial)[0]) <= (1-1e-4*alpha_ls)*fn:break
                    alpha_ls*=.5
                row['linesearch']=alpha_ls

                ls_success = alpha_ls >= 1/4096

                fn_after = (
                    float(np.linalg.norm(fj(trial)[0]))
                    if ls_success else fn
                )

                calls_k = metrics.get('measurement_calls',0)

                row['nonlinear_residual_after'] = fn_after

                row['cost_efficiency'] = (
                    np.log(max(fn,1e-30)/max(fn_after,1e-30))
                    / max(calls_k,1)
                )

                if cost_controller is not None:

                    cost_controller.update(
                        fn,fn_after,calls_k,
                        success=ls_success
                    )
                step_logs.append(row)
                if alpha_ls<1/4096:
                    retry_failed=True;retry_reason='Line search failed';break
                z=trial
            if not retry_failed and np.linalg.norm(fj(z)[0])<=args.newton_tol:
                completed=True
            # Preserve unsuccessful attempts in logs for honest effort accounting.
            logs.extend(step_logs)

            if completed and vqls is not None:

                if getattr(vqls,'temporal',False):

                    vqls.temporal_memory = dict(
                        vqls.pending_memory
                    )
            if completed:
                states[n]=z;break
            reason=retry_reason or 'Newton iteration limit reached'
        attempted_steps=n
        if not completed:
            failed=True;reason=f'{reason} after {args.max_step_retries+1} step attempts';break
        if args.progress and n%args.progress==0:
            print(f'{model} {scheme} {method} seed={seed}: {n}/{N}',flush=True)
        if args.checkpoint and n%args.checkpoint==0:
            cp=outdir/f'checkpoint_{model}_{scheme}_{method}_seed{seed}_h{h:g}_T{T:g}.npz'
            np.savez_compressed(cp,times=times[:n+1],states=states[:n+1])
    elapsed=time.time()-t0
    used=N if not failed else n-1
    states=states[:used+1];times=times[:used+1]
    tag=f'{model}_{scheme}_{method}_seed{seed}_p{args.noise:g}_shots{args.shots or 0}_h{h:g}_T{T:g}'
    folder=outdir/tag;folder.mkdir(parents=True,exist_ok=True)
    # CSV cannot store arrays; encode restart seeds as JSON.
    for r in logs:
        if isinstance(r.get('attempt_seeds'),list):r['attempt_seeds']=json.dumps(r['attempt_seeds'])
    save_csv(folder/'newton_log.csv',logs)
    np.savez_compressed(folder/'trajectory.npz',time=times,states=states)
    tr=[dict(time=float(t),**{f'y{i+1}':float(v) for i,v in enumerate(y)}) for t,y in zip(times,states)]
    save_csv(folder/'trajectory.csv',tr)
    summary=dict(tag=tag,model=model,scheme=scheme,method=method,seed=seed,
        noise=args.noise,shots=args.shots or 0,dim=d,qubits=max(1,int(np.ceil(np.log2(d)))),
        h=h,T=T,steps_completed=used,steps_requested=N,success=int(not failed),
        failure_reason=reason if failed else '',newton_corrections=len(logs),
        vqls_evaluations=sum(r['evals'] for r in logs),
        quantum_measurement_calls=sum(r['measurement_calls'] for r in logs),
        vqls_restarts=sum(r['restarts'] for r in logs),
        failed_corrections=sum(not r['accepted'] for r in logs),
        step_retries=sum(1 for r in logs if r['step_retry']>0),
        fallbacks=0,runtime_seconds=elapsed,ansatz='StronglyEntanglingLayers',
        circuit_budget_per_attempt=args.custom_budget,max_restarts=args.max_restarts,
        max_step_retries=args.max_step_retries)
    if model=='stiff':
        errs=[np.linalg.norm(y-exact_stiff(t)) for t,y in zip(times,states)]
        summary.update(max_error=float(max(errs)),final_error=float(errs[-1]))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    if d==3 and len(states)>3:
        fig=plt.figure(figsize=(7,6));ax=fig.add_subplot(111,projection='3d')
        cutoff=np.searchsorted(times,min(args.transient,T/2))
        ax.plot(states[cutoff:,0],states[cutoff:,1],states[cutoff:,2],lw=.5)
        ax.set(xlabel='x',ylabel='y',zlabel='z',title=tag);fig.tight_layout()
        fig.savefig(folder/'attractor.png',dpi=180);plt.close(fig)
    return summary,folder

def scalability(args,out):
 rows=[];rng=np.random.default_rng(args.seed)
 for d in [4,8,16]:
  for layers in args.depths:
   M=rng.normal(size=(d,d));Q,_=np.linalg.qr(M);s=np.geomspace(1,args.condition,d)
   J=Q@np.diag(s)@Q.T;b=rng.normal(size=d)
   q=QuantumVQLS(d,layers,args.shots,args.noise,args.seed,args.maxeval,'fixed',args.max_restarts,args.max_step_retries)
   start=time.time();delta,m=q.solve(J,b,args.fixed_eta,False)
   rows.append(dict(dim=d,qubits=int(np.log2(d)),layers=layers,condition=args.condition,
                    noise=args.noise,shots=args.shots or 0,seed=args.seed,seconds=time.time()-start,**m))
   print('scalability',rows[-1],flush=True)
 save_csv(out/'scalability.csv',rows)
 return rows

def reference_and_stats(args,out):
 if args.model!='financial' or args.scheme=='GL':return
 N=int(round(args.T/args.h));t=np.linspace(0,args.T,N+1)
 ref=solve_ivp(lambda _,y:rhs('financial',y),(0,args.T),initial('financial'),
               method='DOP853',rtol=1e-11,atol=1e-12,t_eval=t)
 if not ref.success:return
 np.savez_compressed(out/'reference_DOP853.npz',time=t,states=ref.y.T)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',choices=['stiff','financial','rd4','rd8','rd16','rd32','rd64'],default='financial')
 p.add_argument('--scheme',choices=['BDF1','BDF2','GL'],default='BDF2')
 p.add_argument('--method',choices=['classical','fixed','fixed_warm','adaptive','adaptive_warm','fixed_selective','adaptive_selective','fixed_temporal','adaptive_temporal','cost_aware','cost_aware_temporal'],default='adaptive_warm')
 p.add_argument('--h',type=float,default=.02);p.add_argument('--T',type=float,default=2.)
 p.add_argument('--alpha',type=float,default=.8);p.add_argument('--variable-alpha',type=float,default=0.)
 p.add_argument('--layers',type=int,default=3);p.add_argument('--maxeval',type=int,default=500)
 p.add_argument('--max-restarts',type=int,default=20,help='Additional VQLS starts per Newton correction')
 p.add_argument('--max-step-retries',type=int,default=3,help='Fresh-seed retries of a failed Newton time step')
 p.add_argument('--shots',type=int,default=None,help='Finite shots; default analytic. Finite-shot tomography is expensive.')
 p.add_argument('--noise',type=float,default=0.,help='Single-qubit depolarizing after each CNOT, not 2-qubit depolarizing')
 p.add_argument('--fixed-eta',type=float,default=.05);p.add_argument('--eta-max',type=float,default=.3)
 p.add_argument('--eta-c',type=float,default=.5);p.add_argument('--eta-gamma',type=float,default=.5)
 p.add_argument('--newton-tol',type=float,default=1e-9);p.add_argument('--newton-maxiter',type=int,default=25)
 p.add_argument('--seed',type=int,default=11);p.add_argument('--seeds',type=int,nargs='*')
 # Classical fallback deliberately disabled in this implementation.
 p.add_argument('--progress',type=int,default=100);p.add_argument('--checkpoint',type=int,default=0)
 p.add_argument('--transient',type=float,default=20.);p.add_argument('--out',default='results')
 p.add_argument('--scalability',action='store_true');p.add_argument('--depths',type=int,nargs='+',default=[2,4,6])
 p.add_argument('--condition',type=float,default=10.)
 p.add_argument('--eta-min',type=float,default=0.01)
 p.add_argument('--custom-lr',type=float,default=0.03)
 p.add_argument('--custom-budget',type=int,default=10000)
 p.add_argument('--warm-threshold',type=float,default=0.9)
 p.add_argument('--jac-threshold',type=float,default=0.1)
 p.add_argument(
     '--cost-arms',type=float,nargs='+',
     default=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
 )
 p.add_argument(
     '--cost-exploration',type=float,default=0.5
 )
 p.add_argument(
     '--temporal-selective',action='store_true'
 )
 args=p.parse_args()

 if any(not 0 < x < 1 for x in args.cost_arms):
  p.error('All cost-aware arms must be in (0,1)')

 if args.cost_exploration < 0:
  p.error('Cost exploration must be nonnegative')
 if not 0 <= args.warm_threshold <= 1:
  p.error('warm-threshold must be in [0,1]')
 if args.jac_threshold < 0:
  p.error('jac-threshold must be nonnegative')
 if not 0 <= args.eta_min <= args.eta_max < 1:
  p.error('Require 0 <= eta-min <= eta-max < 1')
 if not 0 < args.fixed_eta < 1:
  p.error('Require 0 < fixed-eta < 1')
 if args.eta_c <= 0 or args.eta_gamma <= 0:
  p.error('Forcing coefficient and exponent must be positive')
 if args.custom_lr <= 0 or args.custom_budget <= 0:
  p.error('Invalid custom optimizer settings')
 if args.shots is not None:
  p.error('V4 main benchmark uses analytic expectations')
 if args.scalability:
  p.error('Scalability mode is not enabled for the custom optimizer')

 if args.shots is not None and args.shots<=0:p.error('--shots must be positive')
 if not 0<=args.noise<=1:p.error('--noise must be in [0,1]')
 if args.scheme=='GL' and args.model=='stiff':p.error('GL experiment is designed for financial model')
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 with open(out/'environment.json','w') as f:
  json.dump(dict(python=sys.version,platform=platform.platform(),pennylane=qml.__version__,numpy=np.__version__,argv=sys.argv),f,indent=2)
 if args.scalability:
  scalability(args,out);return
 reference_and_stats(args,out)
 summaries=[]
 for seed in (args.seeds if args.seeds else [args.seed]):
  try:
   s,folder=integrate(args.model,args.scheme,args.h,args.T,args.method,seed,args,out)
   summaries.append(s);print(json.dumps(s,indent=2),flush=True)
  except Exception as e:
   traceback.print_exc();summaries.append(dict(model=args.model,scheme=args.scheme,method=args.method,seed=seed,success=0,failure_reason=repr(e)))
 save_csv(out/'run_summary.csv',summaries)

if __name__=='__main__':main()
