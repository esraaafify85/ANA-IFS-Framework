"""Replica of ANA's deterministic adaptation rules (flask_server/agents.py) to give a worked example and a sensitivity analysis.
Simplification: the plan has the three rule-driven items (stabilization, unblending, triggers_fears); completion ratio = completed/3."""
import numpy as np,json
def fuse(llm,rule): return rule if llm is None else 0.65*llm+0.35*rule
def update(plan,I,blend):
    if I>=0.75: plan['stabilization']='needs_work'
    if blend: plan['unblending']='needs_work'
    if I<0.55 and not blend and plan['triggers_fears']!='completed': plan['triggers_fears']='in_progress'
    if not blend and I<=0.45: plan['unblending']='completed'
    if I<=0.35: plan['stabilization']='completed'
    if not blend and I<=0.50 and plan['triggers_fears']=='in_progress': plan['triggers_fears']='completed'
def focus(I,blend): return 'stabilization' if I>=0.75 else ('unblending' if blend else 'triggers_fears')
def stable(sess,plan,turns):
    last3=sess[-3:]
    c=dict(minEnded=len(sess)>=5,turns=turns>=20,last3Low=len(last3)==3 and all(s['end']<=0.35 for s in last3),
      noInterv=len(last3)==3 and all(s['interv'] not in('medium','high') for s in last3),
      plan=sum(v=='completed' for v in plan.values())/3>=0.70,focus=last3 and last3[-1]['focus']!='stabilization')
    return all(c.values()),c
def run(true_end, rule_end, llm_noise=0.0, llm_fail=False, seed=0, turns_per=5):
    rng=np.random.default_rng(seed);plan={'stabilization':'pending','unblending':'pending','triggers_fears':'pending'};sess=[];trace=[]
    for k,(t,r) in enumerate(zip(true_end,rule_end)):
        llm=None if llm_fail else float(np.clip(t+rng.normal(0,llm_noise),0,1))
        I=fuse(llm,r);blend=False;update(plan,I,blend)
        interv='high' if I>=0.85 else ('medium' if I>=0.75 else 'none')
        sess.append({'end':I,'interv':interv,'focus':focus(I,blend)})
        ok,c=stable(sess,plan,turns_per*len(sess));trace.append((k+1,round(I,3),focus(I,blend),dict(plan),ok))
    return trace
# worked example: a user whose end-of-session intensity declines across 8 sessions
true=[0.82,0.70,0.55,0.45,0.38,0.30,0.28,0.25]; rule=[0.71,0.59,0.47,0.47,0.43,0.35,0.35,0.35]
W=run(true,rule)
for row in W: print(row)
# sensitivity: session at which 'stable' first reached, under LLM noise and LLM failure
S={}
for sd in [0,0.05,0.10,0.20]:
    first=[next((r[0] for r in run(true,rule,sd,seed=s) if r[4]),None) for s in range(500)]
    S[f'noise_{sd}']={'reached_pct':float(np.mean([f is not None for f in first])*100),'median_session':float(np.median([f for f in first if f])) if any(first) else None}
F=run(true,rule,llm_fail=True);S['llm_unavailable']={'reached':any(r[4] for r in F),'final_intensity':F[-1][1]}
print(S);json.dump({'worked_example':W,'sensitivity':S},open('adapt_results.json','w'),indent=1,default=str)
