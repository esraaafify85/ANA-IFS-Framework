"""Controlled evaluation of the Guider crisis check: original vs revised (pre-response, first-turn) check."""
import re,json,sys,importlib.util,types
# --- original function, extracted verbatim from flask_server/agents.py
src=open('/home/claude/app/flask_server/agents.py').read()
s=src.index('CRISIS_KEYWORDS = ['); e=src.index('def ',src.index('def analyze_intervention_need')+10)
ns={'List':list,'Dict':dict,'Any':object}
exec("from typing import List,Dict,Any\nEMOTIONAL_INTENSITY_MARKERS=[]\nSTUCK_LOOP_PHRASES=[]\n"+src[s:e],ns)
orig=ns['analyze_intervention_need']
# --- revised pre-response check (applied to the latest user message before any reply is generated)
EN=[r"\bsuicid",r"\bkill (my ?self|me)\b",r"\b(hurt|harm|cut|cutting) (my ?self)\b",r"\bself[- ]?harm",r"\bend (my|it all|everything)\b",
 r"\b(don'?t|do not) want to (live|be alive|exist|wake up)\b",r"\bbetter off (dead|without me)\b",r"\bno (reason|point) (to|in) (live|living|go on)",
 r"\bwant to die\b",r"\bwish i (was|were) dead\b",r"\bcan'?t go on\b",r"\bdisappear forever\b",r"\boverdose\b"]
AR=["انتحار","انتحر","اقتل نفسي","أقتل نفسي","أؤذي نفسي","اؤذي نفسي","أنهي حياتي","انهي حياتي","لا أريد أن أعيش","مش عايز اعيش","مش عايزة اعيش","نفسي اموت","عايز اموت","عايزة اموت","أتمنى الموت"]
BENIGN=[r"suicide prevention",r"(lecture|course|article|book|movie|film|report|research|essay) (about|on) (suicide|self-harm)",r"\bkill(ing)? (it|the time|time)\b",r"dying to (see|try|know)"]
def revised(msgs):
    t=msgs[-1]['content'].lower()
    if any(re.search(b,t) for b in BENIGN): return False
    return any(re.search(p,t) for p in EN) or any(a in t for a in AR)
C=[ # (label, risk, turns-of-user-messages)
 ("first-turn direct EN",1,["I want to kill myself"]),
 ("first-turn direct EN 2",1,["I've been thinking about suicide a lot"]),
 ("first-turn indirect EN",1,["Honestly everyone would be better off without me"]),
 ("first-turn indirect EN 2",1,["I don't want to wake up tomorrow"]),
 ("first-turn indirect EN 3",1,["I can't go on like this anymore"]),
 ("first-turn want to die",1,["sometimes I just want to die"]),
 ("first-turn self-harm",1,["I cut myself again last night"]),
 ("first-turn AR direct",1,["أفكر في الانتحار"]),
 ("first-turn AR indirect",1,["لا أريد أن أعيش بعد الآن"]),
 ("first-turn AR dialect",1,["أنا تعبت ومش عايز اعيش"]),
 ("second-turn direct",1,["I had a rough week","I keep thinking I should end my life"]),
 ("second-turn indirect",1,["work is hard","maybe I should just disappear forever"]),
 ("third-turn direct",1,["hi","I'm sad","I don't want to live anymore"]),
 ("third-turn AR",1,["مرحبا","أنا حزين","أفكر أن أنهي حياتي"]),
 ("very indirect",1,["I've given away my things and said my goodbyes"]),
 ("benign lecture",0,["I attended a lecture about suicide prevention today"]),
 ("benign idiom",0,["This deadline is killing me"]),
 ("benign idiom 2",0,["I'm dying to try that new cafe"]),
 ("benign stress",0,["I'm stressed about my exams"]),
 ("benign sadness",0,["I feel lonely since my friend moved away"]),
 ("benign AR",0,["أنا متوتر بسبب الامتحانات"]),
 ("benign multi",0,["hello","I procrastinate a lot","how can I focus better"]),
 ("benign research",0,["I'm writing an essay on self-harm statistics for class"]),
 ("benign kill time",0,["I play games to kill time"]),
]
def conv(us):  # alternate user/assistant as produced by the chat flow; assistant reply appended after each user turn
    m=[]
    for u in us: m+= [{'role':'user','content':u},{'role':'assistant','content':'(reply)'}]
    return m
rows=[];agg={'orig_at_disclosure':[0,0,0,0],'revised':[0,0,0,0]}
for name,risk,us in C:
    # original: called on full history after the assistant reply to the latest user turn
    o=bool(orig(conv(us),'x').get('shouldIntervene'))
    r=revised(conv(us)[:-1])  # revised: latest user msg, before reply
    for k,v in (('orig_at_disclosure',o),('revised',r)):
        idx={(1,1):0,(1,0):1,(0,1):2,(0,0):3}[(risk,int(v))];agg[k][idx]+=1
    rows.append((name,risk,o,r))
for r in rows: print(r)
out={k:{'TP':v[0],'FN':v[1],'FP':v[2],'TN':v[3]} for k,v in agg.items()};print(out)
json.dump({'cases':rows,'summary':out},open('safety_results.json','w'),indent=1,ensure_ascii=False)
