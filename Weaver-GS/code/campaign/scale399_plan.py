"""Build a preparation-only, immutable reconstruction dependency graph.
Nothing in this module submits work or interprets performance as success.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
USERS=("owner_a","owner_b")
VIEWS=(6,3,9)  # complete the predeclared central density table first
METHODS=("G1_Normal","W0_Normal","Random_Frame","QSS_Frame")
OOD_METHODS=("W0_Normal","QSS_Frame")
MAIN_CASES=28*len(VIEWS)*len(METHODS)
OOD_CASES=21*len(VIEWS)*len(OOD_METHODS)
RUN="qss_scale399_20261108"

def campaign_root(account):
 if account not in USERS:raise ValueError('Unknown campaign owner')
 # sbian's private home is not traversable by hyan. Only this newly created,
 # sbian-owned experiment subtree is shared; historical home permissions stay.
 return ('/workspace/owner_a/exp/ConsistencyGS/'+RUN if account=='owner_a' else
         '/workspace/owner_a/exp/ConsistencyGS/qss_scale399_exchange_20261108/owner_b')

def digest(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def owner(scene):
 return USERS[int(hashlib.sha256(scene.encode()).hexdigest(),16)%2]

def build(train,test,ood):
 if len(train)!=112 or len(test)!=28 or len(ood)!=21:raise ValueError("Expected exactly112/28/21 scenes")
 if len(set(train+test))!=140 or len(set(ood))!=21:raise ValueError("Duplicate or overlapping splits")
 tasks=[]
 assignments={}
 for scene_list in (train,test,ood):
  assignments.update({s:USERS[i%2] for i,s in enumerate(sorted(scene_list,key=lambda x:digest(x)))})
 def account_for(scene):return assignments[scene]
 def add(key,stage,account,gpus,deps=(),priority=0,**kw):
  tasks.append(dict(task_id=key,stage=stage,account=account,gpus=gpus,depends_on=list(deps),priority=priority,status="NOT_SUBMITTED",**kw));return key
 prep=[]
 runtime={u:add('runtime_preflight/'+u,'runtime_preflight',u,0,priority=-200) for u in USERS}
 for s in sorted(train):
  for v in VIEWS:
   admission=add(f"admission/train/{s}/{v}","admission",account_for(s),0,[runtime[account_for(s)]],priority=-10,scene=s,view=v,split="train")
   data=add(f"data/{s}/{v}","training_data",account_for(s),1,[admission],priority=0,scene=s,view=v)
   prep.append(add(f"publish/data/{s}/{v}","publish",account_for(s),0,[f"data/{s}/{other}" for other in VIEWS],priority=-20,scene=s,view=v,artifact_kind="training_data",readers=list(USERS)))
 # The same finalized data/schedule must be available locally to BOTH training accounts.
 tr={m:add(f"train/{m}","repair_train",u,4,[*prep,runtime[u]],priority=-100,model=m,updates=1000,global_conditions=4,global_videos=8)
     for m,u in zip(("G1","W0"),USERS)}
 for m in tuple(tr):
  tr[m]=add(f"publish/model/{m}","publish",USERS[0] if m=='G1' else USERS[1],0,[tr[m]],priority=-99,model=m,artifact_kind="repair_endpoint",readers=list(USERS))
 candidates=[]
 for s in sorted(train):
  for v in VIEWS:
   cache=add(f"scorer_cache/{s}/{v}","scorer_candidates",account_for(s),1,[tr['W0'],f"data/{s}/{v}"],priority=1,scene=s,view=v,parents=[7000,17000,27000],paths_per_stage=1,modes=["normal","reverse","nonuniform"])
   candidates.append(add(f"publish/scorer_cache/{s}/{v}","publish",account_for(s),0,[cache],priority=-20,scene=s,view=v,artifact_kind="scorer_features",readers=list(USERS)))
 scorer=add("train/QSS_Frame","scorer_train",USERS[1],0,candidates,priority=-90,epochs_max=200,patience=20,checkpoint_rule="training-scene-validation pairwise loss")
 scorer=add("publish/model/QSS_Frame","publish",USERS[1],0,[scorer],priority=-99,artifact_kind="scorer_endpoint",readers=list(USERS))
 for split,scenes in (("main",test),("ood",ood)):
  for vi,v in enumerate(VIEWS):
   for si,s in enumerate(sorted(scenes)):
    account=account_for(s);key=f"{split}/{s}/{v}";base=100 if split=="ood" else 10+vi*20
    admission=add("admission/"+key,"admission",account,0,[runtime[account]],priority=base-5,scene=s,view=v,split=split)
    parent=add(key+"/parent7k","parent7k",account,1,[admission],priority=base-2,scene=s,view=v,split=split)
    ref=add(key+"/reference27k","reference_candidates",account,1,[parent,tr['W0']],priority=base,scene=s,view=v,split=split,
     stop_iteration=27000,generate_after_last_stage=True,formal_evaluation=False,reference_strategy="historical_W0_three_mode_B",candidate_protocol="fixed_reference_trajectory")
    exported=add(key+"/export_reference","export_reference",account,1,[ref],priority=base-4,scene=s,view=v,split=split,features_before_scorer=True)
    methods=METHODS if split=="main" else OOD_METHODS
    for m in methods:
     deps=[parent,tr['G1' if m=='G1_Normal' else 'W0']]
     if m in ("Random_Frame","QSS_Frame"):
      deps+=[exported]
      if m=="QSS_Frame":deps+=[scorer]
      selection=add(key+"/select/"+m,"select",account,0,deps,priority=base-5,scene=s,view=v,method=m,split=split)
      deps=[parent,selection]
     add(key+"/recon/"+m,"reconstruction",account,1,deps,priority=base-3,scene=s,view=v,method=m,split=split,dataset="DL3DV" if split=="main" else s.split("/")[0],iterations=30000,
      output=f"{campaign_root(account)}/reconstruction/{split}/{s}/{v}/{m}")
 for ablation in ('without_reference','without_defect','without_camera','rgb_only','lpips_only'):
  add('analysis/'+ablation,'offline_ablation',USERS[1],0,[scorer],priority=500,variant=ablation,full_reconstruction=False)
 validate(tasks)
 return tasks

def validate(tasks):
 by={t['task_id']:t for t in tasks}
 if len(by)!=len(tasks):raise ValueError("Duplicate logical task")
 formal=[t for t in tasks if t['stage']=='reconstruction']
 if len(formal) not in (399,MAIN_CASES+OOD_CASES):raise ValueError("Wrong formal experiment count")
 # Accept the immutable original graph while the explicitly extended graph is
 # being prepared. Existing task identities and running jobs remain valid.
 ood_methods=("QSS_Frame",) if len(formal)==399 else OOD_METHODS
 for split,scene_count,methods in (("main",28,METHODS),("ood",21,ood_methods)):
  cases=[t for t in formal if t['split']==split]
  scenes={t['scene'] for t in cases}
  expected={(s,v,m) for s in scenes for v in VIEWS for m in methods}
  if len(scenes)!=scene_count or len(cases)!=len(expected) or {
      (t['scene'],t['view'],t['method']) for t in cases}!=expected:
   raise ValueError("Incomplete or unauthorized formal pairs: "+split)
 visiting=set();visited=set()
 def walk(k):
  if k in visiting:raise ValueError("Cyclic dependency")
  if k in visited:return
  if k not in by:raise ValueError("Unknown dependency "+k)
  visiting.add(k)
  for dep in by[k]['depends_on']:walk(dep)
  visiting.remove(k);visited.add(k)
 for t in tasks:
  if t['account'] not in USERS or t['gpus'] not in (0,1,4):raise ValueError("Invalid resource owner")
  walk(t['task_id'])
 return True

def write_plan(dest,tasks):
 dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
 graph=dict(schema=1,mode="PREPARE_ONLY",submission_authorized=False,formal_reconstructions=sum(t['stage']=='reconstruction' for t in tasks),accounts=list(USERS),account_gpu_cap=8,total_gpu_cap=16,tasks=tasks)
 graph['graph_sha256']=digest(tasks)
 (dest/'task_graph.json').write_text(json.dumps(graph,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 fields=['task_id','split','scene','view','method','account','gpus','iterations','status','depends_on','output']
 with (dest/'experiment_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for t in tasks:
   if t['stage']=='reconstruction':w.writerow({k:json.dumps(t[k]) if k=='depends_on' else t.get(k,'') for k in fields})
 return graph

def main():
 p=argparse.ArgumentParser();p.add_argument('--splits',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 root=Path(a.splits)
 load=lambda n:(root/(n+'_scene_ids.txt')).read_text(encoding='utf-8').split()
 write_plan(a.output,build(load('train'),load('test'),load('ood')))
if __name__=='__main__':main()
