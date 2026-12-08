"""Content-addressed, read-only publication between the two approved accounts.

Only explicitly listed new campaign artifacts are copied. Original permissions
are never changed. Other-account readability must be proved before consumption.
Importing or planning does not touch a remote filesystem.
"""
from __future__ import annotations
import json,os,getpass
from pathlib import Path
from scale399_plan import campaign_root as approved_campaign_root
from scale399_qss import checked,digest,pointer,atomic_json,cache_lease,canonical_hash

def inside(path,roots):
 resolved=Path(path).resolve(strict=True)
 if not any(resolved.is_relative_to(Path(r).resolve(strict=True)) for r in roots):
  raise ValueError('Publication source outside approved campaign roots')
 return resolved

def publish(artifacts,destination,allowed_roots,identity):
 """Commit exact bytes then publish completion last, without hard-link chmod."""
 destination=Path(destination)
 if not artifacts:raise ValueError('Empty publication')
 expected=canonical_hash({'artifacts':artifacts,'identity':identity})
 with cache_lease(destination):
  final=destination/'complete.json'
  if final.exists():
   result=json.loads(final.read_text())
   if result['request_sha256']!=expected:raise ValueError('Publication identity collision')
   for p in result['artifacts'].values():checked(p)
   return result
  exported={}
  for name,source in sorted(artifacts.items()):
   if not name or '/' in name or '\\' in name or name.startswith('.'):raise ValueError('Unsafe artifact name')
   src=inside(checked(source),allowed_roots)
   dest=destination/(source['sha256']+src.suffix)
   if dest.exists():
    checked(dict(path=str(dest),sha256=source['sha256'],bytes=source['bytes']))
   else:
    tmp=destination/(dest.name+'.partial')
    with src.open('rb') as inp,tmp.open('xb') as out:
     for block in iter(lambda:inp.read(8<<20),b''):out.write(block)
     out.flush();os.fsync(out.fileno())
    checked(dict(path=str(tmp),sha256=source['sha256'],bytes=source['bytes']))
    tmp.chmod(0o444);os.replace(tmp,dest)
   exported[name]=pointer(dest)
  result=dict(status='PASS',request_sha256=expected,identity=identity,artifacts=exported,
              original_permissions_changed=False,complete_after_payloads=True)
  atomic_json(final,result);final.chmod(0o444);destination.chmod(0o755)
  return result

def check_access(publication,reader):
 if reader not in ('owner_a','owner_b'):raise ValueError('Unknown reader')
 if getpass.getuser()!=reader:raise PermissionError('Access proof must run as the named account')
 if publication['status']!='PASS':raise ValueError('Incomplete producer')
 for p in publication['artifacts'].values():checked(p)
 return dict(status='PASS',reader=reader,publication_sha256=canonical_hash(publication),
             artifacts={k:p['sha256'] for k,p in publication['artifacts'].items()})

def verify_readers(publication,access_receipts):
 expected=canonical_hash(publication)
 by={r['reader']:r for r in access_receipts}
 if set(by)!={'owner_a','owner_b'}:raise ValueError('Both account access proofs required')
 for r in by.values():
  if r.get('status')!='PASS' or r.get('publication_sha256')!=expected:raise ValueError('Stale account access proof')
 return True

def expose_new_campaign_artifacts(artifacts,campaign_root):
 """No-copy publication for NEW producer outputs, after their final receipts.

 The pinned private historical bases are excluded. This avoids a second copy of
 terabytes of fresh condition tensors. It must run as the owning account and
 is used only when all producers sharing a scene directory have completed.
 """
 user=getpass.getuser()
 root=Path(campaign_root).resolve(strict=True)
 if user not in ('owner_a','owner_b'):raise PermissionError('Not the owner of the new campaign root')
 expected=Path(approved_campaign_root(user)).resolve(strict=True)
 if root!=expected:
  from paper_controls_policy import ROOT as controls_root,VARIANTS,policy as controls_policy
  controls_allowed=user=='owner_a' and root in {(controls_root/v).resolve() for v in VARIANTS} and bool(controls_policy())
  from official_ood_policy import ROOT as official_root,policy as official_policy
  official_allowed=user=='owner_a' and root==official_root.resolve() and bool(official_policy())
  if not (controls_allowed or official_allowed):
   raise PermissionError('Not the owner of an explicitly authorized campaign root')
 if hasattr(os,'getuid') and root.stat().st_uid!=os.getuid():
  raise PermissionError('Campaign subtree is not owned by the executing account')
 for ptr in artifacts.values():
  p=inside(checked(ptr),[root])
  p.chmod(0o444)
  folder=p.parent
  while folder.is_relative_to(root):
   folder.chmod(folder.stat().st_mode|0o111)
   if folder==root:break
   folder=folder.parent
 return dict(status='PASS',artifacts=artifacts,publication='new_campaign_outputs_readonly',
             historical_source_permissions_changed=False,extra_payload_copy_bytes=0)
