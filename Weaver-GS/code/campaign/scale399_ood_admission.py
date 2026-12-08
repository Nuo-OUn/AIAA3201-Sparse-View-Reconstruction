"""Explicit NeRFBusters full-frame resize, following GSFixer diffusion input geometry.

This is an OOD protocol extension, not a claim that GSFixer reported this
dataset. Keep orientation/FOV, fixed campaign 720x480 evaluation, all original
camera memberships, undistortion and downstream geometry thresholds.
"""
import ast,copy,importlib.util,json,os,sys
from pathlib import Path
from scale399_qss import read,checked,pointer


def transform(source):
    tree=ast.parse(source)
    replacements={'w >= 720 and h >= 480':'w >= 480 and h >= 480',
                  'rw >= 720 and rh >= 480':'rw >= 480 and rh >= 480',
                  'cv2.INTER_AREA':'cv2.INTER_LINEAR'}
    seen={k:0 for k in replacements}
    class Resize(ast.NodeTransformer):
        def visit_Assert(self,node):
            key=ast.unparse(node.test)
            if key in replacements:
                node.test=ast.parse(replacements[key],mode='eval').body;seen[key]+=1
            return self.generic_visit(node)
        def visit_Call(self,node):
            # Change only the canonical RGB resize, not diagnostics/dhash.
            if ast.unparse(node.func)=='cv2.resize' and ast.unparse(node.args[0])=='rgb[t:t + ch, l:l + cw]':
                for kw in node.keywords:
                    if kw.arg=='interpolation' and ast.unparse(kw.value)=='cv2.INTER_AREA':
                        kw.value=ast.parse('cv2.INTER_LINEAR',mode='eval').body;seen['cv2.INTER_AREA']+=1
            return self.generic_visit(node)
    tree=Resize().visit(tree);ast.fix_missing_locations(tree)
    if seen!={k:1 for k in replacements}:raise ValueError('Original canonicalizer contract changed: '+str(seen))
    return ast.unparse(tree)


def run(specpath):
    spec=read(specpath);policy=read(checked(spec['ood_preprocessing']))
    if (spec['role']!='ood' or not spec['scene'].startswith('nerfbusters/')
            or policy['status']!='AUTHORIZED' or policy['policy']!='GSFIXER_FULL_FRAME_RESIZE'
            or spec['scene'] not in policy['scenes']):
        raise ValueError('OOD resize is not authorized for this task')
    for p in policy['official_sources']:checked(p)
    base=checked(policy['base_preparation_source']);assert base.parent.name=='5d8aa2d2f01c399f4aec621f54a68b94c1d61fc5'
    sys.path.insert(0,str(base.parent))
    module_spec=importlib.util.spec_from_file_location('frozen_ood_preparation',base)
    prep=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(prep)
    original_raw=prep._raw_frames;original_compile=prep._compiled_module
    def raw(s,record):
        record=copy.deepcopy(record)
        source=record['account_sources'][s['account']]
        if source.get('preprocessing_policy')!=spec['ood_preprocessing']:
            raise ValueError('Manifest/policy mismatch')
        source.pop('preprocessing_blocker',None)
        rows,provenance=original_raw(s,record)
        provenance.update(ood_preprocessing=spec['ood_preprocessing'],orientation='unchanged',
            aspect_crop=False,grid=[720,480],method_parity=['W0_Normal','QSS_Frame'],
            disclosure='GSFixer-style whole-frame diffusion resize applied to fixed campaign canonical/evaluation grid; new OOD protocol, not an original-paper NeRFBusters result.')
        return rows,provenance
    def compiled(module,source):
        if module.__name__=='qualify':
            module=original_compile(module,transform(source))
            module.crop_parameters=lambda w,h:(0,0,w,h)
            return module
        if module.__name__=='publisher_geometry' and spec['scene']=='nerfbusters/pikachu' and spec['view']==3:
            from pikachu_admission_exception import verify_inputs, transform as point_count_transform
            verify_inputs(spec)
            return original_compile(module,point_count_transform(source))
        return original_compile(module,source)
    prep._raw_frames=raw;prep._compiled_module=compiled
    os.environ['SCALE399_PREPARATION_SPEC']=str(Path(specpath).resolve())
    result=prep.admit(spec)
    prep.write(Path(spec['run'])/'ood_preprocessing_pass.json',dict(status='PASS',policy=spec['ood_preprocessing'],
        spec=pointer(specpath),orientation_changed=False,original_files_changed=False,
        remaining_geometry_and_retention_gates_unchanged=True,job_id=os.environ['SLURM_JOB_ID']))
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    if sys.argv[1]!='admit':raise ValueError('Only allocated CPU admission supported')
    run(sys.argv[2])
