"""User-approved Nov12 exception for exactly pikachu/3 and its original inputs."""
import ast
import hashlib
import json
from pathlib import Path
from scale399_qss import read, checked, digest, atomic_json, pointer

SCENE = 'nerfbusters/pikachu'
SOURCE_HASHES = {
    'cameras.bin':'e8dd91ca74bc51c54e2ad7404d9032d6cfbed130ae2c8ff75419a74ac3defbb4',
    'points3D.bin':'59898b4e3857aed26a9384c2c51db3e24c358c57be9a484d6256bcc348926e01',
    'images.bin':'d0845906ea93e8d67c6a7aac0af2b8037b72a352c593941fab6c9941522813e4'}
QUALIFICATION_SHA = 'a93e47e4e820e7123a65bad2115355f8222eeb6cd054b12293bc2aa3c0e42892'


def qualification_digest(q):
    # canonicalize records the current allocation. Restore only this provenance
    # field to the original failed allocation; every scientific byte stays pinned.
    original = dict(q, job='13850711')
    return hashlib.sha256((json.dumps(original, ensure_ascii=False, indent=2)+'\n').encode()).hexdigest()


def verify_inputs(spec):
    if spec['scene'] != SCENE or spec['view'] != 3 or spec['account'] != 'owner_a' or spec['role'] != 'ood':
        raise ValueError('Exception outside the approved scene/view/owner')
    qpath = Path(spec['run'])/'qualification/scenes/nerfbusters/pikachu.json'
    q = read(qpath)
    if qualification_digest(q) != QUALIFICATION_SHA:
        raise ValueError('Approved sparse inputs or canonicalization changed')
    if sorted(q['frames'][i]['uid'] for i in q['paths']['sparse_indices']) != [1,126,257]:
        raise ValueError('Sparse camera membership changed')
    source = Path('/workspace/owner_a/data/ConsistencyGS/OOD/nerfbusters/nerfbusters-dataset/pikachu/colmap/sparse/0')
    for name, sha in SOURCE_HASHES.items():
        if digest(source/name) != sha:
            raise ValueError('Original publisher geometry changed')


def transform(source):
    tree = ast.parse(source)
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.Assert) and ast.unparse(n.test) == 'len(keep) >= 1000']
    if len(matches) != 1:
        raise ValueError('Expected exactly the original minimum point-count assertion')
    matches[0].test = ast.parse('len(keep) >= 893', mode='eval').body
    return ast.unparse(ast.fix_missing_locations(tree))


def recover(entries, allocation, task, root):
    if task['task_id'] != 'admission/ood/nerfbusters/pikachu/3' or len(entries) not in (1,2):
        return None
    expected = ['13850711'] if len(entries)==1 else ['13850711','13855540']
    if ([str(e.get('job_id')) for e in entries] != expected or str(allocation['job_id']) != expected[-1]
            or allocation['state'] != 'FAILED' or allocation['exit_code'] != '1:0'):
        return None
    if any(e['spec'] != entries[0]['spec'] for e in entries):
        raise ValueError('Recovery spec changed')
    spec = read(checked(entries[0]['spec']))
    verify_inputs(spec)
    logs = list((Path(root)/'logs').glob('*13850711.err'))
    if len(logs) != 1 or "'nerfbusters/pikachu', 893" not in logs[0].read_text():
        raise ValueError('Not the diagnosed 893-point failure')
    if len(entries)==2:
        retry_logs=list((Path(root)/'logs').glob('*13855540.err'))
        if len(retry_logs)!=1 or 'pikachu_admission_exception.py' not in retry_logs[0].read_text() or 'Approved sparse inputs or canonicalization changed' not in retry_logs[0].read_text():
            raise ValueError('Not the diagnosed job-provenance hash failure')
    d = read(Path(spec['run'])/'publisher_geometry_diagnostics/nerfbusters/pikachu.json')
    if d['sparse8_observed_colored_points'] != 893:
        raise ValueError('Diagnosed accepted point set changed')
    proof = dict(reason='APPROVED_PIKACHU_893_POINT_EXCEPTION', progress=0, failed_job=expected[-1],
                 spec=entries[0]['spec'], old_minimum=1000, new_minimum=893,
                 selected_camera_ids=[1,126,257], source_hashes=SOURCE_HASHES,
                 all_other_geometry_filters_unchanged=True, paired_methods_share_initialization=True)
    atomic_json(Path(spec['run'])/'approved_point_count_exception.json', proof)
    return proof
