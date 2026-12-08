"""Resolve native-example candidate packages from PyPI metadata only.

No wheel/source download, installation, dependency upgrade or GPU allocation.
Versions not pinned by the author are explicitly compatibility candidates.
The frozen base environment and existing renderer overlay must remain intact.
"""
import gzip
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
PINS = {
    'nerfview': '0.0.2', 'viser': '0.2.23', 'tyro': '0.9.5',
    'torchmetrics': '1.6.1', 'tensorboard': '2.19.0', 'omegaconf': '2.3.0',
    'splines': '0.3.3', 'imageio': '2.37.0', 'imageio-ffmpeg': '0.6.0',
    'tensorly': '0.9.0', 'scikit-learn': '1.6.1', 'matplotlib': '3.10.1',
    'scipy': '1.15.2', 'pygments': '2.19.1', 'ninja': '1.11.1.3',
    'docstring-parser': '0.16', 'shtab': '1.7.1', 'typeguard': '4.4.2',
    'websockets': '14.2', 'msgpack': '1.1.0', 'nodeenv': '1.9.1',
    'plyfile': '1.1', 'protobuf': '5.29.3', 'trimesh': '4.6.4',
    'yourdfpy': '0.0.57', 'lightning-utilities': '0.12.0',
    'absl-py': '2.2.2', 'grpcio': '1.71.0', 'markdown': '3.7',
    'tensorboard-data-server': '0.7.2', 'werkzeug': '3.1.3',
    'antlr4-python3-runtime': '4.9.3', 'joblib': '1.4.2',
    'threadpoolctl': '3.6.0', 'contourpy': '1.3.1', 'cycler': '0.12.1',
    'fonttools': '4.56.0', 'kiwisolver': '1.4.8', 'pyparsing': '3.2.1',
    'python-dateutil': '2.9.0.post0', 'six': '1.17.0',
    'lxml': '5.3.1', 'rtree': '1.4.0', 'svg-path': '6.3',
    'vhacdx': '0.0.8.post2', 'embreex': '2.17.7.post6',
}
DIRECT = ['nerfview==0.0.2', 'viser', 'tyro>=0.8.8', 'torchmetrics',
          'tensorboard', 'omegaconf', 'splines', 'imageio[ffmpeg]',
          'tensorly', 'scikit-learn', 'matplotlib', 'scipy']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', choices=['v1', 'v2', 'v3', 'v4'], default='v1')
    revision = parser.parse_args().revision
    output = OUT / f'dependency_metadata_plan_{revision}.json'
    if output.exists():
        raise FileExistsError('Preserve prior dependency resolution')
    before = json.loads((OUT / 'actual_hpc_inventory.json').read_text())
    overlay = json.loads((OUT / 'overlay_metadata.json').read_text())
    installed = {canonicalize_name(d['name']): d['version']
                 for d in before['installed_distributions'] + overlay['overlay_distributions']}
    cached = {}
    if revision in ('v2', 'v3', 'v4'):
        # nerfview pins both; preserve the renderer-only overlay and put the
        # required jaxtyping in the new native overlay, first on its own path.
        installed.pop('jaxtyping', None)
        PINS.update({'viser': '0.2.1', 'jaxtyping': '0.2.29', 'tyro': '0.9.35',
                     'typeguard': '2.13.3', 'scikit-image': '0.25.2',
                     'tifffile': '2025.3.13', 'shapely': '2.0.7'})
        previous = json.loads((OUT / 'dependency_metadata_plan_v1.json').read_text())
        cached = {p['metadata_url']: p for p in previous['packages']}
        if revision in ('v3', 'v4'):
            PINS.update({'tyro': '0.8.8', 'xxhash': '3.5.0', 'httpx': '0.28.1',
                         'anyio': '4.9.0', 'xatlas': '0.0.10', 'mapbox-earcut': '1.0.3'})
            previous = json.loads((OUT / 'dependency_metadata_plan_v2.json').read_text())
            cached.update({p['metadata_url']: p for p in previous['packages']})
        if revision == 'v4':
            PINS.update({'rpds-py': '0.27.1', 'attrs': '25.3.0', 'referencing': '0.36.2'})
            previous = json.loads((OUT / 'dependency_metadata_plan_v3.json').read_text())
            cached.update({p['metadata_url']: p for p in previous['packages']})
    platforms = [f'manylinux_2_{n}_x86_64' for n in range(31, 4, -1)]
    platforms += ['manylinux2014_x86_64', 'manylinux2010_x86_64', 'manylinux1_x86_64', 'linux_x86_64']
    tags = list(cpython_tags((3, 11), ['cp311'], platforms))
    tags += list(compatible_tags((3, 11), 'cp311', platforms))
    rank = {t: i for i, t in enumerate(tags)}
    environment = default_environment()
    environment.update(python_version='3.11', python_full_version='3.11.15',
                       os_name='posix', sys_platform='linux', platform_system='Linux',
                       platform_machine='x86_64', implementation_name='cpython')
    queue = [(s, 'native entry imports') for s in DIRECT]
    for d in overlay['overlay_distributions']:
        queue += [(s, 'existing overlay ' + d['name']) for s in d['requires']
                  if not Requirement(s).marker or Requirement(s).marker.evaluate({**environment, 'extra': ''})]
    selected, expanded, observations, problems = {}, set(), [], []
    reserved = 0
    def metadata(name):
        nonlocal reserved
        version = PINS.get(name)
        url = 'https://pypi.org/pypi/' + name + ('/' + version if version else '') + '/json'
        if url in cached:
            row = dict(cached[url])
            row['metadata_reused_from'] = 'retained preceding dependency plan with identical metadata_url'
            return row
        if reserved + 250000 > 8000000:
            raise RuntimeError('Metadata-only network reservation cap')
        reserved += 250000  # failed requests included; no retry
        req = urllib.request.Request(url, headers={'Accept-Encoding': 'gzip'})
        with urllib.request.urlopen(req, timeout=25) as response:
            data = response.read(250001)
            if len(data) > 250000:
                raise RuntimeError('Metadata response exceeded per-request bound: ' + name)
            raw = gzip.decompress(data) if response.headers.get('Content-Encoding') == 'gzip' else data
        reserved += len(data) - 250000  # successful response settles its reservation
        body = json.loads(raw)
        candidates = []
        for row in body['urls']:
            if row['yanked'] or (row.get('requires_python') and '3.11.15' not in SpecifierSet(row['requires_python'])):
                continue
            if row['filename'].endswith('.whl'):
                matching = set(parse_wheel_filename(row['filename'])[3]) & rank.keys()
                if matching:
                    candidates.append((min(rank[t] for t in matching), row))
        if candidates:
            chosen = min(candidates, key=lambda item: (item[0], item[1]['size']))[1]
        else:
            sdists = [r for r in body['urls'] if r['packagetype'] == 'sdist' and not r['yanked']]
            if len(sdists) != 1:
                raise RuntimeError('No unique compatible distribution: ' + name)
            chosen = sdists[0]
        return {'name': name, 'version': body['info']['version'], 'metadata_url': url,
                'metadata_wire_bytes': len(data), 'metadata_sha256': hashlib.sha256(raw).hexdigest(),
                'author_pin': name == 'nerfview', 'requires': body['info']['requires_dist'] or [],
                'filename': chosen['filename'], 'bytes': chosen['size'],
                'sha256': chosen['digests']['sha256'], 'url': chosen['url'],
                'distribution_kind': chosen['packagetype'],
                'requires_python': chosen.get('requires_python')}
    try:
        while queue:
            text, parent = queue.pop(0)
            req = Requirement(text)
            if req.marker and not req.marker.evaluate({**environment, 'extra': ''}):
                continue
            name = canonicalize_name(req.name)
            if name in installed:
                if installed[name] not in req.specifier:
                    problems.append({'dependency': text, 'parent': parent, 'frozen_version': installed[name]})
                observations.append({'requirement': text, 'parent': parent, 'reuse': installed[name]})
                continue
            if name not in selected:
                selected[name] = metadata(name)
            row = selected[name]
            if row['version'] not in req.specifier:
                problems.append({'dependency': text, 'parent': parent, 'candidate_version': row['version']})
            for extra in {''} | set(req.extras):
                if (name, extra) in expanded:
                    continue
                expanded.add((name, extra))
                for dep in row['requires']:
                    child = Requirement(dep)
                    if not child.marker or child.marker.evaluate({**environment, 'extra': extra}):
                        # Extra marker was evaluated in the parent's context.
                        child.marker = None
                        queue.append((str(child), name + ('[' + extra + ']' if extra else '')))
    except Exception as error:
        problems.append({'resolution_error': repr(error)})
    result = {'status': 'METADATA_CANDIDATE_READY' if not problems else 'METADATA_RESOLUTION_INCOMPLETE',
              'packages': sorted(selected.values(), key=lambda row: row['name']),
              'candidate_download_bytes': sum(p['bytes'] for p in selected.values()),
              'metadata_requests_reserved_including_failures': reserved,
              'metadata_received_bytes': sum(p['metadata_wire_bytes'] for p in selected.values()),
              'base_reuse': observations, 'problems': problems, 'remaining_queue': queue,
              'base_inventory_source': 'actual_hpc_inventory.json', 'overlay_inventory_source': 'overlay_metadata.json',
              'native_source_commit': before['commit'],
              'planner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'revision': revision,
              'overlay_shadowing': {'jaxtyping': {'old_renderer': '0.3.11', 'new_native': '0.2.29',
                 'author_required_by': 'nerfview==0.0.2', 'old_overlay_modified': False}} if revision in ('v2', 'v3', 'v4') else {},
              'source_repositories_not_in_pypi_total': [
                  'rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e',
                  'rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157'],
              'scope': 'Native imported API dependencies; no optional torchmetrics image-extra training metrics, viewer runtime, xformers training acceleration or wandb tracking was exercised.',
              'claim_limit': 'Compatibility candidate versions, not recovered author environment. Native import/build/runtime checks still required.',
              'wheel_or_source_downloaded': False, 'installed_or_upgraded': False, 'gpu_seconds': 0}
    with output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({key: result[key] for key in ('status', 'candidate_download_bytes', 'metadata_received_bytes', 'problems')}))


if __name__ == '__main__':
    main()
