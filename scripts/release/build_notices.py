#!/usr/bin/env python3
"""Write UTF-8 CLI notices from one successful Cargo JSON build and its metadata.

Includes build dependencies and proc macros conservatively. Never distribute the
input logs: Cargo records absolute paths. See THIRD_PARTY.md for the release steps.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SUPPLEMENT = Path('scripts/release/MIT-supplement.txt')
MIT_PACKAGES = {
    'equator': '0.2.2', 'equator-macro': '0.2.1', 'faer-traits': '0.24.0',
    'npyz': '0.8.4', 'pulp-wasm-simd-flag': '0.1.1', 'nano-gemm': '0.2.2',
    **{f'nano-gemm-{suffix}': '0.2.1' for suffix in ('c32', 'c64', 'codegen', 'core', 'f32', 'f64')},
}


def artifacts(stream):
    seen = {}
    finished = False
    cli = None
    for line in stream:
        event = json.loads(line)
        if finished:
            raise ValueError('expected a single build')
        if event['reason'] == 'build-finished':
            finished = event['success']
            if not finished:
                raise ValueError('failed build')
        if event['reason'] != 'compiler-artifact':
            continue
        package = event['package_id']
        seen.setdefault(package, set()).update(event['features'])
        if event.get('executable') and event['target']['name'] == 'fymesher':
            cli = package
    if not finished or cli is None:
        raise ValueError('incomplete build or missing fymesher executable')
    return cli, seen


def documents(package):
    root = Path(package['manifest_path']).parent
    paths = set()
    if package['license_file']:
        paths.add(root / package['license_file'])
    for path in root.iterdir():
        if path.name.upper().startswith(('LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'COPYRIGHT', 'THIRD_PARTY')):
            if path.is_dir():
                paths.update(p for p in path.rglob('*') if p.is_file())
            else:
                paths.add(path)
    for path in sorted(paths):
        yield path.relative_to(root), path


def render(metadata, stream):
    cli, features = artifacts(stream)
    packages = {p['id']: p for p in metadata['packages']}
    if packages[cli]['name'] != 'fymesher-cli' or not features.keys() <= packages.keys():
        raise ValueError('metadata does not match the CLI build')
    lines = ['fymesher CLI — GPL-3.0-or-later', 'Cargo build inventory (including build tools)']
    texts = {p: p for p in map(Path, ('LICENSE', 'LICENSE-GPL', 'LICENSE-MIT', 'LICENSE-APACHE', 'THIRD_PARTY.md'))}
    labels = {}
    for key in sorted(features, key=lambda k: (packages[k]['name'], packages[k]['version'], k)):
        pkg = packages[key]
        label = f"{pkg['name']} {pkg['version']}"
        # Distinguish multiple sources without printing local Cargo paths.
        labels[label] = labels.get(label, 0) + 1
        if labels[label] > 1:
            label += f' (source {labels[label]})'
        license_id = pkg['license'] or pkg['license_file']
        if not license_id:
            raise ValueError(f'{label}: unknown licence')
        lines.append(f"{label} | {license_id} | features: {', '.join(sorted(features[key])) or '-'}")
        docs = list(documents(pkg))
        if not docs and key not in metadata['workspace_members']:
            if (pkg['license'] != 'MIT' or MIT_PACKAGES.get(pkg['name']) != pkg['version']
                    or pkg['source'] != 'registry+https://github.com/rust-lang/crates.io-index'):
                raise ValueError(f'{label}: no licence text; review before shipping')
            texts[SUPPLEMENT] = SUPPLEMENT
        for name, path in docs:
            texts[Path(label) / name] = path
    for name, path in texts.items():
        text = (ROOT / path).read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError(f'{name}: empty notice')
        lines.extend(('', f'===== {name} =====', text))
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('messages', type=Path)
    args = parser.parse_args()
    try:
        with args.messages.open(encoding='utf-8') as stream:
            result = render(json.loads(args.metadata.read_bytes()), stream)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.buffer.write(result.encode('utf-8'))


if __name__ == '__main__':
    main()
