#!/usr/bin/env python3
"""Export committed main as a single root commit, or --append to a clean public clone.

Never edit files to hide findings: a public tree
must be identical to main. Audit failures discard the private staging clone.
Counts are unique paths across revisions, not occurrences or matching lines.
"""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

ADDRESS = b'lukas@apothekary.dev'
PUBLIC_ROOT = b'28571e0faee46a2c0b9277f8d08650578d41095e'
OWNER = b'Lukas Langsadl <' + ADDRESS + b'>'
EMAIL = re.compile(rb'[\w.+%-]{1,64}@[\w.-]+\.[a-zA-Z]{2,}')
# Public upstream attributions must remain intact. Example domains are fixtures.
PUBLIC_DOMAINS = {b'unibe.ch', b'cs.rwth-aachen.de', b'example.com', b'example.org'}
PATTERNS = {
    'private-path': rb'/(?:home|Users|run/media)/[\w.-]+|[A-Z]:\\Users\\',
    'host': rb'(?<![a-z0-9])ro0\d(?![a-z0-9])|\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b',
    'token': rb'-----BEGIN (?:\w+ )?PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-|xox[baprs]-)[\w-]{20,}|AKIA[A-Z0-9]{16}|(?:api[_-]?key|password|access[_-]?token)\s*[:=]\s*[\x22\x27]?[\w+/=-]{12,}',
}
CHECKS = {name: re.compile(pattern, re.I) for name, pattern in PATTERNS.items()}
IMAGE = re.compile(rb'\.(?:jpe?g|png|gif|webp|svgz?|bmp|tiff?|avif|ico|heic|exr|tga)$', re.I)
IMAGE_HEADER = re.compile(rb'\xff\xd8\xff|\x89PNG\r\n\x1a\n|GIF8[79]a|RIFF.{4}WEBP|II\x2a\0|MM\0\x2a', re.S)


def cleared_images():
    manifest = Path(__file__).with_name('cleared_images.txt')
    if not manifest.exists():
        return {}
    cleared = {}
    for line in manifest.read_bytes().splitlines():
        match = re.fullmatch(rb'([0-9a-f]{64}) [ *](.+)', line)
        if not match or match[2] in cleared:
            raise SystemExit('Invalid or duplicate image clearance')
        cleared[match[2]] = match[1]
    return cleared


def git(repo, *args, data=None):
    return subprocess.check_output(['git', *args], cwd=repo, input=data)


def check_destination(source, dest, append=False):
    roots = git(source, 'worktree', 'list', '--porcelain', '-z').split(b'\0')
    protected = [Path(os.fsdecode(r[9:])).resolve() for r in roots if r.startswith(b'worktree ')]
    protected.append((Path.home() / 'fymesher').resolve())
    if (dest.exists() and not append) or any(dest.is_relative_to(root) for root in protected):
        raise SystemExit('Refusing existing destination or source worktree')
    if not dest.parent.is_dir() or any((p / '.git').exists() for p in dest.parents):
        raise SystemExit('Choose an existing parent outside Git checkouts')
    if not append:
        return None
    if not (dest / '.git').is_dir() or (dest / '.git').is_symlink() or \
            git(dest, 'rev-parse', '--show-toplevel').strip() != os.fsencode(dest):
        raise SystemExit('Expected a standalone public clone')
    parent = git(dest, 'rev-parse', 'HEAD').strip()
    if (git(dest, 'branch', '--show-current').strip() != b'main'
            or git(dest, 'rev-parse', 'refs/remotes/origin/main').strip() != parent
            or git(dest, 'rev-list', '--max-parents=0', 'HEAD').splitlines() != [PUBLIC_ROOT]
            or git(dest, 'rev-list', '--merges', 'HEAD')
            or git(dest, 'status', '--porcelain', '--ignored', '--untracked-files=all')):
        raise SystemExit('Expected clean main at origin/main with linear public history')
    return parent


def snapshot(source, clean, original, tree, message, dest, parent):
    # Pack from the tree, not the commit: private history never enters clean.
    fmt = git(source, 'rev-parse', '--show-object-format').strip().decode()
    git(source, 'init', '-q', '--template=', '-b', 'main', '--object-format=' + fmt, clean)
    git(clean, 'config', 'core.logAllRefUpdates', 'false')
    with tempfile.TemporaryFile(dir=clean.parent) as pack:
        subprocess.run(['git', 'pack-objects', '--stdout', '--revs'], cwd=source,
                       input=tree, stdout=pack, check=True)
        pack.seek(0)
        subprocess.run(['git', 'index-pack', '--stdin'], cwd=clean, stdin=pack,
                       stdout=subprocess.DEVNULL, check=True)
    env = os.environ.copy()
    for role in ('AUTHOR', 'COMMITTER'):
        env[f'GIT_{role}_NAME'] = 'Lukas Langsadl'
        env[f'GIT_{role}_EMAIL'] = ADDRESS.decode()
    parents = []
    if parent:
        git(clean, 'fetch', '--quiet', '--no-tags', dest, parent)
        parents = ['-p', parent]
    root = subprocess.check_output(['git', 'commit-tree', tree.strip(), *parents, '-m', message],
                                   cwd=clean, env=env).strip()
    git(clean, 'update-ref', 'refs/heads/main', root)
    addresses = git(source, 'log', '--format=%ae%n%ce', original)
    return set(addresses.lower().splitlines()) - {ADDRESS}


def rewrite(repo):
    commits = git(repo, 'rev-list', '--reverse', '--topo-order', 'main').splitlines()
    mapping = {}
    old = set()
    for oid in commits:
        header, message = git(repo, 'cat-file', 'commit', oid).split(b'\n\n', 1)
        lines = []
        for line in header.splitlines():
            key, value = line.split(b' ', 1)
            if key == b'parent':
                value = mapping[value]
            elif key in (b'author', b'committer'):
                identity, date, zone = value.rsplit(b' ', 2)
                old.add(identity.rsplit(b'<', 1)[1].rstrip(b'>').lower())
                value = b' '.join((OWNER, date, zone))
            elif key not in (b'tree', b'encoding'):
                raise SystemExit('Unsupported commit header (signed commit?)')
            lines.append(key + b' ' + value)
        message = EMAIL.sub(ADDRESS, message)
        raw = b'\n'.join(lines) + b'\n\n' + message
        mapping[oid] = git(repo, 'hash-object', '-w', '-t', 'commit', '--stdin', data=raw).strip()
    git(repo, 'update-ref', 'refs/heads/main', mapping[commits[-1]])
    return old - {ADDRESS}


def findings(data, old, denied):
    result = {key for key, pattern in CHECKS.items() if pattern.search(data)}
    if any(pattern.search(data) for pattern in denied):
        result.add('private-name')
    lower = data.lower()
    if any(addr and addr in lower for addr in old):
        result.add('old-address')
    if b'@' in data and b'\0' not in data:
        for addr in EMAIL.findall(lower):
            if addr.endswith(b'@300.json'):  # router cell filename, not a mailbox
                continue
            if addr != ADDRESS and addr.split(b'@')[1] not in PUBLIC_DOMAINS:
                result.add('address')
    return result


def audit(repo, old, denied):
    cleared = cleared_images()
    paths = defaultdict(set)
    tip = set()
    reports = {key: defaultdict(set) for key in ('tip', 'history', 'messages')}
    for i, oid in enumerate(git(repo, 'rev-list', 'main').splitlines()):
        header, message = git(repo, 'cat-file', 'commit', oid).split(b'\n\n', 1)
        for key in (b'author', b'committer'):
            if b'\n' + key + b' ' + OWNER + b' ' not in header:
                raise SystemExit('Identity mismatch')
        for name in findings(message, old, denied):
            reports['messages'][name].add(oid)
        for entry in git(repo, 'ls-tree', '-rz', oid).split(b'\0')[:-1]:
            meta, path = entry.split(b'\t', 1)
            _, kind, blob = meta.split()
            if kind != b'blob':
                raise SystemExit('Review submodules before export')
            paths[blob].add(path)
            if not i:
                tip.add((blob, path))
    print('unique blobs:', len(paths), 'tip files:', len(tip))
    with subprocess.Popen(['git', 'cat-file', '--batch'], cwd=repo, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as batch:
        for blob, names in paths.items():
            batch.stdin.write(blob + b'\n')
            batch.stdin.flush()
            size = int(batch.stdout.readline().split()[2])
            data = batch.stdout.read(size)
            flags = findings(data, old, denied)
            if batch.stdout.read(1) != b'\n':
                raise SystemExit('Short blob read')
            for path in names:
                issues = flags | findings(path, old, denied)
                if path.split(b'/', 1)[0] == b'orch':
                    issues.add('orch')
                if IMAGE.search(path) or IMAGE_HEADER.match(data):
                    if cleared.get(path) != hashlib.sha256(data).hexdigest().encode():
                        issues.add('rights-review')
                for name in issues:
                    reports['history'][name].add(path)
                    if (blob, path) in tip:
                        reports['tip'][name].add(path)
    if batch.returncode:
        raise SystemExit('Cannot read blobs')
    for scope, groups in reports.items():
        print(scope, {key: len(values) for key, values in sorted(groups.items())})
        for key, values in sorted(groups.items()):
            for value in sorted(values):
                print(scope, key, os.fsdecode(value) if not findings(value, old, denied) else '[redacted]')
    if any(reports.values()):
        raise SystemExit('Audit blocked export; no destination created')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('-m', '--message', help='message for the new commit')
    parser.add_argument('--append', action='store_true', help='fast-forward a clean public main at origin/main; never push')
    mode.add_argument('--keep-history', action='store_true', help='rewrite and audit all main commits instead')
    parser.add_argument('--deny-regex', action='append', required=True,
                        help='case-insensitive private name pattern (repeatable; paths, blobs, messages)')
    args = parser.parse_args()
    if args.append and args.keep_history:
        parser.error('--append requires --message')
    if not args.keep_history and not args.message.strip():
        parser.error('Supply a nonempty commit message')
    try:
        denied = [re.compile(pattern.encode(), re.I) for pattern in args.deny_regex]
    except re.error:
        parser.error('Invalid private name pattern')
    if any(pattern.search(b'') for pattern in denied):
        parser.error('Private name pattern matches empty text')
    dest = args.destination.resolve()
    overrides = ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR', 'GIT_OBJECT_DIRECTORY',
                 'GIT_INDEX_FILE', 'GIT_ALTERNATE_OBJECT_DIRECTORIES')
    if any(key in os.environ for key in overrides):
        raise SystemExit('Unset Git repository overrides before exporting')
    source = Path(os.fsdecode(git(Path.cwd(), 'rev-parse', '--show-toplevel').strip()))
    parent = check_destination(source, dest, args.append)
    original = git(source, 'rev-parse', 'refs/heads/main').strip()
    tree = git(source, 'rev-parse', original + b'^{tree}')
    count = b'1\n'
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / 'stage'
        clean = Path(temp) / 'clean'
        if args.keep_history:
            count = git(source, 'rev-list', '--count', original)
            clone = ('clone', '--quiet', '--single-branch', '--branch', 'main', '--no-tags', '--no-local')
            git(source, *clone, '--bare', source, stage)
            old = rewrite(stage)
            # Transfer reachable objects only. Never deliver pre-rewrite objects or reflogs.
            git(source, *clone, '--config', 'core.logAllRefUpdates=false', '--no-checkout', stage, clean)
            git(clean, 'remote', 'remove', 'origin')
        else:
            old = snapshot(source, clean, original, tree, args.message, dest, parent)
            if parent:
                count = b'%d\n' % (1 + int(git(dest, 'rev-list', '--count', parent)))
        if git(clean, 'for-each-ref', '--format=%(refname)') != b'refs/heads/main\n':
            raise SystemExit('Unexpected refs')
        if git(clean, 'rev-parse', 'main^{tree}') != tree or git(clean, 'rev-list', '--count', 'main') != count:
            raise SystemExit('Tree or count mismatch')
        print('main only; tree equal:', tree.decode().strip(), 'commits:', int(count))
        audit(clean, old, denied)
        git(clean, 'read-tree', '--reset', '-u', 'HEAD')
        if git(clean, 'remote') or git(clean, 'reflog', '--all'):
            raise SystemExit('Unexpected remote or reflog')
        if git(clean, 'fsck', '--unreachable', '--no-reflogs'):
            raise SystemExit('Unexpected unreachable objects')
        if git(source, 'rev-parse', 'refs/heads/main').strip() != original:
            raise SystemExit('main moved; retry')
        if check_destination(source, dest, args.append) != parent:
            raise SystemExit('Public main moved; retry')
        if parent:
            tip = git(clean, 'rev-parse', 'HEAD').strip()
            git(dest, 'fetch', '--quiet', '--no-tags', clean, tip)
            git(dest, 'merge', '--ff-only', '--no-overwrite-ignore', tip)
            if git(dest, 'rev-parse', 'HEAD').strip() != tip or git(dest, 'status', '--porcelain'):
                raise SystemExit('Verify the public checkout before publishing')
        else:
            clean.rename(dest)


if __name__ == '__main__':
    main()
