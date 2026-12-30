import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/release/public_export.py'


def test_public_export(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()

    def git(*args, cwd=source):
        return subprocess.check_output(['git', *args], cwd=cwd).strip()

    def export(dest):
        return subprocess.run([sys.executable, SCRIPT, '--keep-history', '--deny-regex', 'hidden', dest],
                              cwd=source, capture_output=True)

    git('init', '-b', 'main')
    git('config', 'user.name', 'Old Name')
    git('config', 'user.email', 'old@example.org')
    (source / 'data').write_text('hello')
    git('add', 'data')
    git('commit', '-m', 'contact old@example.org')
    git('branch', 'lane')
    git('tag', 'private')
    git('commit', '--allow-empty', '-m', 'again')
    lane = tmp_path / 'lane'
    git('worktree', 'add', str(lane), 'lane')
    link = tmp_path / 'alias'
    link.symlink_to(lane, target_is_directory=True)
    assert export(link / 'nested').returncode != 0
    assert not (lane / 'nested').exists()
    dest = tmp_path / 'public'
    assert export(source / 'nested').returncode != 0
    assert not (source / 'nested').exists()
    result = export(dest)
    assert not result.returncode, result.stderr
    assert git('for-each-ref', '--format=%(refname)', cwd=dest) == b'refs/heads/main'
    assert git('rev-parse', 'main^{tree}', cwd=dest) == git('rev-parse', 'main^{tree}')
    assert git('rev-list', '--count', 'main', cwd=dest) == b'2'
    log = git('log', '--format=%an %ae %cn %ce %B', cwd=dest)
    assert b'old@example.org' not in log and log.count(b'lukas@apothekary.dev') == 5
    assert export(dest).returncode != 0
    (source / 'data').write_text('/' + 'home/private/project')
    git('commit', '-am', 'sensitive')
    git('revert', '--no-edit', 'HEAD')
    blocked = export(tmp_path / 'blocked')
    assert blocked.returncode != 0 and b'private-path' in blocked.stdout
    assert not (tmp_path / 'blocked').exists()
    git('commit', '--allow-empty', '-m', 'machine ' + 'ro' + '02')
    assert b"messages {'host': 1}" in export(tmp_path / 'message').stdout


def test_root_export(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    script = shutil.copy(SCRIPT, tmp_path)
    picture = source / 'docs/m1/image.jpg'
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b'approved')
    digest = hashlib.sha256(picture.read_bytes()).hexdigest()
    (tmp_path / 'cleared_images.txt').write_text(f'{digest}  docs/m1/image.jpg\n')

    def git(*args, cwd=source):
        return subprocess.check_output(['git', *args], cwd=cwd).strip()

    def export(dest, message='First release', *args):
        return subprocess.run([sys.executable, script, dest, '--message', message, *args,
                               '--deny-regex', 'hidden ?project', '--deny-regex', 'secret'],
                              cwd=source, capture_output=True)

    def blocked(reason, message='First release'):
        dest = tmp_path / 'blocked'
        result = export(dest, message)
        assert result.returncode and reason in result.stdout, result
        assert not dest.exists()
        assert b'hidden' not in result.stdout.lower()

    git('init', '-b', 'main')
    git('config', 'user.name', 'Old Name')
    git('config', 'user.email', 'old@example.org')
    data = source / 'data'
    data.write_text('secret')
    git('add', '.')
    git('commit', '-m', 'Hidden Project')
    git('tag', 'private')
    git('branch', 'other')
    data.write_text('clean')
    git('commit', '-am', 'secret')
    git('switch', 'other')
    dest = tmp_path / 'public'
    result = export(dest)
    assert not result.returncode, result.stderr
    assert git('rev-list', '--all', '--count', cwd=dest) == b'1'
    assert git('for-each-ref', '--format=%(refname)', cwd=dest) == b'refs/heads/main'
    assert git('rev-parse', 'HEAD^{tree}', cwd=dest) == git('rev-parse', 'main^{tree}')
    assert (dest / 'data').read_text() == 'clean'
    owner = b'Lukas Langsadl <lukas@apothekary.dev>'
    assert git('log', '--format=%an <%ae>%n%cn <%ce>%n%B', cwd=dest) == b'\n'.join(
        [owner, owner, b'First release'])
    assert not git('fsck', '--unreachable', '--no-reflogs', cwd=dest)
    assert not git('remote', cwd=dest)
    assert not git('reflog', '--all', cwd=dest)
    assert not (dest / '.git/logs').exists()
    git('switch', 'main')
    blocked(b'messages', 'About HIDDEN Project')
    blocked(b'messages', 'a SECRET')
    data.write_text('a HiddenProject')
    git('commit', '-am', 'contents')
    blocked(b'tip private-name')
    data.write_text('clean')
    git('mv', 'data', 'hiddenPROJECT.txt')
    git('commit', '-am', 'path')
    blocked(b'tip private-name')
    git('mv', 'hiddenPROJECT.txt', 'data')
    extra = source / 'new.PNG'
    extra.write_bytes(picture.read_bytes())
    git('add', '.')
    git('commit', '-m', 'copy')
    blocked(b'tip rights-review')
    git('rm', 'new.PNG')
    picture.write_bytes(b'changed')
    git('commit', '-am', 'changed')
    blocked(b'tip rights-review')
    picture.write_bytes(b'approved')
    (source / 'unlisted').write_bytes(b'\xff\xd8\xff\xe0JFIF\0')
    git('add', '.')
    git('commit', '-m', 'extensionless JPEG')
    blocked(b'tip rights-review')

    clone = tmp_path / 'clone'
    git('clone', dest, clone)
    root = git('rev-parse', 'HEAD', cwd=clone)
    assert export(clone, 'Update', '--append').returncode  # wrong public history
    script = Path(script)
    script.write_text(script.read_text().replace('28571e0faee46a2c0b9277f8d08650578d41095e', root.decode()))
    assert b'tip rights-review' in export(clone, 'Update', '--append').stdout
    git('rm', 'unlisted')
    data.write_text('updated')
    git('commit', '-am', 'clean')
    assert b'messages' in export(clone, 'secret', '--append').stdout
    (clone / 'extra').touch()
    assert export(clone, 'Update', '--append').returncode
    (clone / 'extra').unlink()
    (clone / 'data').write_text('local')
    assert export(clone, 'Update', '--append').returncode
    assert (clone / 'data').read_text() == 'local'
    git('restore', 'data', cwd=clone)
    result = export(clone, 'Update', '--append')
    assert not result.returncode, result.stderr
    assert git('rev-parse', 'HEAD^', cwd=clone) == root == git('rev-parse', 'HEAD', cwd=dest)
    assert git('rev-parse', 'HEAD^{tree}', cwd=clone) == git('rev-parse', 'main^{tree}')
    assert git('log', '-1', '--format=%an <%ae>%n%cn <%ce>%n%B', cwd=clone) == b'\n'.join([owner, owner, b'Update'])
    assert not git('status', '--porcelain', cwd=clone)
    assert export(clone, 'Update', '--append').returncode  # unpushed commit
