"""FYM-UX1j: a library reached through a symlink is read by the loader relative to its lexical AND canonical
directory; textures named in it are protected under both. Fake missing Blender only (shutil.which -> None).
pass == rc1 (discovery reached); hit == rc2 'same file as an input'."""
import contextlib, errno, io, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import bake  # noqa: E402

MESH = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl ok\nf 1/1 2/2 3/3\n'


def run(side, line, lib, tex, link="alias.mtl", dirlink=None):
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        out = d / 'Maps'; out.mkdir()
        (out / 'basecolor.png').write_bytes(b'preserve')
        for n in ('sub', 'different'):
            (d / n).mkdir()
        (d / 'different/basecolor.png').write_bytes(b'o'); (d / 'good.png').write_bytes(b'g')
        (d / 'valid.mtl').write_text('newmtl ok\nmap_Kd good.png\n')
        lp = d / lib
        lp.parent.mkdir(exist_ok=True)
        lp.write_text('newmtl extra\nmap_Kd ' + tex + '\n')
        if dirlink:
            (d / dirlink).symlink_to(lp.parent, target_is_directory=True)
        else:
            (d / link).symlink_to(lp)
        x, y = d / 'src.obj', d / 'other.obj'
        x.write_text('mtllib valid.mtl\nmtllib ' + line + '\n' + MESH); y.write_text('mtllib valid.mtl\n' + MESH)
        hi, lo = (x, y) if side == 'high' else (y, x)
        err = io.StringIO()
        with patch.object(bake.shutil, 'which', return_value=None) as wh, contextlib.redirect_stderr(err):
            rc = bake.main(['--high', str(hi), '--low', str(lo), '--out', str(out), '--maps', 'basecolor', '--size', '64'])
        assert (out / 'basecolor.png').read_bytes() == b'preserve'
        if rc == 1 and wh.call_count == 1:
            return 'pass'
        if rc == 2 and not wh.called and 'same file as an input' in err.getvalue():
            return 'hit'
        return f'other rc={rc} {err.getvalue()[-80:]!r}'


C = [
    ("file symlink, lexical-dir texture", 'alias.mtl', 'sub/real.mtl', 'Maps/basecolor.png', {}, 'hit'),
    ("file symlink, canonical-dir texture (../Maps)", 'alias.mtl', 'sub/real.mtl', '../Maps/basecolor.png', {}, 'hit'),
    ("dir symlink lnk/ -> sub/, Maps/ is sub/Maps: unrelated output stays free", 'lnk/real.mtl', 'sub/real.mtl', 'Maps/basecolor.png', {'dirlink': 'lnk'}, 'pass'),
    ("dir symlink lnk/ -> sub/, canonical-dir texture", 'lnk/real.mtl', 'sub/real.mtl', '../Maps/basecolor.png', {'dirlink': 'lnk'}, 'hit'),
    ("file symlink, unrelated texture stays free", 'alias.mtl', 'sub/real.mtl', 'different/basecolor.png', {}, 'pass'),
    ("no symlink, unrelated texture stays free", 'sub/real.mtl', 'sub/real.mtl', 'different/basecolor.png', {'link': 'unused.mtl'}, 'pass'),
]


class T(unittest.TestCase):
    def test_lexical_scan_read_error_refuses(self):
        """FYM-FIX170: a transient read error on the lexical-directory scan (the FIRST read of the library) must
        refuse, not drop the protection and go on to Blender discovery."""
        real_read = Path.read_text
        for side in ('high', 'low'):
            with self.subTest(side=side):
                reads = []

                def flaky(self, *a, **kw):
                    if self.name == 'real.mtl':
                        reads.append(1)
                        if len(reads) == 1:
                            raise OSError(errno.EIO, 'injected')
                    return real_read(self, *a, **kw)

                with patch.object(Path, 'read_text', flaky):
                    got = run(side, 'alias.mtl', 'sub/real.mtl', 'Maps/basecolor.png')
                self.assertTrue(reads, 'fault was never injected')
                self.assertRegex(got, r"^other rc=2 .*cannot read \(OSError\)")

    def test_lexical_symlink_collisions(self):
        for id, line, lib, tex, kw, want in C:
            for side in ('high', 'low'):
                with self.subTest(case=id, side=side):
                    self.assertEqual(run(side, line, lib, tex, **kw), want)


if __name__ == '__main__':
    unittest.main()
