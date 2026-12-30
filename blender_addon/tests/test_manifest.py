from pathlib import Path
import tomllib

import fymesher_blender


def test_extension_metadata():
    package = Path(fymesher_blender.__file__).parent
    manifest = tomllib.loads((package / 'blender_manifest.toml').read_text())
    workspace = tomllib.loads((package.parents[1] / 'Cargo.toml').read_text())['workspace']
    info = fymesher_blender.bl_info
    assert manifest['id'] == info['name'] == 'fymesher'
    assert manifest['version'] == '.'.join(map(str, info['version'])) == workspace['package']['version']
    assert manifest['blender_version_min'] == '.'.join(map(str, info['blender'])) == '5.3.0'
    assert manifest['license'] == ['SPDX:GPL-3.0-or-later']
    assert (package / 'LICENSE-GPL').read_bytes() == (package.parents[1] / 'LICENSE-GPL').read_bytes()
