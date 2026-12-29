"""Tests on small synthetic volumes. They cover the Python side only, not the JavaScript viewer."""

import base64
import json
import re
import zlib

import nibabel as nib
import numpy as np
import pytest
from IPython.display import HTML

from pqnio import _encode_volume, pqnio

SHAPE = (6, 7, 8)
ERROR_TITLE = "Cannot Load Volumes"


def save_nii(path, data, zoom=2.0):
    """Saves an array as NIfTI with isotropic voxels and returns its path."""
    nib.save(nib.Nifti1Image(data, np.diag([zoom, zoom, zoom, 1.0])), path)
    return path


def decode(b64, dtype):
    """Reverts the zlib + base64 encoding."""
    return np.frombuffer(zlib.decompress(base64.b64decode(b64)), dtype=dtype)


def label_dict(name):
    return {"1": {"name": name, "acronym": "X"}}


@pytest.fixture
def base(tmp_path):
    data = np.random.default_rng(0).random(SHAPE, dtype=np.float32)
    return save_nii(tmp_path / "base.nii.gz", data)


@pytest.fixture
def atlas(tmp_path):
    data = np.zeros(SHAPE, dtype=np.int16)
    data[2:4, 2:5, 2:6] = 1
    return save_nii(tmp_path / "atlas.nii.gz", data)


# --- Encoding ---


@pytest.mark.parametrize(
    "values, dtype",
    [
        ([0, 7, 255], "uint8"),
        ([-5, 0, 300], "int16"),
        ([0, 300, 65535], "uint16"),
        ([-40000, 0, 40000], "float32"),
    ],
)
def test_integer_values_are_lossless(values, dtype):
    # pqnio() loads every volume as float32, also when the file holds integers
    arr = np.array(values, dtype=np.float32).reshape(1, 1, 3)
    b64, vmin, vmax, dtype_str, is_int = _encode_volume(arr)
    assert (dtype_str, is_int) == (dtype, True)
    assert (vmin, vmax) == (min(values), max(values))
    np.testing.assert_array_equal(decode(b64, dtype), values)


def test_float_values_are_approximated_with_256_levels():
    arr = np.linspace(-1.5, 2.5, 60, dtype=np.float32).reshape(3, 4, 5)
    b64, vmin, vmax, dtype_str, is_int = _encode_volume(arr)
    assert (dtype_str, is_int) == ("uint8_norm", False)
    step = (vmax - vmin) / 255
    restored = decode(b64, "uint8") * step + vmin
    np.testing.assert_allclose(restored, arr.ravel(), atol=step * 1.01)


def test_constant_float_volume():
    b64, vmin, vmax, _, _ = _encode_volume(np.full((2, 2, 2), 0.5, dtype=np.float32))
    assert vmin == vmax == 0.5
    assert not decode(b64, "uint8").any()


# --- Labels ---


def test_labels_priority(tmp_path, base, atlas):
    """labels_path wins over the JSON sidecar, which wins over the .labels file."""
    (tmp_path / "atlas.labels").write_text(json.dumps(label_dict("from_labels_file")))
    html = pqnio(base, atlas_path=atlas).data
    assert "from_labels_file" in html

    (tmp_path / "atlas.json").write_text(json.dumps({"attr": {"labels": label_dict("from_sidecar")}}))
    html = pqnio(base, atlas_path=atlas).data
    assert "from_sidecar" in html
    assert "from_labels_file" not in html

    explicit = tmp_path / "other.labels"
    explicit.write_text(json.dumps(label_dict("from_labels_path")))
    html = pqnio(base, atlas_path=atlas, labels_path=explicit).data
    assert "from_labels_path" in html
    assert "from_sidecar" not in html


@pytest.mark.parametrize("filename", ["atlas.labels", "atlas.json"])
def test_malformed_labels_only_warn(tmp_path, base, atlas, capsys, filename):
    (tmp_path / filename).write_text("{not json")
    html = pqnio(base, atlas_path=atlas).data
    assert "Warning" in capsys.readouterr().out
    assert ERROR_TITLE not in html


def test_missing_labels_path_only_warns(tmp_path, base, atlas, capsys):
    html = pqnio(base, atlas_path=atlas, labels_path=tmp_path / "missing.labels").data
    assert "Warning" in capsys.readouterr().out
    assert ERROR_TITLE not in html


# --- Viewer ---


def test_base_only(base):
    out = pqnio(base)
    assert isinstance(out, HTML)
    assert "<canvas" in out.data
    assert ERROR_TITLE not in out.data


def test_base_overlay_and_atlas(base, atlas):
    out = pqnio(str(base), overlay_path=str(atlas), atlas_path=str(atlas))
    assert isinstance(out, HTML)
    assert ERROR_TITLE not in out.data
    encoded = _encode_volume(nib.load(atlas).get_fdata(dtype=np.float32))[0]
    assert out.data.count(encoded) == 2


def test_4d_file_uses_first_volume(tmp_path):
    data = np.random.default_rng(1).integers(0, 200, (*SHAPE, 3)).astype(np.int16)
    html = pqnio(save_nii(tmp_path / "bold.nii.gz", data)).data
    assert _encode_volume(data[..., 0])[0] in html


def test_max_dim_takes_every_nth_voxel(tmp_path):
    data = np.random.default_rng(2).integers(0, 200, (10, 4, 5)).astype(np.int16)
    html = pqnio(save_nii(tmp_path / "big.nii.gz", data), max_dim=5).data
    assert _encode_volume(data[::2])[0] in html


def test_element_ids_are_unique_across_viewers(base):
    first, second = (set(re.findall(r'\bid="([^"]+)"', pqnio(base).data)) for _ in range(2))
    assert first and second
    assert first.isdisjoint(second)


# --- Error card ---


def test_missing_files(tmp_path, base):
    missing = tmp_path / "missing.nii.gz"
    for out in (pqnio(missing), pqnio(base, overlay_path=missing), pqnio(base, atlas_path=missing)):
        assert isinstance(out, HTML)
        assert ERROR_TITLE in out.data
        assert "missing.nii.gz" in out.data


@pytest.mark.parametrize("argument", ["overlay_path", "atlas_path"])
@pytest.mark.parametrize("shape, zoom", [((6, 7, 9), 2.0), (SHAPE, 1.0)], ids=["shape", "voxel_size"])
def test_mismatch(tmp_path, base, argument, shape, zoom):
    other = save_nii(tmp_path / "other.nii.gz", np.ones(shape, dtype=np.int16), zoom=zoom)
    html = pqnio(base, **{argument: other}).data
    assert ERROR_TITLE in html
    assert "Dimension Mismatch" in html
