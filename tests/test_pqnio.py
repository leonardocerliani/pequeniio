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
    html = pqnio(base, atlas=atlas).data
    assert "from_labels_file" in html

    (tmp_path / "atlas.json").write_text(json.dumps({"attr": {"labels": label_dict("from_sidecar")}}))
    html = pqnio(base, atlas=atlas).data
    assert "from_sidecar" in html
    assert "from_labels_file" not in html

    explicit = tmp_path / "other.labels"
    explicit.write_text(json.dumps(label_dict("from_labels_path")))
    html = pqnio(base, atlas=atlas, labels_path=explicit).data
    assert "from_labels_path" in html
    assert "from_sidecar" not in html


@pytest.mark.parametrize("filename", ["atlas.labels", "atlas.json"])
def test_malformed_labels_only_warn(tmp_path, base, atlas, capsys, filename):
    (tmp_path / filename).write_text("{not json")
    html = pqnio(base, atlas=atlas).data
    assert "Warning" in capsys.readouterr().out
    assert ERROR_TITLE not in html


def test_missing_labels_path_only_warns(tmp_path, base, atlas, capsys):
    html = pqnio(base, atlas=atlas, labels_path=tmp_path / "missing.labels").data
    assert "Warning" in capsys.readouterr().out
    assert ERROR_TITLE not in html


# --- Viewer ---


def test_base_only(base):
    out = pqnio(base)
    assert isinstance(out, HTML)
    assert "<canvas" in out.data
    assert ERROR_TITLE not in out.data


def test_base_overlay_and_atlas(base, atlas):
    out = pqnio(str(base), overlay=str(atlas), atlas=str(atlas))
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


def test_min_max_control_for_image_and_overlay(base, atlas):
    control = '<div class="nv-range"'
    assert pqnio(base).data.count(control) == 2   # the overlay control exists, but it is hidden
    assert pqnio(base, overlay=atlas).data.count(control) == 2


@pytest.mark.parametrize("colormap, highlighted", [("red", "red"), ("Rainbow", "rainbow"), ("unknown", "red")])
def test_color_menu_highlights_starting_colormap(base, atlas, colormap, highlighted):
    html = pqnio(base, overlay=atlas, colormap=colormap).data
    assert re.findall(r'nv-menu-item active" data-cmap="(\w+)"', html) == [highlighted]


def test_region_search_only_with_labels(tmp_path, base, atlas):
    panel = '<div class="nv-region-panel"'
    assert panel not in pqnio(base).data
    assert panel not in pqnio(base, atlas=atlas).data
    (tmp_path / "atlas.labels").write_text(json.dumps(label_dict("my_region")))
    assert panel in pqnio(base, atlas=atlas).data


def test_element_ids_are_unique_across_viewers(tmp_path, base, atlas):
    (tmp_path / "atlas.labels").write_text(json.dumps(label_dict("my_region")))
    first, second = (
        set(re.findall(r'\bid="([^"]+)"', pqnio(base, overlay=atlas, atlas=atlas).data)) for _ in range(2)
    )
    assert first and second
    assert first.isdisjoint(second)


# --- nibabel images ---


def without_uid(html):
    """Replaces the random id of the viewer, to compare the HTML of two calls."""
    uid = re.search(r'id="cv_(\w+)"', html).group(1)
    return html.replace(uid, "UID")


def test_loaded_images_give_same_result_as_paths(tmp_path, base, atlas):
    (tmp_path / "atlas.labels").write_text(json.dumps(label_dict("from_labels_file")))
    from_paths = pqnio(base, overlay=atlas, atlas=atlas).data
    from_images = pqnio(nib.load(base), overlay=nib.load(atlas), atlas=nib.load(atlas)).data
    assert "from_labels_file" in from_images
    assert without_uid(from_images) == without_uid(from_paths)


def test_path_and_created_image_can_be_mixed(tmp_path, base):
    data = np.arange(np.prod(SHAPE), dtype=np.int16).reshape(SHAPE)
    created = nib.Nifti1Image(data, nib.load(base).affine)
    labels = tmp_path / "my.labels"
    labels.write_text(json.dumps(label_dict("my_region")))
    html = pqnio(base, overlay=created, atlas=created, labels_path=labels).data
    assert html.count(_encode_volume(data)[0]) == 2
    assert 'title="overlay"' in html and 'title="atlas"' in html
    assert "my_region" in html


def test_created_image_is_reoriented():
    data = np.arange(np.prod(SHAPE), dtype=np.int16).reshape(SHAPE)
    html = pqnio(nib.Nifti1Image(data, np.diag([-2.0, 2.0, 2.0, 1.0]))).data
    assert _encode_volume(data[::-1])[0] in html


def test_user_image_is_not_modified(base):
    img = nib.load(base)
    pqnio(img)
    assert not img.in_memory

    data = np.full(SHAPE, np.nan, dtype=np.float32)
    pqnio(nib.Nifti1Image(data, np.eye(4)))
    assert np.isnan(data).all()


def test_nan_and_inf_become_zero():
    data = np.ones(SHAPE, dtype=np.float32) * 3
    data[0, 0, 0], data[0, 0, 1], data[0, 0, 2] = np.nan, np.inf, -np.inf
    html = pqnio(nib.Nifti1Image(data, np.eye(4))).data
    expected = np.full(SHAPE, 3, dtype=np.uint8)
    expected[0, 0, :3] = 0
    assert _encode_volume(expected)[0] in html


# --- Different voxel size ---


def grid(zoom, origin=(0.0, 0.0, 0.0)):
    """Affine of an isotropic grid with the first voxel at `origin`."""
    affine = np.diag([zoom, zoom, zoom, 1.0])
    affine[:3, 3] = origin
    return affine


def numbered(shape):
    """A volume with a different value in every voxel."""
    return np.arange(1, np.prod(shape) + 1, dtype=np.int16).reshape(shape)


@pytest.mark.parametrize("argument", ["overlay", "atlas"])
def test_coarser_volume_is_resampled(argument):
    data = numbered((3, 4, 4))
    base = nib.Nifti1Image(numbered(SHAPE), grid(2.0))
    html = pqnio(base, **{argument: nib.Nifti1Image(data, grid(4.0))}).data
    # Halfway voxels go to the next one; the last one along y is outside of the coarse grid
    expected = data[np.ix_([0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 3, 3], [0, 1, 1, 2, 2, 3, 3])]
    expected = np.pad(expected, [(0, 1), (0, 0), (0, 1)])
    assert ERROR_TITLE not in html
    assert expected.shape == SHAPE
    assert _encode_volume(expected)[0] in html


def test_finer_volume_is_resampled():
    data = numbered((12, 14, 16))
    base = nib.Nifti1Image(numbered(SHAPE), grid(2.0))
    html = pqnio(base, overlay=nib.Nifti1Image(data, grid(1.0))).data
    assert _encode_volume(data[::2, ::2, ::2])[0] in html


def test_resampling_follows_the_affine_not_the_array():
    """The overlay starts one base voxel further, and is stored right to left."""
    data = numbered((5, 7, 8))
    base = nib.Nifti1Image(numbered(SHAPE), grid(2.0))
    flipped = np.diag([-2.0, 2.0, 2.0, 1.0])
    flipped[0, 3] = 10.0
    html = pqnio(base, overlay=nib.Nifti1Image(data, flipped)).data
    expected = np.zeros(SHAPE, dtype=np.int16)
    expected[1:] = data[::-1]
    assert _encode_volume(expected)[0] in html


def test_rotated_grid_is_refused():
    angle = np.deg2rad(10)
    rotated = grid(4.0)
    rotated[:2, :2] = 4.0 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    base = nib.Nifti1Image(numbered(SHAPE), grid(2.0))
    html = pqnio(base, overlay=nib.Nifti1Image(numbered((3, 4, 4)), rotated)).data
    assert ERROR_TITLE in html
    assert "not aligned" in html


# --- Warnings ---


@pytest.mark.parametrize("argument", ["overlay", "atlas"])
def test_different_affines_on_same_grid_only_warn(capsys, argument):
    base = nib.Nifti1Image(numbered(SHAPE), grid(2.0))
    pqnio(base, **{argument: nib.Nifti1Image(numbered(SHAPE), grid(2.0, origin=(0.0001, 0.0, 0.0)))})
    assert "Warning" not in capsys.readouterr().out

    data = numbered(SHAPE)[::-1]
    html = pqnio(base, **{argument: nib.Nifti1Image(data, grid(2.0, origin=(4.0, 0.0, 0.0)))}).data
    assert "different affines" in capsys.readouterr().out
    assert ERROR_TITLE not in html
    assert _encode_volume(data)[0] in html   # still overlaid voxel by voxel


def test_missing_orientation_only_warns(tmp_path, capsys):
    img = nib.Nifti1Image(numbered(SHAPE), grid(2.0))
    img.set_sform(None, code=0)
    img.set_qform(None, code=0)
    nib.save(img, tmp_path / "no_orientation.nii.gz")
    html = pqnio(tmp_path / "no_orientation.nii.gz").data
    assert "does not store its orientation" in capsys.readouterr().out
    assert ERROR_TITLE not in html


# --- Error card ---


def test_missing_files(tmp_path, base):
    missing = tmp_path / "missing.nii.gz"
    for out in (pqnio(missing), pqnio(base, overlay=missing), pqnio(base, atlas=missing)):
        assert isinstance(out, HTML)
        assert ERROR_TITLE in out.data
        assert "missing.nii.gz" in out.data


@pytest.mark.parametrize("argument", ["overlay", "atlas"])
@pytest.mark.parametrize("shape, zoom", [((6, 7, 2), 2.0), (SHAPE, 0.5)], ids=["shape", "voxel_size"])
def test_mismatch(tmp_path, base, argument, shape, zoom):
    """Volumes that cover less than half of the base image are refused."""
    other = save_nii(tmp_path / "other.nii.gz", np.ones(shape, dtype=np.int16), zoom=zoom)
    html = pqnio(base, **{argument: other}).data
    assert ERROR_TITLE in html
    assert "Dimension Mismatch" in html


def test_numpy_array_is_refused(base):
    for out in (pqnio(np.ones(SHAPE)), pqnio(base, overlay=np.ones(SHAPE))):
        assert ERROR_TITLE in out.data
        assert "ndarray" in out.data
