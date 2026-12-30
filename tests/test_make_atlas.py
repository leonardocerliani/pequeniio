"""Tests of the script of the make-atlas skill."""

import json
import re
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pqnio import pqnio

REPO = Path(__file__).resolve().parent.parent
SKILL = REPO / ".claude/skills/make-atlas"
if not SKILL.exists():
    pytest.skip("the skill is not part of this copy", allow_module_level=True)
sys.path.insert(0, str(SKILL))
from make_atlas import AtlasError, main, make_atlas  # noqa: E402

TABLE = "id,name,acronym\n1,Left hippocampus,lHip\n2,Right hippocampus,rHip\n"


def save_volume(path, data, zoom=2.0):
    nib.save(nib.Nifti1Image(data, np.diag([zoom, zoom, zoom, 1.0])), path)
    return path


def atlas_data(dtype=np.int16):
    data = np.zeros((6, 7, 8), dtype=dtype)
    data[:3, 2:5, 2:6] = 1
    data[3:, 2:5, 2:6] = 2
    return data


@pytest.fixture
def volume(tmp_path):
    return save_volume(tmp_path / "my_atlas.nii.gz", atlas_data())


def table(tmp_path, text=TABLE, encoding="utf-8"):
    path = tmp_path / "regions.csv"
    path.write_text(text, encoding=encoding)
    return path


def problems(volume, table_path, **kwargs):
    with pytest.raises(AtlasError) as err:
        make_atlas(volume, table_path, **kwargs)
    return str(err.value)


@pytest.mark.parametrize("document", [SKILL / "SKILL.md", REPO / "README.md"], ids=["skill", "readme"])
def test_documented_example_table_works(tmp_path, volume, document):
    example = re.search(r"```csv\n(.*?)```", document.read_text(encoding="utf-8"), re.S).group(1)
    target, count, warnings = make_atlas(volume, table(tmp_path, example))
    assert (target.name, count, warnings) == ("my_atlas.labels", 2, [])
    html = pqnio(volume, atlas=volume).data
    assert "Left hippocampus" in html and "rHip" in html


@pytest.mark.parametrize(
    "text, encoding",
    [
        (TABLE.replace(",", ";"), "utf-8-sig"),
        (TABLE.replace(",", "\t"), "utf-8"),
        ("Index,Region Name,Abbreviation\n1.0,Gyrus é,lHip\n2.0,Right,rHip\n,,\n", "latin-1"),
    ],
    ids=["semicolon", "tab", "latin1_other_headers"],
)
def test_table_formats(tmp_path, volume, text, encoding):
    target, count, _ = make_atlas(volume, table(tmp_path, text, encoding))
    labels = json.loads(target.read_text(encoding="utf-8"))
    assert count == 2 and labels["1"]["acronym"] == "lHip"


def test_unknown_columns_are_chosen_explicitly(tmp_path, volume):
    path = table(tmp_path, "nr,description\n1,a\n2,b\n")
    assert "nr, description" in problems(volume, path)
    _, count, _ = make_atlas(volume, path, id_col="nr", name_col="description")
    assert count == 2


@pytest.mark.parametrize(
    "text, message",
    [
        ("id,name\n1,a\n", "in the volume but not in the table: 2"),
        ("id,name\n1,a\n2,b\n2,c\n", "used more than once"),
        ("id,name\n1,a\n2,\n", "has no name"),
        ("id,name\n1,a\n2.5,b\n", "not a positive whole number"),
    ],
)
def test_wrong_table(tmp_path, volume, text, message):
    assert message in problems(volume, table(tmp_path, text))
    assert not volume.with_name("my_atlas.labels").exists()


def test_table_id_missing_from_volume_only_warns(tmp_path, volume):
    target, _, warnings = make_atlas(volume, table(tmp_path, TABLE + "7,Extra,x\n"))
    assert target.exists()
    assert "not in the volume: 7" in warnings[0]


@pytest.mark.parametrize(
    "data, message",
    [
        (atlas_data(np.float32) * 0.9, "not whole numbers"),
        (-atlas_data(), "negative"),
        (np.zeros((4, 4, 4), dtype=np.int16), "only zeros"),
        (np.stack([atlas_data()] * 2, axis=-1), "single 3D volume"),
    ],
    ids=["fractions", "negative", "empty", "4d"],
)
def test_wrong_volume(tmp_path, data, message):
    path = save_volume(tmp_path / "bad.nii.gz", data)
    assert message in problems(path, table(tmp_path))


def test_image_check(tmp_path, volume):
    finer = save_volume(tmp_path / "finer.nii.gz", np.ones((12, 14, 16), dtype=np.int16), zoom=1.0)
    assert make_atlas(volume, table(tmp_path), image=finer, check_only=True)[2] == []
    larger = save_volume(tmp_path / "larger.nii.gz", np.ones((30, 30, 30), dtype=np.int16))
    assert "less than half" in problems(volume, table(tmp_path), image=larger)
    assert not volume.with_name("my_atlas.labels").exists()


def test_existing_labels_need_overwrite(tmp_path, volume):
    path = table(tmp_path)
    make_atlas(volume, path)
    assert "--overwrite" in problems(volume, path)
    assert make_atlas(volume, path, overwrite=True)[0].exists()


def test_sidecar_keeps_other_keys(tmp_path, volume):
    sidecar = tmp_path / "my_atlas.json"
    sidecar.write_text(json.dumps({"Name": "mine", "attr": {"Field": "Regions"}}))
    make_atlas(volume, table(tmp_path), output_format="sidecar")
    data = json.loads(sidecar.read_text())
    assert data["Name"] == "mine" and data["attr"]["Field"] == "Regions"
    assert data["attr"]["labels"]["2"]["name"] == "Right hippocampus"
    assert "Right hippocampus" in pqnio(volume, atlas=volume).data

    # A .labels file written now would be ignored by pqnio
    assert "already has labels" in make_atlas(volume, table(tmp_path))[2][0]


def test_command_line(tmp_path, volume, capsys):
    assert main([str(volume), str(table(tmp_path, "id,name\n1,a\n"))]) == 1
    assert "ERROR" in capsys.readouterr().out
    assert main([str(volume), str(table(tmp_path))]) == 0
    assert "OK: 2 regions" in capsys.readouterr().out


def test_zip_matches_skill_folder():
    """The zip for claude.ai must be rebuilt when the skill changes."""
    with zipfile.ZipFile(REPO / "make-atlas-skill.zip") as archive:
        zipped = {name: archive.read(name) for name in archive.namelist()}
    assert zipped == {f"make-atlas/{f}": (SKILL / f).read_bytes() for f in ("SKILL.md", "make_atlas.py")}
