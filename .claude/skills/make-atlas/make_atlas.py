"""Makes the labels of a pqnio atlas from an integer NIfTI volume and a table of regions.

    python make_atlas.py my_atlas.nii.gz my_regions.csv [--image my_brain.nii.gz]

Checks that the two inputs are compatible, then writes `my_atlas.labels` (or, with `--format sidecar`,
`attr["labels"]` in `my_atlas.json`). The volume is never changed. Needs numpy and nibabel.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

# Column headers that are recognised, compared without case, spaces and punctuation
COLUMNS = {
    "id": ("id", "regionid", "labelid", "index", "value"),
    "name": ("name", "regionname", "labelname", "region", "structure"),
    "acronym": ("acronym", "abbreviation", "abbrev", "abbr", "shortname"),
}


class AtlasError(Exception):
    """One or more problems that stop the atlas from being made."""

    def __init__(self, *problems):
        super().__init__("\n".join(problems))
        self.problems = list(problems)


def _some(values, limit=10):
    """Lists the first values, for a message."""
    values = [str(v) for v in values]
    return ", ".join(values[:limit]) + (f", ... ({len(values)} in total)" if len(values) > limit else "")


def _stem(path):
    """File name without `.nii` or `.nii.gz`."""
    for suffix in (".nii.gz", ".nii"):
        if path.name.endswith(suffix):
            return path.name[: -len(suffix)]
    raise AtlasError(f"The volume must be a .nii or .nii.gz file, not {path.name}.")


def _load(path):
    """Loads a NIfTI file in canonical orientation, as pqnio does."""
    if not path.exists():
        raise AtlasError(f"File not found: {path}")
    try:
        return nib.as_closest_canonical(nib.load(path))
    except Exception as err:  # nibabel raises many different types
        raise AtlasError(f"Cannot read {path.name} as a NIfTI file: {err}") from err


def volume_ids(img):
    """Returns the region IDs in the volume (without 0), after checking that it can be an atlas."""
    if img.ndim < 3 or int(np.prod(img.shape[3:])) > 1:
        raise AtlasError(f"The atlas must be a single 3D volume, but its shape is {img.shape}.")

    # float32 and an exact comparison: this is what pqnio does with the values
    values = np.unique(np.asarray(img.get_fdata(caching="unchanged", dtype=np.float32)))
    fractions = values[~np.isfinite(values) | (values != np.floor(values))]
    if fractions.size:
        raise AtlasError(
            f"The volume has values that are not whole numbers, such as {_some(fractions[:3])}. An atlas needs one "
            "region ID per voxel. If it was resampled, resample the original again with nearest neighbour."
        )
    if values.min() < 0:
        raise AtlasError(f"The volume has negative values (down to {int(values.min())}). Region IDs must be positive.")
    ids = [int(v) for v in values if v != 0]
    if not ids:
        raise AtlasError("The volume contains only zeros: there are no regions.")
    return ids


def read_table(path, id_col=None, name_col=None, acronym_col=None):
    """Reads the table of regions. Returns `({id: {"name", "acronym"}}, warnings)`."""
    if not path.exists():
        raise AtlasError(f"File not found: {path}")
    if path.suffix.lower() in (".xlsx", ".xls", ".ods"):
        raise AtlasError(f"{path.name} is a spreadsheet file. Save it as CSV first (File > Save As > CSV).")

    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")  # CSV saved by older versions of Excel
    lines = text.splitlines()
    if not lines:
        raise AtlasError(f"{path.name} is empty.")
    delimiter = max((",", ";", "\t"), key=lines[0].count)  # European Excel writes ";"
    header, *rows = list(csv.reader(lines, delimiter=delimiter))
    header = [h.strip() for h in header]

    chosen = {}
    for role, explicit in (("id", id_col), ("name", name_col), ("acronym", acronym_col)):
        if explicit is not None:
            matches = [i for i, h in enumerate(header) if h == explicit]
        else:
            matches = [i for i, h in enumerate(header) if "".join(filter(str.isalnum, h.lower())) in COLUMNS[role]]
        if len(matches) == 1:
            chosen[role] = matches[0]
        elif role != "acronym" or explicit is not None or matches:
            raise AtlasError(
                f"Cannot tell which column holds the {role}. The columns are: {_some(header, 30)}. "
                f"Choose it with --{role}-col."
            )

    labels, problems, warnings = {}, [], []
    for line, row in enumerate(rows, start=2):
        if not any(cell.strip() for cell in row):
            continue
        cell = {role: row[i].strip() if i < len(row) else "" for role, i in chosen.items()}
        try:
            number = float(cell["id"])
            region = int(number)
            if region != number or region < 0:
                raise ValueError
        except (ValueError, OverflowError):
            problems.append(f"Line {line} of the table: the ID '{cell['id']}' is not a positive whole number.")
            continue
        if region in labels:
            problems.append(f"Line {line} of the table: the ID {region} is used more than once.")
        elif not cell["name"]:
            problems.append(f"Line {line} of the table: the ID {region} has no name.")
        labels[region] = {"name": cell["name"]}
        if cell.get("acronym"):
            labels[region]["acronym"] = cell["acronym"]

    if problems:
        raise AtlasError(*problems)
    if "acronym" not in chosen:
        unused = [h for i, h in enumerate(header) if i not in chosen.values()]
        if unused:
            warnings.append(f"No acronym column was recognised. Columns not used: {_some(unused)}.")
    return labels, warnings


def check_image(atlas, image):
    """Checks that the atlas can be placed on the image, with the rules of pqnio. Returns warnings."""
    same_grid = atlas.shape[:3] == image.shape[:3] and np.array_equal(
        np.round(atlas.header.get_zooms()[:3], 4), np.round(image.header.get_zooms()[:3], 4)
    )
    if same_grid:  # pqnio overlays voxel by voxel
        if np.allclose(atlas.affine, image.affine, rtol=0, atol=1e-3):
            return []
        return ["The atlas and the image have the same shape and voxel size but different affines: check the alignment."]

    to_atlas = np.linalg.solve(atlas.affine, image.affine)
    scale, shift = np.diag(to_atlas)[:3], to_atlas[:3, 3]
    drift = np.abs(to_atlas[:3, :3] - np.diag(scale)) @ (np.array(image.shape[:3]) - 1)
    if drift.max() > 0.1:
        raise AtlasError("The voxel axes of the atlas are rotated relative to those of the image. Reslice it first.")
    covered = 1.0
    for n_image, n_atlas, step, offset in zip(image.shape[:3], atlas.shape[:3], scale, shift):
        index = np.floor(step * np.arange(n_image) + offset + 0.5 + 1e-3)
        covered *= np.mean((index >= 0) & (index < n_atlas))
    if covered < 0.5:
        raise AtlasError("The atlas covers less than half of the image. Are the two in the same space?")
    return []


def _read_sidecar(path):
    """Content of the json sidecar, `{}` if there is none."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("attr", {}), dict):
            raise ValueError("unexpected structure")
    except (ValueError, UnicodeDecodeError) as err:
        raise AtlasError(f"{path.name} exists but cannot be read ({err}). It is left as it is.") from err
    return data


def make_atlas(
    volume, table, image=None, output_format="labels", overwrite=False, check_only=False,
    id_col=None, name_col=None, acronym_col=None,
):
    """Checks the inputs and writes the labels. Returns `(written_path or None, number_of_regions, warnings)`.

    Raises `AtlasError` with all the problems found.
    """
    volume = Path(volume)
    stem = _stem(volume)
    atlas = _load(volume)

    # Report the problems of the volume and of the table together
    problems, ids, labels, warnings = [], None, None, []
    try:
        ids = volume_ids(atlas)
    except AtlasError as err:
        problems += err.problems
    try:
        labels, warnings = read_table(Path(table), id_col, name_col, acronym_col)
    except AtlasError as err:
        problems += err.problems

    if ids is not None and labels is not None:
        unnamed = [i for i in ids if i not in labels]
        if unnamed:
            problems.append(f"These IDs are in the volume but not in the table: {_some(unnamed)}.")
        absent = sorted(set(labels) - set(ids) - {0})
        if absent:
            warnings.append(f"These IDs are in the table but not in the volume: {_some(absent)}.")
    if image is not None:
        try:
            warnings += check_image(atlas, _load(Path(image)))
        except AtlasError as err:
            problems += err.problems
    if problems:
        raise AtlasError(*problems)

    sidecar_path = volume.with_name(stem + ".json")
    if output_format == "sidecar":
        target = sidecar_path
        sidecar = _read_sidecar(sidecar_path)
        exists = "labels" in sidecar.get("attr", {})
    else:
        target = volume.with_name(stem + ".labels")
        exists = target.exists()
        try:
            if "labels" in _read_sidecar(sidecar_path).get("attr", {}):
                warnings.append(f"{sidecar_path.name} already has labels, and pqnio uses those instead of {target.name}.")
        except AtlasError:
            pass  # pqnio ignores a sidecar that it cannot read

    if check_only:
        return None, len(set(labels) - {0}), warnings
    if exists and not overwrite:
        raise AtlasError(f"{target.name} already has labels. Use --overwrite to replace them.")

    ordered = {str(i): labels[i] for i in sorted(labels)}
    if output_format == "sidecar":
        sidecar.setdefault("attr", {})["labels"] = ordered
        text = json.dumps(sidecar, indent=2, ensure_ascii=False)
    else:
        lines = [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in ordered.items()]
        text = "{\n" + ",\n".join(lines) + "\n}"
    target.write_text(text + "\n", encoding="utf-8")
    return target, len(set(labels) - {0}), warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make the labels of a pqnio atlas.")
    parser.add_argument("volume", help="integer NIfTI volume (.nii or .nii.gz)")
    parser.add_argument("table", help="CSV table with the ID, name and (optionally) acronym of each region")
    parser.add_argument("--image", help="image the atlas will be shown on, to check that they match")
    parser.add_argument("--format", choices=("labels", "sidecar"), default="labels", dest="output_format")
    parser.add_argument("--id-col")
    parser.add_argument("--name-col")
    parser.add_argument("--acronym-col")
    parser.add_argument("--overwrite", action="store_true", help="replace existing labels")
    parser.add_argument("--check-only", action="store_true", help="check the inputs, write nothing")
    args = parser.parse_args(argv)

    try:
        target, count, warnings = make_atlas(**vars(args))
    except AtlasError as err:
        for problem in err.problems:
            print(f"ERROR: {problem}")
        return 1
    for warning in warnings:
        print(f"WARNING: {warning}")
    print(f"OK: {count} regions in the table." + (f" Written: {target}" if target else " Nothing written."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
