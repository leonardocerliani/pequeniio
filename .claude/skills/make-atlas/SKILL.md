---
name: make-atlas
description: Make an atlas for the pqnio NIfTI viewer from an integer volume (.nii / .nii.gz) and a table of region IDs, names and acronyms (CSV or pandas DataFrame). Checks that the two are compatible and writes the .labels file or the JSON sidecar. Use when the user wants to create, label or check an atlas or parcellation.
---

# Make an atlas for pqnio

The users may not be technical. Use plain words, and don't assume that they know what JSON or an affine is.

## Valid inputs

Show this when the user asks how to use the skill, has not given both inputs, or gives one that fails a
check (then also say what to fix).

**You need two files.**

**1. The atlas volume** (`my_atlas.nii.gz` or `.nii`)

- 3D, one whole number per voxel: the region ID, and `0` outside all regions.
- In the same space as the image you will show it on. The voxel size can differ.
- If you resampled it, use *nearest neighbour*. Other methods average neighbouring IDs and create regions
  that don't exist.

**2. A table of regions** (`.csv`, for example saved from Excel, or a pandas DataFrame)

| id | name              | acronym |
|----|-------------------|---------|
| 1  | Left hippocampus  | lHip    |
| 2  | Right hippocampus | rHip    |

```csv
id,name,acronym
1,Left hippocampus,lHip
2,Right hippocampus,rHip
```

- One row per region. Every ID in the volume needs a row; `0` needs none.
- `id`: a whole number, each used once. `name`: not empty. `acronym`: optional, the column can be left out.
- In Excel: **File → Save As → CSV**.

**Then ask:** "Make an atlas from `my_atlas.nii.gz` and `my_regions.csv`."

## Making the atlas

Run the script in this skill's folder. It does all the checks: don't write the labels by hand.

```bash
python <this folder>/make_atlas.py my_atlas.nii.gz my_regions.csv
```

- `--image my_brain.nii.gz`: if the user has the image the atlas will be shown on, pass it to check the match.
- `--format sidecar`: writes the names into `my_atlas.json` instead of `my_atlas.labels`. Use it only if
  the user asks for it, or already keeps information about the volume in that file.
- `--id-col`, `--name-col`, `--acronym-col`: when the script cannot tell which column is which. Look at the
  header and a few rows, and ask the user if it is not obvious.
- `--check-only`: checks without writing.
- `--overwrite`: replaces existing labels. Ask the user first.

It needs `numpy` and `nibabel`. If they are missing, ask before installing them.

**Other table formats:** save a pandas DataFrame with `df.to_csv("my_regions.csv", index=False)` (use
`df.reset_index()` first if the IDs are in the index). For an Excel file, ask the user to save it as CSV.

## When a check fails

Explain the problem and what to do about it. Never change the volume or the table to make a check pass
(for example by rounding values or inventing names) without the user's agreement, and write any corrected
copy to a new file. Rounding an interpolated atlas does not repair it: the IDs stay wrong.

Pass on the warnings too. IDs that are in the table but not in the volume are often fine, but can mean
that small regions were lost in resampling, or that the table belongs to another atlas.

## Afterwards

- Tell the user which file was written, and that it must stay in the same folder as the volume, with the
  same name.
- If the files were uploaded to you, give the labels file back for download.
- Show how to view it:

```python
from pqnio import pqnio

pqnio('my_brain.nii.gz', atlas='my_atlas.nii.gz')
```

If `pqnio.py` is available, check that this call returns a viewer, not the "Cannot Load Volumes" card.
Don't print the HTML that it returns: it contains the image data.
