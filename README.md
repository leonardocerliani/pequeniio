# Pequeñiio 🐟 (pqnio): Lightweight Interactive Offline NIfTI Viewer

_**“If a picture is worth a thousand words, a volume is worth a thousand pictures.”**_

_LC 2026-12-30_

<br>

`pqnio` is a lightweight Python module for 
- **quick, interactive 2D slice visualization** of NIfTI volumes inside Jupyter Notebooks and Quarto reports. 

- **_as well as_ in the exported offline HTML version** - so you can send a single file to your colleagues and they can have the same interactive experience in a web browser. 

The name PEQUEÑIIO is an acronym that shows its main features: **P**ortable **E**mbedded **Q**uick **U**tility for **E**xploring **NI**fTI **I**mages **O**ffline

> [!NOTE]
> If you use it and/or like it, consider starring this repo ⭐ to earn my sempiternal gratitude.

I generate this - together with Claude - instead of using the wonderful [niivue](https://niivue.com/) because I wanted a simple widget that could be used in [Quarto](https://quarto.org/) `.qmd` or [Jupyter](https://jupyter.org/) notebooks _and_ generate a self-contained HTML version of the notebook with interactive usable viewers inside it.

## For the impatient

- **download the [example.html](https://github.com/leonardocerliani/pequeniio/blob/main/example.html) on your computer, and double click it to open it in a browser.**

- **or try it in colab &nbsp; [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardocerliani/pequeniio/blob/main/example_colab.ipynb)**

<br>

![Overview: slices, views, min/max controls and region search](./assets/pqnio_overview.gif)

---

## Installation
Read the [Disclaimer](#disclaimer) first.

<details>
<summary open><strong>Try online before installing</strong> 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardocerliani/pequeniio/blob/main/example_colab.ipynb)

</summary>
</details>


<details>
<summary><strong>By cloning this repo as a sample project</strong></summary>

This gives you straightforward access with the images included in this repo

```bash
# Clone the repo
git clone https://github.com/leonardocerliani/pequeniio.git

# Create a python virtual environment and activate it
python3 -m venv .venv
source .venv/bin/activate

# Install the dependencies (add also quarto if you are into that like me ;)
pip install nibabel numpy ipython jupyter

# Open the jupyter notebook and Run > Run All Cells
jupyter notebook example.ipynb
```

</details>

<br>

<details>
<summary><strong>In your own project</strong></summary>

1. Download the file [`pqnio.py`](https://github.com/leonardocerliani/pequeniio/blob/main/pqnio.py) into the folder where your project lives.

2. Activate your python environment (virtual environment, conda _aut similia_) and make sure you have the dependencies in the `requirement.txt` file, or just do `pip install -r requirements.txt`.

3. Launch your jupyter/quarto notebook and import pqnio with the following

```python
from pqnio import pqnio

# then for instance (more examples below)
pqnio("myNifti.nii.gz")
```

</details>

<br>

> [!NOTE]
> Installation with `pip install pqnio` is planned, but not available yet.

---

## Features (besides the obvious ones)

* **Files or Workspace Images**: Pass the path of a NIfTI file, or an image loaded or created with `nibabel` ([example](#5-use-images-in-the-workspace-loaded-with-nibabel)).

* **Region Inspection**: Inspect base intensities, overlay values, and region labels mapped automatically from the atlas' `.json` sidecar or `.labels` file. [Making your own atlas](#6-make-your-own-atlas) is straightforward (especially with the provided [claude skill](https://github.com/leonardocerliani/pequeniio/tree/main/.claude/skills/make-atlas)).

* **Region Search**: Click on the region name in the sidebar to search a region by name or acronym and move the crosshair to it ([example](#region-search)).

* **Min/Max Control**: Set the displayed range of the image and of the overlay by dragging the two handles of the slider, or click on a value to type it exactly ([example](#minmax-controls)).

* **Different Voxel Sizes**: An overlay or atlas with another voxel size (e.g. 4 mm on a 2 mm image) is resampled to the grid of the image ([details](#different-voxel-sizes)).

* **Safe Validation**: Shows an error card for missing files and for volumes that cannot be placed on the image.

* **Zero Heavy Dependencies**: Renders interactive HTML5 Canvas viewers directly in the notebook output cell.
 
---

## Examples

* [0. Scrolling through slices](#0-scrolling-through-slices)
* [1. Basic Single Structural Volume](#1-basic-single-structural-volume)
* [2. Base Image with Overlay](#2-base-image-with-overlay)
  * [Min/max controls](#minmax-controls)
  * [Different voxel sizes](#different-voxel-sizes)
* [3. Full Visualization (Base + Overlay + Atlas)](#3-full-visualization-base--overlay--atlas)
  * [Region search](#region-search)
* [4. High-Resolution Volumes (e.g., Allen Brain Atlas)](#4-high-resolution-volumes-eg-allen-brain-atlas)
* [5. Use images in the workspace, loaded with nibabel](#5-use-images-in-the-workspace-loaded-with-nibabel)
* [6. Make your own atlas](#6-make-your-own-atlas)

### 0. Scrolling through slices
> [!TIP]
> In all the examples, use the mouse wheel or the tracking pad to scroll through slices.

### 1. Basic Single Structural Volume

Pass a single NIfTI file path to quickly inspect a structural scan.

```python
data_folder = 'data'

pqnio(
    image=f'{data_folder}/MNI152_T1_2mm_brain.nii.gz'
)
```

![Single volume](./assets/pqnio_single.gif)

---

### 2. Base Image with Overlay

Add a statistical or functional mask overlay on top of your structural base image. You can adjust the opacity and the min/max values in the sidebar, and the color in the `Color` menu.

```python
data_folder = 'data'

pqnio(
    image=f'{data_folder}/MNI152_T1_2mm_brain.nii.gz',
    overlay=f'{data_folder}/HO_cortical_2mm.nii.gz'
)
```

#### Min/max controls

Drag the two handles to set the min and max of the image and of the overlay, or click on a value, type it and press Enter. Typed values can also be outside of the range of the data.

![Min/max controls](./assets/pqnio_minmax.gif)

#### Different voxel sizes

The overlay and the atlas can have a different voxel size than the image:

```python
data_folder = 'data'

pqnio(
    image=f'{data_folder}/MNI152_T1_2mm_brain.nii.gz',
    overlay=f'{data_folder}/HO_cortical_4mm.nii.gz'
)
```

They are resampled to the grid of the image by nearest neighbour, using the affines, so:

* they must be in the same space as the image, with the same orientation (no relative rotation);
* they must cover at least half of the image, and voxels they do not cover are 0;
* there is no interpolation: coarse volumes look blocky, and finer ones lose detail.

The affines are used only when the shape or the voxel size differs from the image. Otherwise the volumes are overlaid voxel by voxel.

The viewer still opens, but a warning is printed, if:

* the shape and voxel size are the same, but the affines differ;
* a NIfTI file does not store its orientation (`sform_code` and `qform_code` are both 0).

These checks cannot tell whether the images really are in the same space, so look at the result.

---

### 3. Full Visualization (Base + Overlay + Atlas)

Load a base anatomical image, an overlay layer, and a parcellation atlas. The viewer automatically renders crisp region outlines and displays mapped label names in the sidebar.

```python
data_folder = 'data'

pqnio(
    image=f'{data_folder}/MNI152_T1_2mm_brain.nii.gz',
    overlay=f'{data_folder}/HO_cortical_2mm.nii.gz',
    atlas=f'{data_folder}/HO_cortical_2mm.nii.gz',
    colormap='rainbow'
)
```

#### Region search

Click on the region name in the sidebar to open the list of all the regions. Type part of a name or acronym, then click on a region (or press Enter for the first one): the crosshair moves there.

Only the regions present in the displayed volume are listed: very small ones can disappear with downsampling, and a larger `max_dim` brings them back.

![Region search](./assets/pqnio_search.gif)

---

### 4. High-Resolution Volumes (e.g., Allen Brain Atlas)

Use the `max_dim` parameter to control downsampling for smoother browser rendering performance when displaying high-resolution datasets.

```python
data_folder = 'data'

pqnio(
    image=f'{data_folder}/allen_histology.nii.gz',
    overlay=f'{data_folder}/allen_vascular.nii.gz',
    atlas=f'{data_folder}/allen_regions.nii.gz',
    max_dim=256
)
```

![Allen mouse atlas](./assets/pqnio_allen.gif)

---

### 5. use images in the workspace, loaded with nibabel

`image`, `overlay` and `atlas` can also be images loaded or created with `nibabel`. Paths and images can be mixed.

```python
import nibabel as nib
import numpy as np

data_folder = 'data'

brain = nib.load(f'{data_folder}/MNI152_T1_2mm_brain.nii.gz')
regions = nib.load(f'{data_folder}/HO_cortical_2mm.nii.gz')

# Create a new image in the workspace: only the brightest voxels of the brain
data = brain.get_fdata()
bright = nib.Nifti1Image(np.where(data > 7000, data, 0), brain.affine)

pqnio(
    image=brain,
    overlay=bright,
    atlas=regions,
)
```

![Images from the workspace](./assets/pqnio_workspace.gif)

Changes made in place to `img.get_fdata()` of an image loaded from a file are not displayed: create a new image with `nib.Nifti1Image`, as above. An atlas created in the workspace has no file next to which to look for the region names, so pass them with `labels_path`.

---

### 6. Make your own atlas

An atlas is made of two files with the same name, in the same folder:

```
my_atlas.nii.gz    the volume
my_atlas.labels    the region names
```

* **The volume** holds one integer per voxel: the ID of the region the voxel belongs to, and `0` outside of all regions. It must be in the same space as the `image` you display it on; the voxel size [can differ](#different-voxel-sizes).
* **The labels file** is a text file in JSON format, which gives a name, and optionally an acronym, to each ID.

For example, for a volume containing the values `0`, `1` and `2`, `my_atlas.labels` is:

```json
{
  "1": { "name": "Left hippocampus",  "acronym": "lHip" },
  "2": { "name": "Right hippocampus", "acronym": "rHip" }
}
```

The IDs are written in quotes and must match the values in the volume. Then pass the volume as `atlas`; the names are found automatically:

```python
pqnio(image='my_brain.nii.gz', atlas='my_atlas.nii.gz')
```

The same labels can instead go in the JSON sidecar of the volume, `my_atlas.json`, under `attr` → `labels`:

```json
{
  "attr": {
    "labels": {
      "1": { "name": "Left hippocampus",  "acronym": "lHip" },
      "2": { "name": "Right hippocampus", "acronym": "rHip" }
    }
  }
}
```

If both files have labels, those in the sidecar are used.

#### Let Claude make the labels file

If you don't want to write JSON, the `make-atlas` skill lets [Claude](https://claude.com) do it from a table. It also checks that the volume and the table fit together.

**You need two files.**

**1. The atlas volume** (`my_atlas.nii.gz` or `.nii`)

* 3D, one whole number per voxel: the region ID, and `0` outside all regions.
* In the same space as the image you will show it on. The voxel size can differ.
* If you resampled it, use *nearest neighbour*. Other methods average neighbouring IDs and create regions that don't exist.

**2. A table of regions** (`.csv`, for example saved from Excel, or a pandas DataFrame)

| id | name              | acronym |
|----|-------------------|---------|
| 1  | Left hippocampus  | lHip    |
| 2  | Right hippocampus | rHip    |

The same table as a CSV file:

```csv
id,name,acronym
1,Left hippocampus,lHip
2,Right hippocampus,rHip
```

* One row per region. Every ID in the volume needs a row; `0` needs none.
* `id`: a whole number, each used once. `name`: not empty. `acronym`: optional, the column can be left out.
* In Excel: **File → Save As → CSV**.

**Then ask Claude:** "Make an atlas from `my_atlas.nii.gz` and `my_regions.csv`."

**You get** `my_atlas.labels`. Keep it in the same folder as the volume, with the same name, and use `pqnio('my_brain.nii.gz', atlas='my_atlas.nii.gz')`.

**Where to get the skill**

* **claude.ai:** download [make-atlas-skill.zip](make-atlas-skill.zip), add it in the Skills settings, then attach your two files to a chat. The files are uploaded to Anthropic, so don't attach data that you are not allowed to share.
* **Claude Code:** start it in a clone of this repository, where the skill is found automatically, or copy the folder `.claude/skills/make-atlas` into `~/.claude/skills/`.

---

## API Reference

`pqnio(image, overlay=None, atlas=None, labels_path=None, width=400, height=400, colormap="red", max_dim=128)`

**Parameters:**

* **`image`** *(str, Path or nibabel image)*: Primary background NIfTI image.
* **`overlay`** *(str, Path or nibabel image, optional)*: Overlay volume (e.g., statistical map).
* **`atlas`** *(str, Path or nibabel image, optional)*: Discrete atlas volume for region boundary outlines.
* **`labels_path`** *(str or Path, optional)*: Path to a `.labels` JSON file mapping region IDs to names. If omitted, labels are read from `attr["labels"]` in the atlas' `.json` sidecar, then from `<atlas_name>.labels` in the atlas directory.
* **`width`** *(int)*: Canvas width in pixels (default: `400`).
* **`height`** *(int)*: Canvas height in pixels (default: `400`).
* **`colormap`** *(str)*: Default colormap for overlay (`"red"`, `"green"`, `"blue"`, `"hot"`, `"cool"`, `"rainbow"`).
* **`max_dim`** *(int)*: Maximum dimension size along any axis for performance downsampling (default: `128`).

## Tests

The tests use small synthetic volumes and cover the Python side, not the interactive part in the browser. From the repository folder:

```bash
pip install pytest
pytest
```

## Conversion to html
### Quarto notebook
```bash
quarto render example.qmd --to html
```

### Jupyter notebook
```bash
jupyter nbconvert --to html your_notebook.ipynb
```


## License

The code is released under the [MIT license](LICENSE). The license does not cover the example volumes in `data/`, which keep their own terms: see the note about the FSL files in the [Disclaimer](#disclaimer).

## Disclaimer
I USED MY EXPERIENCE IN NEUROIMAGING TO DRIVE CLAUDE TO WRITE THE CODE. USE IT AT YOUR OWN RISK. I DECLINE ANY RESPONSIBILITY FOR WHATEVER YOU MIGHT DO WITH THIS CODE.

The MNI and the atlas come from an [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) installation. You can used them according to their [license](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html).

Also, everything is inside the `pqnio.py` file. I know it's not good practice to write a script with 1300+ lines of code instead of a proper modular architecture, but this way you only need to copy one file to use it.

