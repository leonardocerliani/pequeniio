# Pequeñiio (pqnio): Lightweight Interactive NIfTI Viewer


LC 20260907

`pqnio` is a lightweight Python module for quick, interactive 2D slice visualization of NIfTI volumes (`.nii` / `.nii.gz`) directly inside Quarto reports (and maybe Jupyter Notebooks, but I didn't test it). The name was inspired by the need to "quickly peek into a nifti image in a quarto (notebook)".

![](./assets/pqnii.gif)

## Motivation

I generate this - together with Claude - instead of using the wonderful [niivue](https://niivue.com/) because I wanted a simple widget that could be used in [Quarto](https://quarto.org/) `.qmd` notebooks inside [Positron](https://positron.posit.co/) _and_ **generate a self-contained HTML version of the notebook with interactive usable viewers inside it**.

To see the final product, you can render the `runme.qmd` (once everything has been setup - see below) or open the `runme.html` in a browser.

---

## Features

* **Zero Heavy Dependencies**: Renders interactive HTML5 Canvas viewers directly in the notebook output cell.
* **Multi-Volume Support**: Display base structural images, functional/statistical overlays, and parcellation atlases simultaneously.
* **Region Inspection**: Inspect base intensities, overlay values, and region labels mapped automatically from the atlas' `.json` sidecar or `.labels` file.
* **Interactive Navigation**: Click and drag crosshairs, scroll through slices, and toggle between Coronal, Axial, and Sagittal views.
* **Smooth Atlas Borders**: Region outlines are drawn as smooth vector lines on top of the image.
* **Show Menu**: Toggle the crosshair and the atlas borders.
* **Save PNG**: Save the current view as a PNG on the computer running the browser.
* **Safe Validation**: Automatically checks that all volumes have the same shape and voxel size and gracefully handles file errors.

---

## Installation

Read the [Disclaimer](#disclaimer) first.

Install `nibabel`, `numpy` and `ipython` in the environment of your project:

```bash
pip install nibabel numpy ipython
```

Clone this repository and copy the file `pqnio.py` next to your notebook. It is the only file you need:

```bash
git clone https://github.com/leonardocerliani/pequeniio.git
cp pequeniio/pqnio.py /path/to/your/project/
```

Then import the viewer function in Python:

```python
from pqnio import pqnio
```

Installation with `pip install pqnio` is planned, but not available yet.

---

## Examples

### 0. Scrolling through slices
> [!TIP]
> In all the examples, use the mouse wheel or the tracking pad to scroll through slices.

### 1. Basic Single Structural Volume

Pass a single NIfTI file path to quickly inspect a structural scan.

```python
data_folder = 'data'

pqnio(
    image_path=f'{data_folder}/MNI152_T1_2mm_brain.nii.gz',
    width=400,
    height=400
)
```

![Single Volume Preview](./assets/single_volume.png)

---

### 2. Base Image with Overlay

Add a statistical or functional mask overlay on top of your structural base image. You can adjust the opacity and min/max thresholds dynamically in the UI sidebar.

```python
data_folder = 'data'

pqnio(
    image_path=f'{data_folder}/MNI152_T1_2mm_brain.nii.gz',
    overlay_path=f'{data_folder}/HO_cortical_2mm.nii.gz',
    width=400,
    height=400
)
```

![Overlay Preview](./assets/overlay_preview.png)

---

### 3. Full Visualization (Base + Overlay + Atlas)

Load a base anatomical image, an overlay layer, and a parcellation atlas. The viewer automatically renders crisp region outlines and displays mapped label names in the sidebar.

```python
data_folder = 'data'

pqnio(
    image_path=f'{data_folder}/MNI152_T1_2mm_brain.nii.gz',
    overlay_path=f'{data_folder}/HO_cortical_2mm.nii.gz',
    atlas_path=f'{data_folder}/HO_cortical_2mm.nii.gz',
    width=400,
    height=400
)
```

![Full Visualization Preview](./assets/full_atlas_preview.png)

---

### 4. High-Resolution Volumes (e.g., Allen Brain Atlas)

Use the `max_dim` parameter to control downsampling for smoother browser rendering performance when displaying high-resolution datasets.

```python
data_folder = 'data'

pqnio(
    image_path=f'{data_folder}/allen_histology.nii.gz',
    overlay_path=f'{data_folder}/allen_vascular.nii.gz',
    atlas_path=f'{data_folder}/allen_regions.nii.gz',
    max_dim=256
)
```

![Allen Atlas Preview](./assets/allen_atlas_preview.png)

---

## API Reference

`pqnio(image_path, overlay_path=None, atlas_path=None, labels_path=None, width=400, height=400, colormap="red", max_dim=128)`

**Parameters:**

* **`image_path`** *(str or Path)*: Path to the primary background NIfTI image.
* **`overlay_path`** *(str or Path, optional)*: Path to an overlay volume (e.g., statistical map).
* **`atlas_path`** *(str or Path, optional)*: Path to a discrete atlas volume for region boundary outlines.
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

## License

The code is released under the [MIT license](LICENSE). The license does not cover the example volumes in `data/`, which keep their own terms: see the note about the FSL files in the [Disclaimer](#disclaimer).

## Disclaimer
MOST OF THE CODE WAS PRODUCED BY CLAUDE CODE. I USED MY EXPERIENCE IN NEUROIMAGING TO DRIVE IT, BUT IT CAN BREAK. I JUST WANTED A SIMPLE VIEWER TO USE IN QUARTO NOTEBOOKS. USE IT AT YOUR OWN RISK. I DECLINE ANY RESPONSIBILITY FOR WHATEVER YOU MIGHT DO WITH THIS CODE.

The MNI and the atlas come from an [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) installation. You can used them according to their [license](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html).

Also, everything is inside the `pqnio.py` file. I know it's not good practice to write a script with 1100+ lines of code instead of a proper modular architecture, but this way you only need to copy one file to use it.

