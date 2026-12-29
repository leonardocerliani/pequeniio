# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# pequeniio

`pqnio` is a small interactive viewer for NIfTI volumes (`.nii` / `.nii.gz`), used inside Quarto notebooks. The whole tool is one Python file, `pqnio.py`:

```python
from pqnio import pqnio

pqnio("data/MNI152_T1_2mm_brain.nii.gz")
```

## Aims
- Have a quick look at a NIfTI image from a `.qmd` notebook in Positron.
- Keep the viewer interactive in the rendered HTML report: everything it needs (image data, CSS, JavaScript) is embedded, with no server, CDN or external file.
- Stay a **standalone single file** that can be copied next to any notebook and imported.
- Stay simple. For a full-featured viewer there is [niivue](https://niivue.com/).

## Layout
- `pqnio.py`: the tool
- `tests/test_pqnio.py`: pytest suite on small synthetic volumes (Python side only, not the JavaScript)
- `pyproject.toml`: package metadata, dependencies and pytest settings; only `pqnio.py` goes into the package
- `LICENSE`: MIT, for the code only (not `data/`)
- `README.md`: user documentation
- `runme.qmd`: runnable version of the README examples; `runme.html` is its rendered output (about 9 MB)
- `data/`: example volumes (MNI and Harvard-Oxford from FSL, Allen mouse atlas) with their label files
- `assets/`: images used by the README
- `requirements.txt`: pinned environment (Python 3.10)

## How it works
`pqnio()` returns an `IPython.display.HTML` object. Steps, in order:

1. **Load** the base image, and optionally an overlay and an atlas. Each is reoriented with `nib.as_closest_canonical`; for 4D files only the first volume is used.
2. **Check** that overlay and atlas have the same shape and voxel size as the base image. The affine is not compared. A mismatch or a missing file returns a red error card (HTML) instead of raising.
3. **Read the atlas labels**, first match wins: `labels_path`, then `attr["labels"]` in the JSON sidecar of the atlas, then `<atlas name>.labels`. All use the format `{"id": {"name": ..., "acronym": ...}}`; the acronym is optional.
4. **Downsample** by taking every n-th voxel, so that no dimension exceeds `max_dim`. There is no interpolation, so atlas labels stay valid.
5. **Encode** each volume (`_encode_volume`): integer data is lossless in the smallest suitable type, other data is rescaled to uint8. Then zlib and base64.
6. **Render**: one large f-string holds the HTML, CSS and JavaScript. The browser decompresses the volumes with `DecompressionStream` and draws slices on a canvas.

In the JavaScript, `drawSlice()` redraws everything after each interaction and `updateInfo()` fills the sidebar.

## Done so far
The initial version has:
- coronal, axial and sagittal views; click or drag to move the crosshair, wheel to change slice
- overlay with opacity, min/max thresholds and six colormaps
- atlas borders, and region name in the sidebar
- `Show` menu to toggle crosshair and atlas borders
- `Save PNG` of the current view

Design choices to keep in mind:
- **Atlas borders are vector lines**, not blended into the pixels, so they stay thin at any zoom. `buildBorderChains` traces the edges between labels, `smoothPoints` smooths them, `addChainPath` draws them as quadratic curves. They are computed in the browser, once per slice (only the last slice is cached), so they add no data to the HTML.
- If smoothing fails or a slice has too many edges, `drawAtlasBorders` draws plain voxel edges. The viewer must never break because of the borders.
- **Save PNG** runs in the browser, so the file lands on the user's computer even with a remote kernel. It tries the save dialog first, then a normal download.

## Known limitations
- The voxel indices in the sidebar refer to the reoriented, downsampled volume, not to the file on disk.
- `colormap=` sets the overlay color, but the `Color` menu always highlights Red at the start.
- File names and label names go into the HTML without escaping.
- Non-integer data has only 256 levels, so the displayed intensities are approximate.
- `Save PNG` has not been tested in notebook webviews, and the viewer has not been tested in Jupyter.
- The JavaScript side has no automated tests.

## Future plans
Proposed, not decided. Ask before starting any of them.
- Publish on PyPI, so that `pip install pqnio` works. The package already builds with `uv build`. The README image links must become absolute first. Until then, users clone the repo and copy `pqnio.py`.
- Show voxel indices (and possibly mm coordinates) of the original file.
- Fix the `Color` menu highlight and escape names in the HTML.
- Test in Jupyter and in the Positron viewer.

## Coding style
- Keep everything in `pqnio.py`, with no imports from other local files.
- Dependencies are numpy, nibabel and IPython only. Ask before adding one. No JavaScript libraries.
- Inside the f-string, literal braces are doubled (`{{ }}`) and JavaScript template literals are written `${{name}}`.
- Every element id contains the per-call `uid`, so that several viewers work on the same page. Do the same for new elements.
- Private helpers start with `_` and have a short docstring. The `pqnio()` docstring is in Markdown.
- Prefer small, readable changes. Don't reformat code you aren't otherwise changing.
- When parameters or features change, update the docstring, `README.md` and `runme.qmd` together.

## Working in this repo
- Use the virtual environment: `source .venv/bin/activate`. Don't install packages without asking.
- Run the tests with `pytest` from the repo root after changing `pqnio.py`.
- Don't open `.nii.gz` files or `runme.html` with the file-reading tool, and don't print the HTML returned by `pqnio()`: it contains the encoded volumes. Inspect volumes with nibabel and print only shapes, types and summary statistics.
- Don't modify `data/`.
- The user renders `runme.qmd`. Don't run `quarto render` unless asked.
- Commit or push only when asked.
