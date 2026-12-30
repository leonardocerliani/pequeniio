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
- `versions/`: last working versions of `pqnio.py`, kept by the user (`pqnio_0.1.py`, `pqnio_0.2.py`, `pqnio_0.3.py`, `pqnio_0.4.1.py`, ...). Don't modify them.
- `example_colab.ipynb`: demo behind the "Open in Colab" button of the README; it clones `main` from GitHub, so it shows what is pushed
- `.claude/skills/make-atlas/`: skill that makes atlas labels from a volume and a CSV (`make_atlas.py`, standalone; its checks mirror `_resample_to_base`), with tests in `tests/test_make_atlas.py`. `make-atlas-skill.zip` is the same folder for claude.ai: rebuild it after changing the skill (a test compares them)
- `LICENSE`: MIT, for the code only (not `data/`)
- `README.md`: user documentation
- `example.qmd`: runnable version of the README examples; `example.html` is its rendered output (about 9 MB)
- `data/`: example volumes (MNI and Harvard-Oxford from FSL, Allen mouse atlas) with their label files
- `assets/`: animated GIFs of the README (no still images: the viewer is interactive), all made by `assets/make_gifs.py` (needs playwright, Chrome and ffmpeg; the command is at the top of the file). The examples are recorded from the code in the README. Regenerate them when the interface changes.
- `requirements.txt`: minimal dependencies to use `pqnio.py` and export notebooks to HTML; `dev_requirements.txt`: pinned development environment (Python 3.10)

## How it works
`pqnio()` returns an `IPython.display.HTML` object. Steps, in order:

1. **Load** the base image, and optionally an overlay and an atlas (`_load_volume`). Each can be a path or a nibabel image. It is reoriented with `nib.as_closest_canonical`; for 4D files only the first volume is used; NaN and infinite values become 0.
2. **Match the grid**: if overlay or atlas differ from the base image in shape or voxel size, `_resample_to_base` puts them on its grid (nearest neighbour, from the affines). With the same shape and voxel size they are overlaid voxel by voxel, with a printed warning if the affines differ (`_warn_if_affines_differ`). `_load_volume` warns if a NIfTI header has no orientation. Grids that are rotated or cover less than half of the base image, or a missing file, return a red error card (HTML) instead of raising.
3. **Read the atlas labels**, first match wins: `labels_path`, then `attr["labels"]` in the JSON sidecar of the atlas, then `<atlas name>.labels`. All use the format `{"id": {"name": ..., "acronym": ...}}`; the acronym is optional.
4. **Downsample** by taking every n-th voxel, so that no dimension exceeds `max_dim`. There is no interpolation, so atlas labels stay valid.
5. **Encode** each volume (`_encode_volume`): integer data is lossless in the smallest suitable type, other data is rescaled to uint8. Then zlib and base64.
6. **Render**: one large f-string holds the HTML, CSS and JavaScript. The browser decompresses the volumes with `DecompressionStream` and draws slices on a canvas.

In the JavaScript, `drawSlice()` redraws everything after each interaction and `updateInfo()` fills the sidebar.

## Done so far
The initial version has:
- coronal, axial and sagittal views; click or drag to move the crosshair, wheel to change slice
- min/max control for image and overlay (`_range_row`, `setupRange`): one slider with two handles, and values that can be typed
- overlay with opacity and six colormaps
- atlas borders, and region name in the sidebar
- region search: click on the region name in the sidebar, pick a region, the crosshair moves there
- `Show` menu to toggle crosshair and atlas borders
- `Save PNG` of the current view

Design choices to keep in mind:
- **Atlas borders are vector lines**, not blended into the pixels, so they stay thin at any zoom. `buildBorderChains` traces the edges between labels, `smoothPoints` smooths them, `addChainPath` draws them as quadratic curves. They are computed in the browser, once per slice (only the last slice is cached), so they add no data to the HTML.
- If smoothing fails or a slice has too many edges, `drawAtlasBorders` draws plain voxel edges. The viewer must never break because of the borders.
- **Region search** (`openRegionSearch`, `filterRegions`, `goToRegion`) opens over the sidebar, only if the atlas has labels. It does not jump to the center of a region, which is often outside of it, but to the middle of its longest row in the slice of the current view where the region is largest. It lists only the regions left after downsampling.
- **All viewers on a page have the same size**: `width` and `height` are set on shared CSS classes, so the last viewer decides for all. This is intended.
- **Masks**: when the overlay min and max are equal, as for a 0/1 mask, the non-zero voxels from that value up get the full overlay color.
- **Save PNG** runs in the browser, so the file lands on the user's computer even with a remote kernel. It tries the save dialog first, then a normal download.

## Known limitations
- The voxel indices in the sidebar refer to the reoriented, downsampled volume, not to the file on disk.
- Changes made in place to `img.get_fdata()` of an image loaded from a file are not displayed.
- File names and label names go into the HTML without escaping.
- Non-integer data has only 256 levels, so the displayed intensities are approximate, and a narrow min/max range shows few gray levels.
- `Save PNG` has not been tested in notebook webviews.
- The JavaScript side has no automated tests.

## Future plans
Proposed, not decided. Ask before starting any of them.
- Publish on PyPI, so that `pip install pqnio` works. The package already builds with `uv build`. The README image links must become absolute first. Until then, users clone the repo and copy `pqnio.py`.
- Show voxel indices (and possibly mm coordinates) of the original file.
- Escape names in the HTML.
- Test in the Positron viewer.

## Coding style
- Keep everything in `pqnio.py`, with no imports from other local files.
- Dependencies are numpy, nibabel and IPython only. Ask before adding one. No JavaScript libraries.
- Inside the f-string, literal braces are doubled (`{{ }}`) and JavaScript template literals are written `${{name}}`.
- Every element id contains the per-call `uid`, so that several viewers work on the same page. Do the same for new elements.
- Private helpers start with `_` and have a short docstring. The `pqnio()` docstring is in Markdown.
- Prefer small, readable changes. Don't reformat code you aren't otherwise changing.
- When parameters or features change, update the docstring, `README.md` and `example.qmd` together.

## Working in this repo
- Use the virtual environment: `source .venv/bin/activate`. Don't install packages without asking.
- Run the tests with `pytest` from the repo root after changing `pqnio.py`.
- Don't open `.nii.gz` files or `example.html` with the file-reading tool, and don't print the HTML returned by `pqnio()`: it contains the encoded volumes. Inspect volumes with nibabel and print only shapes, types and summary statistics.
- Don't modify `data/`.
- The user renders `example.qmd`. Don't run `quarto render` unless asked.
- Commit or push only when asked.
