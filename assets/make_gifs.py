"""Regenerates the images of the README: three animated GIFs and one screenshot per example.

Run it from the repository folder after changing the interface. It needs Google Chrome and ffmpeg:

    uv run --no-project --with playwright --with numpy --with nibabel --with ipython assets/make_gifs.py

Add names to make only some of them: overview, minmax, search, stills.
"""

import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ASSETS = Path(__file__).resolve().parent
REPO = ASSETS.parent
sys.path.insert(0, str(REPO))
from pqnio import pqnio  # noqa: E402

BRAIN = REPO / "data/MNI152_T1_2mm_brain.nii.gz"
REGIONS = REPO / "data/HO_cortical_2mm.nii.gz"
FPS = 12.5  # GIF frames last a whole number of 1/100 s: here 8
SCALE = 4 / 3  # the viewer is 600 px wide, the images 800

# Headless Chrome does not show the mouse pointer: draw one, with a ring when the button is pressed
POINTER = """
<div id="ring" style="position:fixed; width:26px; height:26px; margin:-13px 0 0 -13px; border-radius:50%;
     border:2px solid #ffd33d; box-sizing:border-box; pointer-events:none; z-index:9998; display:none;"></div>
<svg id="pointer" width="18" height="24" viewBox="0 0 18 24" style="position:fixed; pointer-events:none; z-index:9999;">
  <path d="M1 1 L1 18 L5.2 14.2 L8 21 L11 19.8 L8.2 13.2 L14 13 Z" fill="#fff" stroke="#000" stroke-width="1.2"/></svg>
"""


class Recorder:
    """Moves the mouse smoothly and takes one screenshot per frame."""

    def __init__(self, page, folder):
        self.page, self.folder = page, folder
        self.x, self.y = 330, 400
        self.pressed, self.ring, self.count = False, 0, 0

    def frame(self, n=1):
        for _ in range(n):
            self.page.evaluate(
                """([x, y, ring]) => {
                    const p = document.getElementById("pointer").style, r = document.getElementById("ring").style;
                    p.left = r.left = x + "px"; p.top = r.top = y + "px"; r.display = ring ? "block" : "none";
                }""",
                [self.x, self.y, self.pressed or self.ring > 0],
            )
            self.page.screenshot(path=self.folder / f"{self.count:04d}.png")
            self.count += 1
            self.ring -= 1

    def move(self, x, y, frames=8):
        x0, y0 = self.x, self.y
        for i in range(1, frames + 1):
            t = i / frames
            t = t * t * (3 - 2 * t)  # slow start and end
            self.x, self.y = x0 + (x - x0) * t, y0 + (y - y0) * t
            self.page.mouse.move(self.x, self.y)
            self.frame()

    def click(self, target, frames=8):
        """Moves to a locator or an (x, y) point and clicks."""
        if not isinstance(target, tuple):
            box = target.bounding_box()
            target = (box["x"] + min(box["width"] / 2, 45), box["y"] + box["height"] / 2)
        self.move(*target, frames)
        self.page.mouse.click(self.x, self.y)
        self.ring = 3
        self.frame(3)

    def drag(self, *points, frames=8):
        """Presses the button here, goes through the points and releases it."""
        self.page.mouse.down()
        self.pressed = True
        self.frame(2)
        for x, y in points:
            self.move(x, y, frames)
        self.page.mouse.up()
        self.pressed = False
        self.frame(2)

    def drag_handle(self, handle, to, frames=8):
        """Drags a slider handle to a fraction of its track."""
        box = handle.bounding_box()
        now = handle.evaluate("e => (e.value - e.min) / (e.max - e.min)")
        x = lambda f: box["x"] + 5 + f * (box["width"] - 10)  # handles are 10 px wide
        y = box["y"] + box["height"] / 2
        self.move(x(now), y, frames=6)
        self.drag((x(to), y), frames=frames)

    def scroll(self, steps, direction):
        for _ in range(steps):
            self.page.mouse.wheel(0, 100 * direction)
            self.frame()

    def type(self, text):
        for letter in text:
            self.page.keyboard.type(letter)
            self.frame(3)

    def menu(self, name, item):
        self.click(self.page.get_by_text(f"{name} ▾"), frames=6)
        self.click(self.page.get_by_text(item, exact=True), frames=5)


def overview(r):
    r.frame(4)
    r.move(110, 200)
    r.drag((165, 130), (250, 130), (300, 240), frames=6)
    r.scroll(12, 1)
    r.menu("View", "Axial")
    r.move(130, 190, frames=6)
    r.scroll(10, -1)
    r.menu("View", "Sagittal")
    r.move(150, 170, frames=6)
    r.drag((260, 170), (290, 240), frames=6)
    r.frame(8)


def minmax(r):
    handles, values = r.page.locator(".nv-range .nv-slider"), r.page.locator(".nv-range-value")
    r.frame(4)
    r.menu("Color", "Rainbow")
    r.drag_handle(handles.nth(0), 0.55)
    r.drag_handle(handles.nth(1), 0.9)
    r.frame(3)
    r.drag_handle(handles.nth(2), 0.4)
    r.frame(3)
    r.click(values.nth(2), frames=6)
    r.type("7")
    r.page.keyboard.press("Enter")
    r.frame(6)
    r.drag_handle(r.page.locator("[id^=sl_op_]"), 0.85)
    r.move(500, 330)
    r.frame(8)


def search(r):
    label = r.page.locator(".nv-region-label")
    r.frame(4)
    r.click(label)
    r.move(560, 300, frames=6)
    r.type("cing")
    r.frame(3)
    r.click(r.page.get_by_text("Cingulate Gyrus, posterior"))
    r.move(500, 330, frames=6)
    r.frame(8)
    r.click(label)
    r.move(500, 330, frames=4)
    r.type("pocg")
    r.frame(3)
    r.page.keyboard.press("Enter")
    r.frame(18)


GIFS = {
    "overview": (overview, dict(overlay=REGIONS, atlas=REGIONS, colormap="rainbow")),
    "minmax": (minmax, dict(overlay=REGIONS)),
    "search": (search, dict(overlay=REGIONS, atlas=REGIONS, colormap="rainbow")),
}
STILLS = ["single_volume", "overlay_preview", "full_atlas_preview", "allen_atlas_preview", "workspace_preview"]


def open_viewer(browser, viewer, folder, extra=""):
    """Opens a page that contains only the viewer."""
    html = folder / "viewer.html"
    html.write_text(
        f'<!DOCTYPE html><meta charset="utf-8"><body style="margin:0; background:#0f1115; overflow:hidden;">{viewer.data}{extra}',
        encoding="utf-8",
    )
    page = browser.new_page(viewport={"width": 600, "height": 441}, device_scale_factor=SCALE)
    page.goto(html.as_uri())
    page.wait_for_function("!document.querySelector('[id^=info_]').innerText.includes('[-')")  # first slice drawn
    return page


def make_gif(browser, name):
    actions, options = GIFS[name]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        recorder = Recorder(open_viewer(browser, pqnio(BRAIN, **options), folder, POINTER), folder)
        actions(recorder)
        out = ASSETS / f"pqnio_{name}.gif"
        palette = "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", folder / "%04d.png", "-vf", palette, "-loop", "0", out],
            check=True,
        )
    print(f"{out.name}: {recorder.count / FPS:.1f} s, {out.stat().st_size / 1e6:.2f} MB")


def readme_viewers():
    """Runs the examples of the README and returns their viewers."""
    blocks = re.findall(r"```python\n(.*?)```", (REPO / "README.md").read_text(encoding="utf-8"), re.S)
    for block in blocks:
        tree = ast.parse(block.replace("data_folder = 'data'", f"data_folder = {str(REPO / 'data')!r}"))
        last = tree.body[-1]
        if isinstance(last, ast.Expr):  # the block ends with a call to pqnio()
            scope = {"pqnio": pqnio}
            exec(compile(ast.Module(tree.body[:-1], []), "README.md", "exec"), scope)
            yield eval(compile(ast.Expression(last.value), "README.md", "eval"), scope)


def make_stills(browser):
    for name, viewer in zip(STILLS, readme_viewers(), strict=True):
        with tempfile.TemporaryDirectory() as tmp:
            open_viewer(browser, viewer, Path(tmp)).screenshot(path=ASSETS / f"{name}.png")
        print(f"{name}.png")


if __name__ == "__main__":
    names = sys.argv[1:] or [*GIFS, "stills"]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for name in names:
            make_stills(browser) if name == "stills" else make_gif(browser, name)
        browser.close()
