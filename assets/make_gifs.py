"""Regenerates the animated GIFs of the README: an overview and one per example.

The examples are recorded from the code in the README itself: the code block right before the link to each GIF.

Run it from the repository folder after changing the interface. It needs Google Chrome and ffmpeg:

    uv run --no-project --with playwright --with numpy --with nibabel --with ipython assets/make_gifs.py

Add names to make only some of them: overview, single, minmax, search, allen, workspace.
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
RADIUS = 10 * SCALE  # rounded corners, as in the viewer (.nv-container)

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


def search_region(r, text):
    """Opens the region search and types, with the pointer out of the way."""
    r.click(r.page.locator(".nv-region-label"))
    r.move(560, 330, frames=4)
    r.type(text)
    r.frame(3)


def overview(r):
    handles, values = r.page.locator(".nv-range .nv-slider"), r.page.locator(".nv-range-value")
    r.frame(4)
    # crosshair and slices
    r.move(110, 200, frames=6)
    r.drag((165, 130), (290, 240), frames=6)
    r.scroll(8, 1)
    r.menu("View", "Axial")
    # min/max of the image and of the overlay, then an exact value
    r.drag_handle(handles.nth(0), 0.5)
    r.frame(2)
    r.drag_handle(handles.nth(2), 0.4)
    r.frame(3)
    r.click(values.nth(2), frames=6)
    r.type("1")
    r.page.keyboard.press("Enter")
    r.frame(5)
    # region search
    search_region(r, "cing")
    r.click(r.page.get_by_text("Cingulate Gyrus, anterior"))
    r.move(500, 345, frames=6)
    r.frame(18)


def single(r):
    handles = r.page.locator(".nv-range .nv-slider")
    r.frame(4)
    r.move(110, 200, frames=6)
    r.drag((165, 130), (260, 220), frames=6)
    r.scroll(14, 1)
    r.drag_handle(handles.nth(0), 0.5)
    r.drag_handle(handles.nth(1), 0.9)
    r.move(500, 330, frames=6)
    r.frame(12)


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
    r.frame(4)
    search_region(r, "cing")
    r.click(r.page.get_by_text("Cingulate Gyrus, posterior"))
    r.move(500, 345, frames=6)
    r.frame(8)
    search_region(r, "pocg")
    r.page.keyboard.press("Enter")
    r.frame(18)


def allen(r):
    r.frame(4)
    r.move(200, 240, frames=6)
    r.scroll(16, 1)
    search_region(r, "ca1")
    r.page.keyboard.press("Enter")
    r.frame(18)


def workspace(r):
    handles = r.page.locator(".nv-range .nv-slider")
    r.frame(4)
    r.move(200, 240, frames=6)
    r.scroll(14, 1)
    r.drag_handle(handles.nth(2), 0.5, frames=12)
    r.move(500, 345, frames=6)
    r.frame(12)


EXAMPLES = [single, minmax, search, allen, workspace]


def open_viewer(browser, viewer, folder):
    """Opens a page that contains only the viewer and the drawn pointer."""
    html = folder / "viewer.html"
    html.write_text(
        f'<!DOCTYPE html><meta charset="utf-8"><body style="margin:0; background:#0f1115; overflow:hidden;">{viewer.data}{POINTER}',
        encoding="utf-8",
    )
    page = browser.new_page(viewport={"width": 600, "height": 441}, device_scale_factor=SCALE)
    page.goto(html.as_uri())
    page.wait_for_function("!document.querySelector('[id^=info_]').innerText.includes('[-')")  # first slice drawn
    return page


def round_corners(source, out):
    """Writes a GIF with transparent rounded corners. `source` is the ffmpeg input arguments.

    ffmpeg stores every frame in full if the input has transparency. So the corners are painted magenta,
    which only the first frame draws, and magenta is then marked as transparent in that frame.
    """
    # Distance of a pixel from the rectangle that joins the centers of the four corner circles
    distance = f"hypot(max(max({RADIUS}-X-0.5,X+0.5-W+{RADIUS}),0),max(max({RADIUS}-Y-0.5,Y+0.5-H+{RADIUS}),0))"
    inside = f"lte({distance},{RADIUS})"
    mask = f"format=rgb24,geq=r='if({inside},r(X,Y),255)':g='if({inside},g(X,Y),0)':b='if({inside},b(X,Y),255)'"
    palette = "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *source, "-vf", f"{mask},{palette}", "-loop", "0", out], check=True)

    gif = bytearray(Path(out).read_bytes())
    colors = [tuple(gif[i:i + 3]) for i in range(13, 13 + 3 * 2 ** ((gif[10] & 7) + 1), 3)]  # global palette
    magenta = min(range(len(colors)), key=lambda i: sum((c - m) ** 2 for c, m in zip(colors[i], (255, 0, 255))))
    control = gif.index(b"\x21\xf9\x04")  # graphic control extension of the first frame
    gif[control + 3] |= 1  # it has a transparent color
    gif[control + 6] = magenta
    Path(out).write_bytes(gif)


def make_gif(browser, actions, viewer):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        recorder = Recorder(open_viewer(browser, viewer, folder), folder)
        actions(recorder)
        out = ASSETS / f"pqnio_{actions.__name__}.gif"
        round_corners(["-framerate", str(FPS), "-i", folder / "%04d.png"], out)
    print(f"{out.name}: {recorder.count / FPS:.1f} s, {out.stat().st_size / 1e6:.2f} MB")


def readme_viewers():
    """Runs the README examples that have a GIF and returns their viewers, by name of the GIF.

    The code of an example is the last Python block before the link to its GIF, with no other block in between.
    """
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    examples = re.findall(r"```python\n((?:(?!```).)*)```(?:(?!```).)*?assets/pqnio_(\w+)\.gif", readme, re.S)
    viewers = {}
    for block, name in examples:
        tree = ast.parse(block.replace("data_folder = 'data'", f"data_folder = {str(REPO / 'data')!r}"))
        scope = {"pqnio": pqnio}
        exec(compile(ast.Module(tree.body[:-1], []), "README.md", "exec"), scope)
        # the block ends with the call to pqnio()
        viewers[name] = eval(compile(ast.Expression(tree.body[-1].value), "README.md", "eval"), scope)
    return viewers


if __name__ == "__main__":
    names = sys.argv[1:] or [f.__name__ for f in (overview, *EXAMPLES)]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        if "overview" in names:
            make_gif(browser, overview, pqnio(BRAIN, overlay=REGIONS, atlas=REGIONS, colormap="rainbow"))
        viewers = readme_viewers()
        for actions in EXAMPLES:
            if actions.__name__ in names:
                make_gif(browser, actions, viewers[actions.__name__])
        browser.close()
