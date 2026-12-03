"""Render the README images from scenes.json.

    pip install playwright pillow && playwright install chromium
    python docs/demo/render.py

The scenes are recreations of real conversations with invented people and
data. The message formats (the Done report, the code and confirmation
hand-offs) are the ones the code produces.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "assets"
SCENES = json.loads((HERE / "scenes.json").read_text())
STILLS = ["files", "handoff", "briefing", "rename"]
GIF_SIZE = (860, 600)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()

        # Stills: full conversation, 2x for sharp text.
        page = browser.new_page(viewport={"width": 860, "height": 900}, device_scale_factor=2)
        page.goto((HERE / "chat.html").as_uri())
        for name in STILLS:
            page.evaluate("([s]) => show(s, null, false, false)", [SCENES[name]])
            page.locator("#app").screenshot(path=str(OUT / f"{name}.png"))
            print("wrote", f"{name}.png")
        page.close()

        # GIF: one message at a time, with a typing beat before each reply.
        page = browser.new_page(
            viewport={"width": GIF_SIZE[0], "height": GIF_SIZE[1]}, device_scale_factor=1
        )
        page.goto((HERE / "chat.html").as_uri())
        scene = SCENES["demo"]
        frames: list[tuple[bytes, int]] = []

        def shot(count: int, typing: bool, ms: int) -> None:
            page.evaluate("([s, c, t]) => show(s, c, t, true)", [scene, count, typing])
            frames.append((page.screenshot(), ms))

        shot(0, False, 700)
        for i, msg in enumerate(scene["messages"]):
            if msg["from"] == "bot":
                shot(i, True, 900)
                reading = 1400 + 16 * len(msg.get("text", ""))
                shot(i + 1, False, min(reading, 4000))
            else:
                shot(i + 1, False, 1100)
        frames[-1] = (frames[-1][0], 5500)
        browser.close()

    images = [Image.open(io.BytesIO(png)).convert("RGB") for png, _ in frames]
    # One shared palette keeps colours steady from frame to frame.
    palette = images[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    paletted = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    paletted[0].save(
        OUT / "demo.gif",
        save_all=True,
        append_images=paletted[1:],
        duration=[ms for _, ms in frames],
        loop=0,
        optimize=True,
    )
    print("wrote demo.gif", f"{(OUT / 'demo.gif').stat().st_size / 1024:.0f} KB", len(frames), "frames")


if __name__ == "__main__":
    main()
