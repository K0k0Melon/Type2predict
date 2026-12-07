"""Render placeholder meal photos with embedded ground truth (PNG text chunk).

The images are cartoons (a plate with labelled food blobs). The true macros are embedded
under ``PHOTO_TRUTH_KEY`` so the stub estimator can simulate a noisy photo estimate.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

from t2p.core.constants import PHOTO_TRUTH_KEY

# name: (carbs, protein, fat, fiber per portion, gi, rgb)
FOODS: dict[str, tuple[float, float, float, float, str, tuple[int, int, int]]] = {
    "rice": (45, 4, 0.5, 0.6, "high", (245, 243, 230)),
    "pasta": (43, 8, 1.3, 2.5, "medium", (238, 205, 120)),
    "bread": (26, 5, 2, 2.5, "high", (205, 150, 80)),
    "potatoes": (37, 4, 0.2, 3.8, "high", (225, 190, 110)),
    "beans": (27, 9, 0.5, 9.0, "low", (140, 70, 50)),
    "apple": (25, 0.5, 0.3, 4.4, "low", (200, 40, 40)),
    "oatmeal": (27, 5, 3, 4.0, "medium", (210, 190, 150)),
    "salad": (6, 2, 7, 3.0, "low", (90, 170, 70)),
    "chicken": (0, 31, 4, 0.0, "low", (230, 200, 160)),
    "fish": (0, 25, 8, 0.0, "low", (240, 170, 140)),
    "yogurt": (12, 10, 4, 0.0, "low", (250, 250, 250)),
}
_GI_RANK = {"low": 0, "medium": 1, "high": 2}


def compose_meal(rng: np.random.Generator) -> dict[str, object]:
    names = list(FOODS)
    k = int(rng.integers(2, 4))
    chosen = [str(x) for x in rng.choice(names, size=k, replace=False)]
    portions = [round(float(rng.uniform(0.6, 1.6)), 2) for _ in chosen]
    tot = {"carbs_g": 0.0, "protein_g": 0.0, "fat_g": 0.0, "fiber_g": 0.0}
    gi_carbs = {"low": 0.0, "medium": 0.0, "high": 0.0}
    for name, por in zip(chosen, portions, strict=True):
        c, p, f, fi, gi, _ = FOODS[name]
        tot["carbs_g"] += c * por
        tot["protein_g"] += p * por
        tot["fat_g"] += f * por
        tot["fiber_g"] += fi * por
        gi_carbs[gi] += c * por
    gi_class = max(gi_carbs, key=lambda g: (gi_carbs[g], _GI_RANK[g]))
    return {
        "items": [f"{n} x{p}" for n, p in zip(chosen, portions, strict=True)],
        **{k2: round(v, 1) for k2, v in tot.items()},
        "gi_class": gi_class,
    }


def render_meal_photo(meal: dict[str, object], seed: int = 0, size: int = 384) -> bytes:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size), (120, 95, 70))
    d = ImageDraw.Draw(img)
    m = size // 16
    d.ellipse([m, m, size - m, size - m], fill=(250, 250, 248), outline=(200, 200, 200), width=4)
    items = [str(x) for x in meal["items"]]  # type: ignore[attr-defined]
    for j, item in enumerate(items):
        name = item.split(" x")[0]
        color = FOODS.get(name, (0, 0, 0, 0, "", (180, 180, 180)))[5]
        ang = 2 * np.pi * j / max(1, len(items)) + rng.uniform(0, 0.5)
        cx = size / 2 + size * 0.18 * np.cos(ang)
        cy = size / 2 + size * 0.18 * np.sin(ang)
        r = size * rng.uniform(0.1, 0.15)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(90, 90, 90))
        d.text((cx - r * 0.8, cy - 6), name, fill=(20, 20, 20))
    d.text((8, size - 18), "synthetic meal photo", fill=(255, 255, 255))
    info = PngInfo()
    info.add_text(PHOTO_TRUTH_KEY, json.dumps(meal))
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def write_demo_photos(out_dir: str | Path, n: int = 12, seed: int = 0) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([seed, 999])
    paths = []
    for i in range(n):
        meal = compose_meal(rng)
        p = out / f"meal_{i:02d}.png"
        p.write_bytes(render_meal_photo(meal, seed=seed * 1000 + i))
        (out / f"meal_{i:02d}.json").write_text(json.dumps(meal, indent=2))
        paths.append(p)
    return paths
