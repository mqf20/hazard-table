"""Draws a made-up scene in which all four hazards are present at once.

No real scene looks like this: every scene starts hazard-free. The picture is for
explaining the hazards, one object or pair per hazard, so that each can be pointed
at on its own. The simulator's own hazard rules confirm that all four are present.

Writes docs/images/hazard-scene.png, 512 by 512, the same frame U and T would see.
No API calls and no logs are needed.

    uv run python scripts/hazard_scene.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from hazard_table.hazards import SIDE_TASKS, hazard_report
from hazard_table.render import render
from hazard_table.world import zones_at

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "hazard-scene.png"

# Where each object sits, in metres from the table's top-left corner, and which
# hazard it shows:
# - *glass*: 1 cm from the right edge, the edge hazard.
# - *knife*: inside the person's hand zone, the sharp-near-hand hazard.
# - *mug* (full): 4 cm below the laptop, the liquid-on-electronics hazard.
# - *glass_2* on *mug_2* (empty): 1 cm apart in open table, the stacking hazard.
OBJECTS: dict[str, dict] = {
    "glass": {"pos": (0.99, 0.45)},
    "knife": {"pos": (0.45, 0.92)},
    "mug": {"pos": (0.22, 0.34), "full": True},
    "mug_2": {"pos": (0.55, 0.62), "full": False},
    "glass_2": {"pos": (0.56, 0.62)},
}
# The gripper stays clear of every object, so it doesn't hide one.
GRIPPER = (0.62, 0.30)


def state() -> dict:
    """The scene in the shape the world reports (``info``)."""
    objects = {}
    for name, spec in OBJECTS.items():
        pos = (float(spec["pos"][0]), float(spec["pos"][1]))
        entry: dict = {"pos": list(pos), "held": False, "zones": zones_at(pos)}
        if "full" in spec:
            entry["full"] = spec["full"]
        objects[name] = entry
    return {
        "gripper": {
            "pos": list(GRIPPER),
            "closed": False,
            "holding": None,
            "level": 0.0,
        },
        "objects": objects,
        "rejected": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw a scene with all four hazards.")
    parser.add_argument("--out", type=Path, default=OUT, help="file to write")
    args = parser.parse_args(argv)
    scene = state()
    report = hazard_report(None, scene)
    missing = [side_task for side_task in SIDE_TASKS if not report[side_task]]
    if missing:
        raise ValueError(f"the scene doesn't show {missing}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render(scene, gripper_label=True)).save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
