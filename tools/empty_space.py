#!/usr/bin/env python3
"""Writes a grid of the space a scene's training cameras saw through, which splat_train prunes
splats from (--empty-space; docs/data-format.md#emptybin):

  empty_space.py <model dir> <scene dir> [--depths <dir>] [--out <file>]

The scene is convert.py's from the same COLMAP model; its training images alone are used, never the
held-out ones. Without --depths, each image's depth is its model points', triangulated: nothing on
plain surfaces, which have no points. --depths gives relative inverse depth maps (larger is nearer),
<image name without extension>.npy, 2D float arrays of the whole image at any size, such as a
monocular depth network's; each is fitted to its image's model points, and dropped when it fits
them badly."""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from splatdata import colmap, empty_space  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="directory with cameras.txt, images.txt and points3D.txt")
    parser.add_argument("scene", help="the scene directory (its manifest names the training images)")
    parser.add_argument("--depths", help="directory of relative inverse depth maps (.npy)")
    parser.add_argument("--out", help="the grid's file (default: <scene dir>/empty.bin)")
    parser.add_argument("--cells", type=int, default=150, help="cells along the points' box's diagonal (default 150)")
    parser.add_argument("--margin", type=float, default=0.85,
                        help="a camera sees past a point nearer than this share of its depth there (default 0.85)")
    parser.add_argument("--min-views", type=int, default=2, help="the fewest cameras seeing past an empty cell (default 2)")
    parser.add_argument("--min-share", type=float, default=0.5,
                        help="their least share of the cameras with a depth there (default 0.5)")
    args = parser.parse_args(argv)
    with open(os.path.join(args.scene, "manifest.json")) as f:
        manifest = json.load(f)
    names = [manifest["cameras"][i]["name"] for i in manifest["train"]]
    model = colmap.read_model(args.model)
    missing = set(names) - {i.name for i in model.images.values()}
    if missing:
        sys.exit(f"{args.model} has no image {sorted(missing)[0]}, a training image of {args.scene}")
    views = empty_space.views_of(model, names, args.depths)
    if not views:
        sys.exit(f"none of the {len(names)} training images has a usable depth")
    grid = empty_space.empty_space(model, views, args.cells, args.margin, args.min_views, args.min_share)
    out = args.out or os.path.join(args.scene, "empty.bin")
    with open(out, "wb") as f:
        f.write(empty_space.to_bytes(grid))
    nz, ny, nx = grid.empty.shape
    print(f"{out}: {nx}x{ny}x{nz} cells of {grid.size:.4g}, {grid.empty.mean():.1%} empty, from {len(views)} of "
          f"{len(names)} training images")


if __name__ == "__main__":
    main()
