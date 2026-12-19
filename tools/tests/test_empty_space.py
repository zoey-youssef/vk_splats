"""The empty-space grid: its file, its evidence from a room whose walls and cameras are known, and
the tool."""

import json
import os

import numpy as np
import pytest
from conftest import REPO

import empty_space as tool
from splatdata import colmap, empty_space

F, W, H = 100.0, 160, 120


def test_the_grid_survives_its_bytes_and_finds_points():
    rng = np.random.default_rng(0)
    grid = empty_space.Grid(rng.random((3, 5, 7)) < 0.5, np.array([-1.0, 2.0, 0.5]), 0.25)
    data = empty_space.to_bytes(grid)
    assert len(data) == 4 * (8 + 4)  # 105 cells
    back = empty_space.from_bytes(data)
    np.testing.assert_array_equal(back.empty, grid.empty)
    np.testing.assert_array_equal(back.origin, grid.origin)
    assert back.size == 0.25
    np.testing.assert_array_equal(grid.contains(grid.centers()), grid.empty.reshape(-1))
    # Cell (x, y, z) is bit x + nx (y + ny z)
    words = np.frombuffer(data, "<u4")
    x, y, z = 4, 3, 2
    bit = x + 7 * (y + 5 * z)
    assert bool(words[8 + bit // 32] >> (bit % 32) & 1) == grid.empty[z, y, x]
    assert not grid.contains(np.array([[-1.01, 2.1, 0.6], [0.76, 2.1, 0.6], [-0.9, 2.1, 1.26]])).any()


def test_a_grid_of_the_wrong_size_or_version_is_refused():
    data = empty_space.to_bytes(empty_space.Grid(np.zeros((2, 2, 2), bool), np.zeros(3), 1.0))
    with pytest.raises(ValueError, match="doesn't hold"):
        empty_space.from_bytes(data + bytes(4))
    with pytest.raises(ValueError, match="version 9"):
        empty_space.from_bytes(bytes([9, 0, 0, 0]) + data[4:])


PANEL = 2.5  # a plain panel's depth: |x| < 0.3, |y| < 0.3, no model point on it


def room():
    """A model of a wall at z = 4 and a floor at y = 1.5, seen by three cameras at z = 0 that look
    along +z, each observing the points in its image."""
    x, y = np.meshgrid(np.linspace(-2, 2, 21), np.linspace(-1.5, 1.5, 16))
    u, v = np.meshgrid(np.linspace(-2, 2, 21), np.linspace(2.6, 3.9, 8))
    points = np.concatenate([np.stack([x, y, np.full_like(x, 4.0)], -1).reshape(-1, 3),
                             np.stack([u, np.full_like(u, 1.5), v], -1).reshape(-1, 3)])
    images, observed = {}, []
    for k, cx in enumerate((-0.5, 0.0, 0.5), 1):
        images[k] = colmap.Image(k, np.array([1.0, 0, 0, 0]), np.array([-cx, 0.0, 0.0]), 1, f"v{k}.jpg")
        p = images[k].world_to_camera(points)
        inside = np.all(np.abs(p[:, :2] / p[:, 2:] * F) < [W / 2, H / 2], axis=1)
        observed.append(np.stack([np.nonzero(inside)[0], np.full(inside.sum(), k), np.zeros(inside.sum(), int)]))
    n = len(points)
    cloud = colmap.Points3D(np.arange(n), points, np.zeros((n, 3), np.uint8), np.zeros(n), *np.concatenate(observed, 1))
    camera = colmap.Camera(1, "PINHOLE", W, H, np.array([F, F, W / 2, H / 2]))
    return colmap.Model({1: camera}, images, cloud)


def relative_depth(model, image):
    """The image's inverse depth of the room and the panel, scaled and shifted, as a network's."""
    x, y = np.meshgrid((np.arange(W) + 0.5 - W / 2) / F, (np.arange(H) + 0.5 - H / 2) / F)
    z = np.minimum(4.0, np.where(y > 0, 1.5 / np.maximum(y, 1e-9), np.inf))
    cx = -image.tvec[0]
    z[(np.abs(cx + x * PANEL) < 0.3) & (np.abs(y * PANEL) < 0.3)] = PANEL
    return (3.0 / z + 0.7).astype(np.float32)


FREE = np.array([[0.0, 0.9, 2.5], [0.8, -0.5, 3.0]])  # in front of everything
BEHIND_PANEL = np.array([[0.0, 0.0, 3.0]])  # behind the panel in every view
FULL = np.array([[0.0, 0.0, 4.0], [0.0, 1.5, 3.2], [0.0, 0.0, 4.3]])  # on the wall, the floor, past the wall


def make_grid(model, views, **rules):
    return empty_space.empty_space(model, views, **{"cells": 40, "margin": 0.85, "min_views": 2, "min_share": 0.5, **rules})


def test_triangulated_points_empty_the_room_but_miss_a_plain_panel():
    model = room()
    views = empty_space.views_of(model, ["v1.jpg", "v2.jpg", "v3.jpg"], None)
    assert len(views) == 3
    grid = make_grid(model, views)
    assert grid.contains(FREE).all()
    assert not grid.contains(FULL).any()
    # No point is on the panel, so the wall's points behind it are all the evidence there is
    assert grid.contains(BEHIND_PANEL).all()
    # A single view isn't enough for two, and no cell is empty past what any view needs
    assert not make_grid(model, views[:1]).empty.any()


def test_depth_maps_see_the_panel(tmp_path):
    model = room()
    for image in model.images.values():
        np.save(tmp_path / (image.name[:-4] + ".npy"), relative_depth(model, image))
    views = empty_space.views_of(model, ["v1.jpg", "v2.jpg", "v3.jpg"], str(tmp_path))
    assert len(views) == 3
    grid = make_grid(model, views)
    assert grid.contains(FREE).all()
    assert not grid.contains(FULL).any()
    assert not grid.contains(BEHIND_PANEL).any()
    assert not grid.contains(np.array([[0.0, 0.0, PANEL]])).any()


def test_a_depth_map_that_contradicts_its_points_is_dropped(tmp_path):
    model = room()
    true = relative_depth(model, model.images[1])
    np.save(tmp_path / "v2.npy", relative_depth(model, model.images[2]))

    def views_with(v1):
        np.save(tmp_path / "v1.npy", v1)
        return len(empty_space.views_of(model, ["v1.jpg", "v2.jpg", "v3.jpg"], str(tmp_path)))  # v3 has none
    assert views_with(true) == 2
    # Two thirds of the points are on the wall, so any map fits them as a constant depth, with a
    # slope of nearly 0 whose sign is rounding: many maps, as each alone could be dropped by chance
    for seed in range(20):
        assert views_with(np.random.default_rng(seed).random((H, W), np.float32)) == 1, seed
    assert views_with(np.full((H, W), 0.5, np.float32)) == 1
    assert views_with(-true) == 1


def test_the_tool_reads_the_training_images_only(tmp_path, capsys):
    model = os.path.join(REPO, "colmap", "colmap_exports3")
    names = sorted(i.name for i in colmap.read_model(model).images.values())
    cameras = [{"name": n} for n in names]
    scene = tmp_path / "scene"
    scene.mkdir()

    def run(train):
        (scene / "manifest.json").write_text(json.dumps({"cameras": cameras, "train": train}))
        tool.main([model, str(scene), "--cells", "40"])
        return empty_space.from_bytes((scene / "empty.bin").read_bytes())
    every = run(list(range(len(names))))
    few = run([1, 2, 3])
    assert "from 3 of 3 training images" in capsys.readouterr().out
    assert 0 < few.empty.sum() < every.empty.sum()
    points = colmap.read_model(model).points.xyz
    assert not every.contains(points).any()
    (scene / "manifest.json").write_text(json.dumps({"cameras": [{"name": "other.jpg"}], "train": [0]}))
    with pytest.raises(SystemExit, match="has no image other.jpg"):
        tool.main([model, str(scene)])
