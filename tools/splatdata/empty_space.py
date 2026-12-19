"""The space the training cameras saw through, as a grid splat_train prunes with (--empty-space,
docs/data-format.md): a cell is empty when enough training cameras see past it, judging by a depth
for each pixel. The depth comes from the model's own points, triangulated in each image, or from
relative inverse depth maps (a monocular network's), each fitted to its image's points.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

import numpy as np
from scipy import ndimage, spatial, stats

from . import colmap

VERSION = 1
HEADER_WORDS = 8

# The fewest of its model points an image needs for a depth
MIN_POINTS = 40
# The least rank correlation of a depth map with its image's points' inverse depths
MIN_ORDER = 0.3


@dataclass
class Grid:
    """Cubic cells: empty[z, y, x], the low corner of cell (0, 0, 0) and the cells' size."""
    empty: np.ndarray
    origin: np.ndarray
    size: float

    def centers(self) -> np.ndarray:
        nz, ny, nx = self.empty.shape
        z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        return self.origin + (np.stack([x, y, z], -1).reshape(-1, 3) + 0.5) * self.size

    def cells(self, points: np.ndarray) -> np.ndarray:
        """Each point's cell (x, y, z), -1 for those outside the grid."""
        c = np.floor((points - self.origin) / self.size).astype(np.int64)
        outside = np.any((c < 0) | (c >= np.array(self.empty.shape[::-1])), axis=1)
        c[outside] = -1
        return c

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Whether each point is in an empty cell."""
        c = self.cells(points)
        return (c[:, 0] >= 0) & self.empty[c[:, 2], c[:, 1], c[:, 0]]


def to_bytes(grid: Grid) -> bytes:
    nz, ny, nx = grid.empty.shape
    header = np.zeros(HEADER_WORDS, "<u4")
    header[:4] = [VERSION, nx, ny, nz]
    header[4:] = np.array([grid.size, *grid.origin], "<f4").view("<u4")
    bits = np.packbits(grid.empty.reshape(-1), bitorder="little").tobytes()
    return header.tobytes() + bits + bytes(-len(bits) % 4)


def from_bytes(data: bytes) -> Grid:
    header = np.frombuffer(data, "<u4", HEADER_WORDS)
    if header[0] != VERSION:
        raise ValueError(f"empty-space grid version {header[0]}, not {VERSION}")
    nx, ny, nz = (int(n) for n in header[1:4])
    if len(data) != 4 * (HEADER_WORDS + (nx * ny * nz + 31) // 32):
        raise ValueError(f"empty-space grid of {len(data)} bytes doesn't hold its {nx}x{ny}x{nz} cells")
    size, *origin = header[4:].view("<f4").astype(float)
    bits = np.unpackbits(np.frombuffer(data, np.uint8, offset=4 * HEADER_WORDS), bitorder="little")
    return Grid(bits[:nx * ny * nz].reshape(nz, ny, nx).astype(bool), np.array(origin), size)


@dataclass
class View:
    """An image's camera and its depth: a function from normalized image points ((n, 2), x/z and
    y/z) to the depth there, 0 where it has none."""
    rotation: np.ndarray
    translation: np.ndarray
    depth: Callable[[np.ndarray], np.ndarray]


def observed_points(model: colmap.Model, image: colmap.Image, tracks: dict):
    """The normalized image points and depths of the model points the image observes."""
    p = image.world_to_camera(model.points.xyz[tracks.get(image.id, np.zeros(0, np.int64))])
    p = p[p[:, 2] > 1e-6]
    return p[:, :2] / p[:, 2:], p[:, 2]


def tracks_by_image(model: colmap.Model) -> dict:
    """Each image's observed points (indices into model.points), by image id."""
    points = model.points
    order = np.argsort(points.track_image_id, kind="stable")
    ids, starts = np.unique(points.track_image_id[order], return_index=True)
    return {int(i): np.unique(p) for i, p in zip(ids, np.split(points.track_point[order], starts[1:]))}


def triangulated_view(model: colmap.Model, image: colmap.Image, tracks: dict,
                      max_side: float = 0.6) -> Optional[View]:
    """A view whose depth at a point is the nearest of the model points at the corners of the
    triangle holding it (Delaunay's, of the image's observed points), 0 outside every triangle and
    in those with a side past max_side (in normalized units)."""
    uv, z = observed_points(model, image, tracks)
    if len(z) < MIN_POINTS:
        return None
    triangles = spatial.Delaunay(uv)
    corners = uv[triangles.simplices]
    longest = np.max(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2), axis=1)
    nearest = np.where(longest > max_side, 0.0, z[triangles.simplices].min(1))

    def depth(q):
        s = triangles.find_simplex(q)
        return np.where(s >= 0, nearest[s], 0.0)
    return View(image.rotation, np.array(image.tvec), depth)


def fit_inverse_depth(relative: np.ndarray, z: np.ndarray):
    """(a, b) with 1/z ~ a relative + b, by least squares on the points left after dropping,
    repeatedly, those off by more than 2.5 times the median relative error (at least 2 %)."""
    keep = np.ones(len(z), bool)
    for _ in range(8):
        a, b = np.polyfit(relative[keep], 1 / z[keep], 1)
        error = np.abs((a * relative + b) * z - 1)
        keep = error < max(2.5 * np.median(error), 0.02)
    return a, b


def depth_order(relative: np.ndarray, z: np.ndarray) -> float:
    """The rank correlation of a map's inverse depths with the points' (1 when it orders them as
    they are, 0 when it says nothing of them, or they or it are flat)."""
    if np.ptp(relative) == 0 or np.ptp(z) == 0:
        return 0.0
    return float(stats.spearmanr(relative, 1 / z).statistic)


def mapped_view(model: colmap.Model, image: colmap.Image, tracks: dict, relative: np.ndarray, far: float,
                max_error: float = 0.08) -> Optional[View]:
    """A view whose depth comes from a relative inverse depth map of the whole image (any size),
    fitted to half of its observed points; None when the other half's median relative error is
    past max_error, when it doesn't order the points by depth (MIN_ORDER), or when it observes too
    few. The error alone isn't enough: where most points lie on one wall facing the camera, any map
    at all fits them with a slope of nearly 0, as one constant depth. Depths are at most `far`."""
    uv, z = observed_points(model, image, tracks)
    if len(z) < MIN_POINTS:
        return None
    camera = model.cameras[image.camera_id]
    h, w = relative.shape

    def sample(q):
        p = camera.to_pixels(q) * [w / camera.width, h / camera.height] - 0.5
        return ndimage.map_coordinates(relative, [p[:, 1], p[:, 0]], order=1, mode="nearest")
    r = sample(uv)
    if depth_order(r, z) < MIN_ORDER:
        return None
    a, b = fit_inverse_depth(r[::2], z[::2])
    if not a > 0 or np.median(np.abs(1 / np.maximum(a * r[1::2] + b, 1 / far) / z[1::2] - 1)) > max_error:
        return None
    a, b = fit_inverse_depth(r, z)

    def depth(q):
        p = camera.to_pixels(q)
        inside = np.all((p > 0) & (p < [camera.width, camera.height]), axis=1)
        return np.where(inside, 1 / np.maximum(a * sample(q) + b, 1 / far), 0.0)
    return View(image.rotation, np.array(image.tvec), depth)


def seen_through(views: Iterable[View], points: np.ndarray, margin: float, threads: int = 8):
    """For each point, how many views see past it (it's nearer than margin times their depth there)
    and how many have a depth there."""
    past = np.zeros(len(points), np.uint16)
    seen = np.zeros(len(points), np.uint16)

    def one(view):
        # einsum, not @: numpy's matmul on macOS's Accelerate raises spurious FP warnings
        p = np.einsum("ij,nj->ni", view.rotation, points) + view.translation
        front = np.nonzero(p[:, 2] > 1e-6)[0]
        z = p[front, 2]
        q = p[front, :2] / z[:, None]
        # No camera sees wider than this, and a distortion model may fold far outside its image
        near_axis = np.all(np.abs(q) < 2.0, axis=1)
        front, z, q = front[near_axis], z[near_axis], q[near_axis]
        d = view.depth(q)
        return front[d > 0], front[z < margin * d]
    with ThreadPoolExecutor(threads) as pool:
        for has, beyond in pool.map(one, views):
            seen[has] += 1
            past[beyond] += 1
    return past, seen


def empty_space(model: colmap.Model, views: List[View], cells: int, margin: float, min_views: int,
                min_share: float) -> Grid:
    """The grid: over the box of the model points' 1st to 99th percentiles grown by a fifth of its
    diagonal on each side, in cells of a `cells`-th of that diagonal. A cell is empty when its
    centre is seen past by at least min_views views and min_share of those with a depth there,
    and no model point is in it or in the 26 cells around it."""
    xyz = model.points.xyz
    low, high = np.percentile(xyz, [1, 99], axis=0)
    diagonal = float(np.linalg.norm(high - low))
    size = diagonal / cells
    shape = np.ceil((high - low + 0.4 * diagonal) / size).astype(int)
    grid = Grid(np.zeros(shape[::-1], bool), low - 0.2 * diagonal, size)
    past, seen = seen_through(views, grid.centers(), margin)
    occupied = np.zeros_like(grid.empty)
    c = grid.cells(xyz)
    c = c[c[:, 0] >= 0]
    occupied[c[:, 2], c[:, 1], c[:, 0]] = True
    occupied = ndimage.binary_dilation(occupied, np.ones((3, 3, 3)))
    grid.empty = ((past >= min_views) & (past >= min_share * seen)).reshape(grid.empty.shape) & ~occupied
    return grid


def views_of(model: colmap.Model, names: Iterable[str], depths: Optional[str]) -> List[View]:
    """The named images' views: from <depths>/<name without extension>.npy, or, without depths,
    triangulated. Images without a usable depth are left out."""
    tracks = tracks_by_image(model)
    extent = np.percentile(model.points.xyz, [1, 99], axis=0)
    far = 2 * float(np.linalg.norm(extent[1] - extent[0]))
    by_name = {i.name: i for i in model.images.values()}

    def one(name):
        image = by_name[name]
        if depths is None:
            return triangulated_view(model, image, tracks)
        path = os.path.join(depths, os.path.splitext(name)[0] + ".npy")
        return mapped_view(model, image, tracks, np.load(path).astype(np.float32), far) if os.path.exists(path) else None
    with ThreadPoolExecutor(8) as pool:
        return [v for v in pool.map(one, names) if v is not None]
