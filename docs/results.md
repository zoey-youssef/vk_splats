# Results

Training runs on real scenes. Each is scored as the reference's `metrics.py` does, by
`tools/evaluate.py` ([building-and-testing.md](building-and-testing.md#evaluating-a-trained-scene)):
the held-out PSNR and SSIM of the trained PLY rendered by splat_render, with the mean over the test
views. No build outputs are committed. A run writes its PLY wherever `SPLAT_TRAIN_PLY` points
(here under `build/`), and the reproduction commands below rebuild everything.

## cs5330 (COLMAP, 748×748)

The scene is `colmap/colmap_exports3` with the images in `colmap/cs5330_dense_resized`: 46
cameras and 12,900 COLMAP points. Every 8th camera is held out, as the reference's `--eval` does:
views 0, 8, 16, 24, 32 and 40 (6 test, 40 train). The runs were done locally on MoltenVK (Apple
M4), with the reference's learning rates and densification schedule (from 500, every 100, until
15000; opacity reset every 3000). The SH degree rises every 1000 iterations.

| Run | `--max-screen-size` | Iterations | Wall time | Splats | Held-out PSNR | SSIM |
|---|---|---|---|---|---|---|
| validation | 0 | 500 | 15.5 s | 12,900 | 20.16 dB | 0.775 |
| 7k | 0 | 7,000 | 444 s | 400,000 (the cap) | 20.03 dB | 0.790 |
| 7k | 20 | 7,000 | 300 s | 327,505 | 20.41 dB | 0.782 |
| 30k | 0 | 30,000 | 2,533 s | 400,000 (the cap) | 19.97 dB | 0.770 |

- **Wall time**: the whole program run, including loading, the held-out evaluation and the PLY
  export.
- **validation** runs with `--validation` (validation and synchronization validation) and printed
  no validation message. It doesn't densify, because densification starts after iteration 500
  (so its `--max-screen-size` and `--max-splats` changed nothing: it ran with
  `--max-screen-size 0` and the default `--max-splats` 559,240, not the 400,000 of the
  reproduction below).
  An 800-iteration validated run with `--reset-interval 600` covers densification, the opacity
  reset, the size prunes and the tile-entry growth on this scene, and it was clean too.
  - The 7k and 30k runs run without validation.
- **7k, per view** (PSNR / SSIM, views 0, 8, 16, 24, 32, 40):
  - `--max-screen-size 0`: 22.99/0.853, 22.67/0.852, 18.69/0.762, 18.79/0.782, 20.40/0.760,
    16.64/0.733.
  - `--max-screen-size 20`: 23.48/0.849, 20.96/0.814, 19.01/0.755, 22.95/0.838, 20.04/0.732,
    16.04/0.703.
- **30k, per view** (`--max-screen-size 0`): 23.16/0.834, 22.24/0.833, 18.36/0.736,
  19.10/0.755, 20.33/0.735, 16.62/0.726. It scores slightly below the 7k run with the same
  settings: the training loss keeps falling (13.5 times, first epoch to last, against 8.1 at 7k)
  while the held-out views don't improve, so the extra iterations overfit the 40 training views.
  - Its frames peaked at 3,769,648 tile entries, past one backward chunk (3,145,728), so the
    training render ran in two chunk passes there ([architecture.md](architecture.md),
    "Capacity"). Seven iterations were skipped because their frame overflowed the entry
    capacity while it grew (six in the 7k runs).
- **Generalization**: the training views fit far better than the held-out ones. Training views
  1, 9 and 41 scored 32.7, 28.4 and 33.0 dB (SSIM 0.95, 0.93, 0.95) after the
  `--max-screen-size 0` 7k run (the one from before the last iteration stopped densifying, which
  added 50 splats at iteration 7000 that the fixed run doesn't; the held-out numbers above are the fixed runs').
  - Only 40 training views cover a cluttered room. The held-out view 40 sees regions (the door)
    that no training view shows well, so it scores lowest in every run.
- **Loss**: the training loss fell 8.1 times with `--max-screen-size 0` and 3.6 times with 20
  (first epoch to last).

### The last-iteration bug

The first 7k runs were scored before the fix in
[paper-conformance.md](paper-conformance.md) departure 17: iteration 7000 densified before being
scored.
- With `--max-screen-size 20`, that densification pruned 16,084 splats and added 18,811 untrained
  ones right before the evaluation, which scored 18.78 dB and SSIM 0.665.
  - That looked like the 20 px prune hurting this scene, but the fixed run scores 20.41 dB.
- With `--max-screen-size 0`, the 400k cap left only 50 additions at iteration 7000, so it
  scored 20.02 dB and SSIM 0.790, essentially the fixed run's numbers.

### Departures for this scene

- **`--max-splats 400000`**: the reference grows without a bound. These runs were planned when the
  training render's tile entries were capped at 3·2²⁰ = 3,145,728 per frame, because their
  gradients had to fit in one 128 MiB binding. Training now runs its backward pass in chunks of
  at most that many entries, up to 2²⁵ entries a frame (`--max-entries`;
  [architecture.md](architecture.md), "Capacity"), but the 30k run kept the 7k runs' cap so the
  two compare.
  - At the default `--max-splats` (559,240), the run failed around iteration 3000, at 463k
    splats, under the old cap.
  - At 400k, both 7k runs peaked at 3,018,775 entries, 96% of the old cap. Additions past 400k are
    dropped and counted (departure 14): 585,615 with `--max-screen-size 0`, and 62,093 with 20;
    1,439,166 in the 30k run.
- **`--max-screen-size`**: this is a choice, as [paper-conformance.md](paper-conformance.md)
  departure 12 explains. The reference's code effectively runs with 0, because its prune never
  fires, while 20 is what it was written to do. Both 7k runs are shown above.
  - 0 matches the reference's published behaviour, and it was chosen for the 30k run.
  - 20 prunes the large splats, which keeps the splat count and the time down. It scores slightly
    higher on PSNR and slightly lower on SSIM at 7k.
- **The 30k run** (`--max-screen-size 0`, `--max-splats 400000`) first failed just after
  iteration 9000, under the old cap: a frame needed 3,304,022 entries. The splats stop at 400k by
  about iteration 2700, but their footprints keep growing, and with 0 nothing prunes the large
  ones. With chunked backward passes the same run finished, peaking at 3,769,648 entries.

### Side by side

Each image is the photo on the left and the render on the right, for held-out views 8 and 40
after 7k iterations with each `--max-screen-size`, and after 30k with 0.

| 7k, `--max-screen-size 0` | 7k, `--max-screen-size 20` |
|---|---|
| ![view 8, 7k, 0](results/cs5330-7k-ms0-view8.png) | ![view 8, 7k, 20](results/cs5330-7k-ms20-view8.png) |
| ![view 40, 7k, 0](results/cs5330-7k-ms0-view40.png) | ![view 40, 7k, 20](results/cs5330-7k-ms20-view40.png) |

| 30k, `--max-screen-size 0` |
|---|
| ![view 8, 30k, 0](results/cs5330-30k-ms0-view8.png) |
| ![view 40, 30k, 0](results/cs5330-30k-ms0-view40.png) |

### Reproducing

From the repository root, with `.venv` made from `tools/requirements.txt`:

```
.venv/bin/python tools/convert.py colmap colmap/colmap_exports3 build/data/cs5330 \
    --images colmap/cs5330_dense_resized
SPLAT_TRAIN_PLY=build/cs5330/<name>/trained.ply build/splat_train/splat_train \
    $(.venv/bin/python tools/scene_args.py --train build/data/cs5330) \
    --max-splats 400000 --max-screen-size 0 --iterations 7000 --frames 7064
.venv/bin/python tools/evaluate.py build/data/cs5330 build/cs5330/<name>/trained.ply \
    build/splat_render/splat_render build/cs5330/<name>/eval --frames 16 --side-by-side 8 40
```

The 30k run passes `--iterations 30000 --frames 30064`, and the 500-iteration run adds
`--validation`. Pass `tools/evaluate.py` the training run's
`--background` if it wasn't 0, its default; these runs used 0.

The trained PLY is in the INRIA 3DGS format ([data-format.md](data-format.md)), so third-party
viewers that read that format show it. Examples are SuperSplat (in the browser) and the
reference's SIBR viewer.

## A phone capture of a room

A room filmed on a phone, as 464 video frames COLMAP registered (137,595 points): 406 to train on
and 58 held out (test). Its walls are plain, it was filmed from a path along them, and its exposure
changes as it goes. The held-out views are near the path, so they hardly show what fills the middle
of the room. These runs are judged by three numbers:

- **Corrected PSNR**: the held-out PSNR after the gain and offset a channel that fit each render
  to its photo best. A model has one exposure and a photo its own, so the raw PSNR compares the
  exposures too. The fit uses the photo, so this number only compares runs.
- **Raw PSNR**: as the runs above.
- **Haze**: of what blends into 12 fixed views from the middle of the room, the share that comes from
  splats in space the held-out photos saw past. It uses `tools/splatdata/empty_space.py`'s grid from
  those photos' monocular depths (one view enough), which neither trained nor pruned the model. But
  the pruning grid comes from the same depth network and fit, so a mistake it repeats across photos
  escapes the measure, which favours the rows pruned by monocular depths over the points'.

### What each option does

7,000 iterations at 540×960, `--max-splats 559240 --max-screen-size 0 --densify-until 5000`, 350 views
to train on and 56 validation views, apart from the test views. Each row adds to the one it names.

| Run | Splats | Raw PSNR | Corrected PSNR | Haze |
|---|---|---|---|---|
| A: base, `--densify-threshold 0.0005` | 559,240 | 24.23 dB | 25.17 dB | 26.4 % |
| A + `--empty-space`, the points' depths | 555,112 | 23.54 dB | 24.94 dB | 12.3 % |
| B: A + `--empty-space`, monocular depths | 554,787 | 23.62 dB | 25.12 dB | 2.7 % |
| A + `--exposure-lr 0.01` | 559,240 | 22.89 dB | 26.25 dB | 20.3 % |
| C: B + `--exposure-lr 0.01` | 554,996 | 22.51 dB | 26.07 dB | 2.5 % |
| C, `--max-splats 1000000` | 992,665 | 22.72 dB | 26.46 dB | 2.9 % |
| D: C, threshold 0.001 | 479,945 | 22.49 dB | 26.15 dB | 3.8 % |
| E: D without opacity resets (`--reset-interval 100000`) | 514,207 | 22.96 dB | 26.67 dB | 1.2 % |
| E without `--empty-space` | 516,215 | 22.89 dB | 26.50 dB | 16.3 % |
| E + `--opacity-reg 0.01` | 413,853 | 22.94 dB | 26.47 dB | 0.9 % |
| F: E, threshold 0.0007 | 558,561 | 23.13 dB | 26.77 dB | 5.7 % |
| **G: F + `--opacity-reg 0.01`** | 551,278 | 22.99 dB | **26.79 dB** | **0.6 %** |
| G, `--max-splats 1000000` | 605,908 | 22.94 dB | 26.72 dB | - |
| C + `--opacity-reg 0.01`, with the resets (now refused) | 374,522 | 17.47 dB | 21.22 dB | 1.7 % |

- Each row is one run, so differences of 0.1 dB or so may be chance.
- **The cap**: with A's threshold it cost 0.4 dB (C against C at 1,000,000). A run at the cap drops
  additions by their place in the buffer, not their gradient, so a higher threshold, which reaches the
  cap late or never, does better. With G's settings the cap costs nothing at this size: given room for
  1,000,000, the run used 605,908 and scored no more.
- **A limit on the splats' scale** was tried and dropped: pruning past 0.1, 0.25 and 0.5 × the extent
  scored 25.49, 26.29 and 26.55 dB against G's 26.79, and left holes in the plain walls, which large
  splats make.

### The full run

G's settings at 720×1280 for 30,000 iterations, densifying until 12,000 with threshold 0.0008, on all 406
views (2,091 s on an M4, 9.1 GB peak footprint, with `--validation` and no message). Then the 52 splats
longer than the scene's extent (6.56) were removed from the PLY by hand, since a few of them, opaque,
veiled one of the 12 views; it cost 0.09 dB. Runs 1 and 2 are earlier ones without these options: run 1
from 221 other frames, run 2 from these, pruned once along the points' sight lines and refined.
Scores are over the 53 test views that all three held out.

| Run | Splats | Raw PSNR | Corrected PSNR | Worst tenth | Corrected SSIM | Haze |
|---|---|---|---|---|---|---|
| Run 1 | 559,240 | 26.02 dB | 27.23 dB | 20.22 dB | 0.9125 | 26.8 % |
| Run 2 | 507,611 | 26.01 dB | 27.51 dB | 20.08 dB | 0.9184 | 20.1 % |
| This run, as trained | 532,637 | 22.83 dB | 28.68 dB | 22.88 dB | 0.9212 | 4.4 % |
| This run, 52 splats removed | 532,585 | 22.67 dB | 28.59 dB | 22.72 dB | 0.9211 | 5.4 % |

- **The raw PSNR falls by 3 dB**: the model has one exposure, between the photos', so a photo taken
  darker is rendered brighter, and what was just below white in it (a sunlit door) clips.
- The run reached the cap (764,071 additions dropped), so at this size the cap may still cost something;
  no larger run was made.
- What few frames saw is still blurred: the curtain by the window, and the top of the monitor.

- These runs' grids were made before `tools/empty_space.py` dropped the depth maps that hardly order
  their points by depth. It now drops 3 more of the 406, and about 1 % of the empty cells differ; the
  runs weren't repeated.

The capture isn't published. The commands, with `<depths>` any monocular network's relative inverse
depths (here Depth Anything V2 Small; [data-format.md](data-format.md#emptybin)):

```
.venv/bin/python tools/empty_space.py <model> <scene> --depths <depths>
SPLAT_TRAIN_PLY=<out>.ply build/splat_train/splat_train \
    $(.venv/bin/python tools/scene_args.py --train <scene>) --empty-space <scene>/empty.bin \
    --max-splats 559240 --max-screen-size 0 --initial-entries 8388608 --iterations 30000 --frames 30200 \
    --densify-until 12000 --densify-threshold 0.0008 --exposure-lr 0.01 --opacity-reg 0.01 \
    --reset-interval 100000
```

## The published scene

The web viewer's scene is the cs5330 7k run with `--max-screen-size 20` above (327,505 splats,
20.41 dB held out), encoded with the web preset. Its files are the assets of the GitHub release
`scene-cs5330-7k-ms20-v1`, tagged at the commit that added this section, and the site pins them by
sha256. The release also carries a test fixture: S3's splats (`programs/splat_render/golden/s3`)
in the full preset, as `programs/splat_view/test-page.sh` builds them.

| File | Bytes | sha256 |
|---|---|---|
| `scene.stream` | 26,200,832 | `39a1f6868c0e8874abded78a047d66b051f5143cf2bfbe5ebbdd172750a9672a` |
| `cameras.bin` | 5,152 (46 cameras) | `342890c4f80987fe9f695ff493f79e6bb50c9bd9a7238a2699c939ee9a3d4411` |
| `fixture.stream` | 472,432 (2,000 splats) | `7abbd882490cef8c84ccafabad0c18878f58c2101ab8519c97684b8bc7857f56` |
| `fixture-cameras.bin` | 2,800 (S3's `cameras.bin`) | `ba05dafa480cdae1fb3a80d37bf8e22329863e8401ca537aec7e14e272cbd843` |

- **The stream**: header version 1, 327,505 splats, SH degree 3, 80 B a splat. The header and the
  base records (32 B a splat) take the first 10,480,592 B, enough for the first view; the SH
  records (48 B a splat) are the other 15,720,240 B
  ([data-format.md](data-format.md#stream-files)).
- **The start view** is camera 34 of `cameras.bin`, a training view (29.27 dB against its photo
  at 748×748): `--cameras cameras.bin --camera 34`. The page draws it at `--size 1280x720`:
  `fitCamera` keeps the square camera's vertical field of view and shows more on each side
  ([architecture.md](architecture.md#splat_view)).
- **The converter's report** (the web preset, `tools/stream-configs/web.json`, unchanged):

```
scene.stream: 327505 splats, SH degree 3, 80 B per splat (base 32, SH 48): 26200832 B, the SH records from byte 10480592
  group     encoding  max error  activated  (of)         range
  position  f32               0          0  value        -
  scale     f16         0.00781    0.00017  exp          -
  rotation  u8          0.00392     0.0148  angle (rad)  explicit [-1, 1]
  opacity   u8           0.0446     0.0111  sigmoid      data [-5.542, 17.21]
  dc        f16         0.00193    0.00193  value        -
  sh        u8          0.00211    0.00211  value        data [-0.5053, 0.5695]
```

The files were made at 2a9dd6c from the repository root, with `.venv` made from
`tools/requirements.txt`, after `make native && make all PYTHON=.venv/bin/python`; `<ply>` is the
trained PLY of the 7k `--max-screen-size 20` run ([Reproducing](#reproducing) with
`--max-screen-size 20`) and `<out>` the output directory:

```
.venv/bin/python tools/convert.py colmap colmap/colmap_exports3 build/data/cs5330 \
    --images colmap/cs5330_dense_resized
cp build/data/cs5330/cameras.bin <out>/cameras.bin
.venv/bin/python tools/convert.py stream <ply> <out> --config tools/stream-configs/web.json \
    --cameras <out>/cameras.bin
```

and the fixture, renamed to `fixture.stream` and `fixture-cameras.bin` afterwards:

```
.venv/bin/python tools/convert.py stream programs/splat_render/golden/s3/splats.bin <fx> \
    --config tools/stream-configs/full.json --cameras programs/splat_render/golden/s3/cameras.bin
```

The native viewer draws the start view with `build/splat_view/splat_view <out>/scene.stream
--cameras <out>/cameras.bin --camera 34 --size 1280x720 --frames 64 --capture view-34.png
--validation`, which prints no validation message; at the default `--stream-words` the scene is
whole by frame 7. How the viewer's render compares with splat_render's on this scene is in
[paper-conformance.md](paper-conformance.md#the-viewer-on-a-real-scene).

**A new release for a new format.** The viewer refuses a stream whose header `version` it
doesn't know (`checkStreamHeader`), and the site checks the files by sha256, so a release's files
are never replaced. A change to the stream format (a new `version`), or a new scene or encoding,
is published as a new release with a new tag (`scene-cs5330-7k-ms20-v2`, or a new scene's name),
and the site moves to it by updating its pinned tag and sha256s (and its viewer, in the same
change, when the format changed).
