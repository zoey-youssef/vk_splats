#!/bin/sh
# splat_train's regression test, headless with validation: test.sh <binary> <output dir>. It gives
# the committed S3 scene (programs/splat_render/golden/s3) its ground truth with splat_render
# (make_synthetic.py render-gt, the same build as <binary>: native, or the web build for a .js),
# with SH degree 0: 22 training views can't pin down the random degree-3 colours well enough for
# the held-out views in a short run. Two main runs, at 128x128 (and the 160x96 view) with the
# reference's learning rates and densification schedule (from 500, every 100, the screen-space
# prune at the reference's intended 20 px) but densifying until 1500 only, so that each run ends
# with a few hundred plain Adam steps (as the reference's 15000 of 30000: a run ending on a
# densification scores fresh, untrained clones and halves), each checked by
# check.py (the held-out PSNR, the training loss's fall (first epoch to last), nothing NaN,
# the splats in use within --max-splats and the exported PLY, rendered again by splat_render from
# each held-out camera, scoring what splat_train reported):
#   - perturb: the splats perturbed (make_synthetic.py perturb, seed 0), fitted back for 2000
#     iterations, the SH degree rising every 500, with the opacity reset every 900 (so at 900,
#     and the size prunes after 900). Densification fills --max-splats 4096 by iteration 800, so
#     later additions are dropped (the overflow). It passes at a held-out PSNR within 0.5 dB of
#     the native builds' (native_perturb_psnr: 35.94 on lavapipe, 35.91 on MoltenVK; the web's
#     35.89 on lavapipe, 35.86 on Metal; the start is 20), so it is also the web's parity check
#     (docs/web.md#training-on-the-web); a native build also fails more than 1 dB above it, so
#     the reference can't go stale by more. It also needs a loss falling 8 times (34.0). The tile
#     entries' capacity starts at 256, so the first iterations overflow and grow it: check.py
#     requires skipped iterations (8 here), which covers Adam's skip, Record's -1 and their report;
#   - sparse: initialized as the converter initializes COLMAP points from a tenth of the splats'
#     positions (make_synthetic.py sparse, seed 0: 200 splats), trained for 1800 iterations with
#     --max-splats 12288; densification must grow the splats (it reached 11470 of the 12288 on lavapipe) and the
#     held-out PSNR reach 28 dB (37.0 on MoltenVK; a run ending on a reset scores about 13). Its
#     PSNR swings by up to 0.7 dB with the least change to its inputs (docs/web.md#training-on-the-web),
#     so one run can't hold it within 0.5 dB of native, and it isn't held to that.
#   - last: from perturb's start, 300 iterations densifying from 100 with --reset-interval 300, so
#     iteration 200 densifies and the last, 300, would densify and reset if it weren't the last:
#     the reference scores and saves an iteration before its densification and reset. It must
#     densify once and score 22 dB (26.7 on MoltenVK, lavapipe and the web, the loss falling 3.3
#     times; a reset on the last iteration scored 13.3);
#   - chunks: the perturb start trained for 300 iterations (densifying at 100 and 200, the opacity
#     reset at 200) twice, the backward pass in one chunk and in chunks of 997 entries (frames
#     need up to about 12000: a dozen chunks, of 41 the graph holds at --max-entries 40000); the
#     PLYs must be the same, byte for byte. The capacity starts above what any frame needs: when a
#     growth lands depends on the counts' readback, so runs that grow aren't the same bit for bit;
#   - cut: a run whose --frames end it before its --iterations must say at which iteration, score
#     the held-out views, write its PLY and fail; and the PLY must be, byte for byte, a run of that
#     many iterations' (the schedules don't depend on where the run was cut);
#   - cap: the splats' capacity doesn't change what they train to: cut's whole run again (it
#     densifies once) with --max-splats 600000, more than a 128 MiB binding holds, must write the
#     same PLY as with 4096; where the device binds no more (lavapipe, WebGPU's defaults), it must
#     refuse, naming the limit;
#   - empty: --empty-space with a grid that calls half the scene's box empty, 101 iterations
#     densifying until 50: it must densify at 25 and prune alone at 50, 75 and 100, and leave under
#     1 % of the splats in empty cells (they move one step after the last prune), where cut's whole
#     run, without the grid, leaves over 10 %; a file that isn't a grid must be refused;
#   - exposure: the true splats, with each training image's channels scaled by its own gains, 0.75
#     to 1.25 (the held-out ones' untouched), trained for 100 iterations with and without
#     --exposure-lr 0.1: the gains it reports must spread past 0.9 and 1.1, with each channel's mean
#     within 0.04 of the true one's, and it must score at least 2 dB more on the held-out views
#     (45.07 against 40.45 on MoltenVK);
#   - opacity-reg: chunks' start with 500 faint splats added so far away that hardly a view has
#     one, trained for 80 iterations (pruning but adding none: --densify-threshold 1):
#     --opacity-reg 0.01 must leave at most 25 of them (3 on MoltenVK), where without it at least
#     450 stay, within 1 dB of its held-out PSNR; with an opacity reset before --densify-until, by
#     the interval or a white background's, it must be refused;
#   - max-entries: a run whose frames need more than --max-entries 1000 must fail, saying so.
# perturb and sparse train on (1 - 0.2) L1 + 0.2 D-SSIM (--lambda-dssim's default); on L1 alone they scored 35.9
# and 32.9 dB, the loss falling 16.3 and 8.8 times.
# Each run prints its PSNR and splat count, so a CI log shows the margins.
# $PYTHON (python3 by default) needs numpy and Pillow.
set -eu
binary=$1
out=$2
python=${PYTHON:-python3}
here=$(dirname "$0")
# splat_render's build beside this one: build/splat_train/splat_train or
# build/web/splat_train/splat_train.zgal.main.js
renderer=$(printf '%s\n' "$binary" | sed 's/splat_train/splat_render/g')

rm -rf "$out"
mkdir -p "$out"

program() {  # the native binary, or the web build under Node
    case $binary in
        *.js) "${NODE:-node}" "$binary" "$@" ;;
        *) "$binary" "$@" ;;
    esac
}

fail() {
    [ -n "${log:-}" ] && [ -f "$log" ] && cat "$log"
    echo "splat_train: FAILED, $1"
    exit 1
}

cp -R programs/splat_render/golden/s3 "$out/gt"
"$python" tools/make_synthetic.py render-gt "$out/gt" "$renderer" --validation --sh-degree 0 ||
    fail "rendering the ground truth"

train() {  # train <name> <make_synthetic.py command> <iterations> <check.py arguments> -- <splat_train arguments>
    name=$1
    command=$2
    iterations=$3
    shift 3
    dir="$out/$name"
    log="$dir/train.log"
    mkdir -p "$dir"
    ln -s ../gt "$dir/gt"
    "$python" tools/make_synthetic.py "$command" "$out/gt" "$dir/start" --seed 0 > /dev/null ||
        fail "making the $name start"
    checks=
    while [ "$1" != -- ]; do checks="$checks $1"; shift; done
    shift
    # The loading frames, the iterations, the held-out views and the readback's latency
    # shellcheck disable=SC2046 # the arguments are words without spaces
    SPLAT_TRAIN_PLY="$dir/trained.ply" program --validation --frames $((iterations + 64)) \
        $("$python" tools/scene_args.py --train "$dir/start") --iterations "$iterations" --sh-interval 500 \
        "$@" > "$log" 2>&1 || fail "the $name run exited with $?"
    grep -e 'held-out PSNR' -e 'splats in use' "$log"
    # shellcheck disable=SC2086 # the check's arguments are words without spaces
    "$python" "$here/check.py" "$dir" "$renderer" $checks || fail "the $name check"
}

# perturb's held-out PSNR on the native builds; every build must come within 0.5 dB of it. Update
# it (from CI's native log) when a change to training moves it: a native build fails more than
# 1 dB above it (test.sh's seed scores within 0.05 dB of it on lavapipe and MoltenVK), so the
# reference, and the web's bound with it, can't fall more than 1 dB behind native. The web isn't
# bounded above.
native_perturb_psnr=35.9
offset() { LC_ALL=C awk -v p="$native_perturb_psnr" -v d="$1" 'BEGIN { printf "%.2f", p + d }'; }
case $binary in
    *.js) ceiling= ;;
    *) ceiling="--max-psnr $(offset 1.0)" ;;
esac
# shellcheck disable=SC2086 # the ceiling is no word or two, split on purpose
train perturb perturb 2000 --min-psnr "$(offset -0.5)" $ceiling --min-ratio 8 --min-skipped 1 -- \
    --initial-entries 256 --max-splats 4096 --max-screen-size 20 --reset-interval 900 \
    --densify-until 1500
train sparse sparse 1800 --min-psnr 28 --min-ratio 5 --min-skipped 0 --grow -- \
    --max-splats 12288 --max-screen-size 20 --densify-until 1500 --sh-degree 0
train last perturb 300 --min-psnr 22 --min-ratio 2 --min-skipped 0 --densifications 1 -- \
    --max-splats 4096 --max-screen-size 20 --densify-from 100 --reset-interval 300

# The backward pass in chunks trains the same splats, bit for bit, as in one
dir="$out/chunks"
mkdir -p "$dir"
"$python" tools/make_synthetic.py perturb "$out/gt" "$dir/start" --seed 0 > /dev/null || fail "making the chunks start"
for chunks in one many; do
    log="$dir/$chunks.log"
    case $chunks in
        one) extra= ;;
        *) extra="--max-entries 40000 --chunk-entries 997" ;;
    esac
    # shellcheck disable=SC2046,SC2086 # the arguments are words without spaces
    SPLAT_TRAIN_PLY="$dir/$chunks.ply" program --validation --frames 364 \
        $("$python" tools/scene_args.py --train "$dir/start") --iterations 300 --sh-interval 100 \
        --initial-entries 20000 --max-splats 4096 --max-screen-size 20 --densify-from 100 \
        --densify-interval 100 --reset-interval 200 --densify-until 300 $extra > "$log" 2>&1 ||
        fail "the chunks run ($chunks) exited with $?"
done
log=
cmp -s "$dir/one.ply" "$dir/many.ply" || fail "training in chunks of 997 entries differs from one chunk"
echo "splat_train: chunks of 997 entries train the same splats as one chunk"

# A run --frames cuts short fails, but writes the PLY a run of the iterations it reached writes. The
# capacity starts above what any frame needs, as in chunks.
dir="$out/cut"
mkdir -p "$dir"
cut_run() {  # cut_run <name> <splat_train arguments>: trains into $dir/<name>.ply, its log $dir/<name>.log
    name=$1
    shift
    # shellcheck disable=SC2046 # the arguments are words without spaces
    SPLAT_TRAIN_PLY="$dir/$name.ply" program --validation $("$python" tools/scene_args.py --train "$out/chunks/start") \
        --initial-entries 20000 --max-splats 4096 --max-screen-size 20 --sh-interval 25 --densify-from 25 \
        --densify-interval 25 "$@" > "$dir/$name.log" 2>&1
}
log="$dir/short.log"
if cut_run short --iterations 1000 --frames 97; then fail "a run cut short by --frames exited with 0"; fi
reached=$(sed -n 's/.*--frames 97 ended training at iteration \([0-9]*\) of 1000.*/\1/p' "$log")
[ -n "$reached" ] || fail "a run cut short by --frames didn't say where"
[ "$reached" -gt 55 ] || fail "--frames 97 ended training at iteration $reached"
grep -q 'held-out PSNR' "$log" || fail "a run cut short by --frames didn't score the held-out views"
log="$dir/whole.log"
cut_run whole --iterations "$reached" --frames 160 || fail "the run of $reached iterations exited with $?"
log=
cmp -s "$dir/short.ply" "$dir/whole.ply" || fail "the run cut at iteration $reached wrote another PLY than a run of $reached"
echo "splat_train: a run --frames cut at iteration $reached wrote the PLY of a run of $reached iterations"

# Past 559240 splats the buffers need more than a 128 MiB binding: the same training as the run
# just made with 4096, or a refusal
log="$dir/cap.log"
status=0
cut_run cap --iterations "$reached" --frames 160 --max-splats 600000 || status=$?
if grep -q -- "--max-splats 600000 is more than this device can bind" "$log"; then
    [ "$status" -ne 0 ] || fail "a refused --max-splats exited with 0"
    echo "splat_train: --max-splats 600000 is refused on this device"
else
    [ "$status" -eq 0 ] || fail "the run with --max-splats 600000 exited with $status"
    grep -q ', 1 densifications, 0 additions dropped' "$log" || fail "the run with --max-splats 600000 didn't densify within it"
    cmp -s "$dir/whole.ply" "$dir/cap.ply" || fail "--max-splats 600000 trains other splats than 4096"
    echo "splat_train: --max-splats 600000 trains the same splats as 4096"
fi
log=

# The empty-space prune, with the densification and after it
dir="$out/empty"
mkdir -p "$dir"
grid() {  # grid make <file> | grid share <file> <ply>: the grid, and the share of a PLY's splats in it
    "$python" -c "
import sys; sys.path.insert(0, 'tools')
import numpy as np
from splatdata import empty_space, splats
if sys.argv[1] == 'make':
    start = splats.from_std430(open(sys.argv[3], 'rb').read()).position.astype(float)
    low, high = start.min(0) - 1, start.max(0) + 1
    size = float(np.max(high - low) / 16)
    cells = np.ones(np.ceil((high - low) / size).astype(int)[::-1], bool)
    cells[:, :, :cells.shape[2] // 2] = False
    open(sys.argv[2], 'wb').write(empty_space.to_bytes(empty_space.Grid(cells, low, size)))
else:
    inside = empty_space.from_bytes(open(sys.argv[2], 'rb').read()).contains(splats.read_ply(sys.argv[3]).position.astype(float))
    print(int(1000 * inside.mean()))" "$@"
}
empty_run() {  # empty_run <name> <grid>
    # shellcheck disable=SC2046 # the arguments are words without spaces
    SPLAT_TRAIN_PLY="$dir/$1.ply" program --validation --frames 165 \
        $("$python" tools/scene_args.py --train "$out/chunks/start") --iterations 101 --initial-entries 20000 \
        --max-splats 4096 --max-screen-size 20 --densify-from 20 --densify-interval 25 --densify-until 50 \
        --empty-space "$2" > "$dir/$1.log" 2>&1
}
grid make "$dir/empty.bin" "$out/chunks/start/splats.bin" || fail "making the empty-space grid"
log="$dir/with.log"
empty_run with "$dir/empty.bin" || fail "the run with --empty-space exited with $?"
grep -q ', 4 densifications,' "$log" || fail "the run with --empty-space didn't densify once and prune three times"
grep -q 'densification 4: .* pruned, 0 added' "$log" || fail "a prune after --densify-until added splats"
with=$(grid share "$dir/empty.bin" "$dir/with.ply")
without=$(grid share "$dir/empty.bin" "$out/cut/whole.ply")
if [ "$with" -ge 10 ] || [ "$without" -le 100 ]; then
    fail "$with per mille of the splats are in empty space with --empty-space, $without without"
fi
log="$dir/refused.log"
if empty_run refused "$out/chunks/start/splats.bin"; then fail "a file that isn't a grid was accepted"; fi
grep -q "isn't a grid" "$log" || fail "a file that isn't a grid wasn't refused by name"
log=
echo "splat_train: --empty-space leaves $with per mille of the splats in empty space ($without without it)"

# Per-image exposure: the training images' gains differ, the held-out images have none, and the
# splats start as the ones that made them, so only the exposures are off
dir="$out/exposure"
mkdir -p "$dir"
cp -R "$out/chunks/start" "$dir/start"
cp "$out/gt/splats.bin" "$dir/start/splats.bin"
"$python" -c "
import json, sys
import numpy as np
scene = sys.argv[1]
manifest = json.load(open(scene + '/manifest.json'))
pixels = np.fromfile(scene + '/images_0.bin', np.uint8).reshape(-1, 4)
gains = np.random.default_rng(0).uniform(0.75, 1.25, (len(manifest['cameras']), 3))
for k in manifest['train']:
    c = manifest['cameras'][k]
    image = pixels[c['pixelOffset']:][:c['width'] * c['height'], :3]
    image[:] = np.clip(np.rint(image * gains[k]), 0, 255)
pixels.tofile(scene + '/images_0.bin')
g = gains[manifest['train']]
print(g.min(), g.max(), *g.mean(0))" "$dir/start" > "$dir/gains.txt" || fail "scaling the training images"
for lr in 0 0.1; do
    log="$dir/$lr.log"
    # shellcheck disable=SC2046 # the arguments are words without spaces
    SPLAT_TRAIN_PLY="$dir/$lr.ply" program --validation --frames 164 $("$python" tools/scene_args.py --train "$dir/start") \
        --iterations 100 --initial-entries 20000 --max-splats 4096 --max-screen-size 20 --sh-degree 0 \
        --densify-until 0 --exposure-lr "$lr" > "$log" 2>&1 || fail "the run with --exposure-lr $lr exited with $?"
done
psnr() { sed -n 's/.*held-out PSNR \([0-9.]*\) dB.*/\1/p' "$dir/$1.log"; }
grep 'exposure gains' "$log" || fail "the run with --exposure-lr didn't report its gains"
sed -n 's/.*exposure gains \([0-9.]*\) to \([0-9.]*\), mean \([0-9. ]*\)(.*/\1 \2 \3/p' "$log" | cat "$dir/gains.txt" - |
    LC_ALL=C awk 'NR == 1 { split($0, t) } NR == 2 { n = NF; for (k = 3; k <= 5; k++) if ($k - t[k] > 0.04 || t[k] - $k > 0.04) bad = 1
                                          if ($1 > 0.9 || $2 < 1.1) bad = 1 }
                  END { exit !(n == 5 && !bad) }' || fail "the gains learned aren't near the true ones: $(cat "$dir/gains.txt")"
LC_ALL=C awk -v with="$(psnr 0.1)" -v without="$(psnr 0)" 'BEGIN { exit !(with >= without + 2) }' ||
    fail "the held-out PSNR is $(psnr 0.1) dB with --exposure-lr, $(psnr 0) without"
log=
echo "splat_train: images of different exposures score $(psnr 0.1) dB held out with --exposure-lr, $(psnr 0) without"

# The opacity regularisation: splats the images don't need fade and are pruned
dir="$out/opacity-reg"
mkdir -p "$dir"
cp -R "$out/chunks/start" "$dir/start"
"$python" -c "
import json, sys
import numpy as np
scene = sys.argv[1]
manifest = json.load(open(scene + '/manifest.json'))
splats = np.fromfile(scene + '/splats.bin', '<f4').reshape(manifest['splatCount'], -1)
unneeded = splats[:500].copy()
unneeded[:, 0] += 1000  # the position's x: far away, hardly in a view
unneeded[:, 3] = np.log(0.01 / 0.99)  # the opacity's logit: 0.01, twice what is pruned
np.concatenate([splats, unneeded]).tofile(scene + '/splats.bin')
manifest['splatCount'] += 500
json.dump(manifest, open(scene + '/manifest.json', 'w'))" "$dir/start" || fail "adding unneeded splats"
regularised() {  # regularised <weight> <reset interval> <more arguments, or an empty word>
    # shellcheck disable=SC2046,SC2086 # the arguments are words without spaces
    SPLAT_TRAIN_PLY="$dir/$1.ply" program --validation --frames 144 $("$python" tools/scene_args.py --train "$dir/start") \
        --iterations 80 --initial-entries 20000 --max-splats 4096 --max-screen-size 20 --sh-degree 0 \
        --densify-from 10 --densify-interval 25 --densify-until 80 --densify-threshold 1 \
        --reset-interval "$2" --opacity-reg "$1" $3 > "$dir/$1.log" 2>&1
}
for weight in 0 0.01; do
    log="$dir/$weight.log"
    regularised "$weight" 80 "" || fail "the run with --opacity-reg $weight exited with $?"
done
unneeded() {  # unneeded <weight>: how many of the 500 the PLY still has
    "$python" -c "
import sys
sys.path.insert(0, 'tools')
from splatdata import splats
print(int((splats.read_ply(sys.argv[1]).position[:, 0] > 500).sum()))" "$dir/$1.ply"
}
with="$(unneeded 0.01)" without="$(unneeded 0)"
if [ "$with" -gt 25 ] || [ "$without" -lt 450 ]; then
    fail "--opacity-reg leaves $with of 500 unneeded splats, and $without without it"
fi
LC_ALL=C awk -v p="$(psnr 0.01)" -v p0="$(psnr 0)" 'BEGIN { exit !(p > p0 - 1) }' ||
    fail "the held-out PSNR is $(psnr 0.01) dB with --opacity-reg, $(psnr 0) without"
echo "splat_train: --opacity-reg leaves $with of 500 unneeded splats, against $without without it ($(psnr 0.01) dB held out, $(psnr 0) without it)"
log="$dir/0.02.log"
for resets in "79" "80 --background 1"; do  # by the interval, and a white background's at --densify-from
    # shellcheck disable=SC2086 # the interval and the other arguments are words
    set -- $resets
    if regularised 0.02 "$1" "${2:-} ${3:-}" || ! grep -q "FAILED, --opacity-reg with an opacity reset" "$log"; then
        fail "--opacity-reg with an opacity reset (--reset-interval $resets) wasn't refused"
    fi
done
log=

# A frame needing more than --max-entries fails the run, naming the cap
dir="$out/max-entries"
mkdir -p "$dir"
log="$dir/train.log"
# shellcheck disable=SC2046 # the arguments are words without spaces
if program --validation --frames 84 $("$python" tools/scene_args.py --train "$out/chunks/start") \
        --iterations 20 --initial-entries 256 --max-entries 1000 --max-splats 4096 --max-screen-size 20 > "$log" 2>&1 ||
        ! grep -q "tile entries, more than --max-entries 1000" "$log"; then
    fail "a frame past --max-entries didn't fail the run"
fi
echo "splat_train: a frame past --max-entries fails the run"
