# Checked offline EPIC RGB for E3A

Use the same checkout, Python environment, EPIC roots, optional verified frame
mapping and experiment during preparation and training. Keep the original MP4s.
The dataset uses their metadata to build the exact window plan. Do not point
EPIC_RGB_ROOT at this cache or mix these images with VISOR annotations.

```bash
export E3A_EPIC_FRAMES=/data2/gaojia/datasets/E3A_CACHE/epic_frames
export E3A_JPEG_QUALITY=95
python -u tools/prepare_epic_frames.py --mode auto --workers 4 --reserve-gib 180
```

The default experiment is epic_v31. Plan mode only counts frames. Pilot mode
extracts up to four early windows from each of six seeded videos. It times
direct MP4, checked JPEG and a temporary hot uncompressed NPZ on the same
filesystem. JPEG is lossy. The report includes median absolute RGB error on
the 0–255 scale. This is a reader benchmark, not end-to-end training speed.
Auto mode proceeds only if median JPEG latency beats direct video and projected
size times 1.25 fits above the reserve. The reserve allows for EntitySeg and
checkpoints. Build mode skips the pilot but still checks space while writing.
Partial runs may count existing JPEGs again in auto estimates. Inspect free
space before using build mode.

Frames are numbered from one using the existing observation windows. Each
requested frame must match the OpenCV FFmpeg position and PTS in frame
periods. PTS is measured relative to the first decoded frame of each file, including
for checked random seeks. A fixed timestamp origin does not change frame IDs.
Both PTS and POS_MSEC may start above zero. Each uses its own origin.
When both clocks repeat their initial timestamp at one frame period,
a fresh sequential probe requires pictures 2 through 8 to follow the nominal
grid. Only then can picture 1 share picture 2's timestamp. Frame indices
still advance independently. The probe never drops or renumbers a picture.
Sequential extraction checks the initial eight frames up to the last requested
frame and all requested frames. Timestamp jumps, invalid
positions and variable-rate streams can still be rejected. For each complete
video, first, seeded random and last windows are cross-checked by comparing
pre-JPEG RGB hashes from sequential decoding to independent MP4 seeks.
Only fitted content is encoded. The original letterbox placement is restored
when reading. Each read checks JPEG bytes against the index. The source path,
size, mtime, canvas, quality and OpenCV version identify the cache. New frame
schedules reuse exact matches. JPEG files and index updates are atomic.
Rerun to repair invalid entries and resume from published entries.

Check the JSON report in the root and wait for Ready before strict training.
A failed pilot video is recorded in pilot_excluded. Up to twelve replacement
videos are tried. All videos are checked again in the full run. A failed video
is marked unverified, so its offline cache cannot be read for training until
a successful full check. Other videos can finish. The final command fails
if any video remains unverified. Disk write and space errors are fatal.
Missing or shifted frames are never filled with adjacent frames. A broken
stream can leave the remaining suffix unavailable. The tool reports those
frame numbers and exits unsuccessfully. Repair the source and rerun.
The checks preserve E3A's existing timing, not the correctness of external
annotation mappings.

```bash
E3A_EPIC_STRICT=1 CUDA_VISIBLE_DEVICES=0,1 E3A_BATCH=2 E3A_WORKERS=3 \
  E3A_INIT=outputs/epic_v22_bs4/last.pt bash tools/train_v31.sh
```

With E3A_EPIC_FRAMES set, EPIC skips NPZ entirely. Strict mode rejects missing
or corrupt JPEGs. Without strict mode the full window falls back to checked
MP4 and the existing decode-error policy applies. Unset E3A_EPIC_FRAMES to
restore original NPZ behavior. Neither path deletes old caches or archives.

## Independent decode and recovery

Wait for existing writers to exit. In the same E3A environment, run

```bash
python -m pip install av
python -u tools/prepare_epic_frames.py --mode build --decoder pyav --workers 4 --reserve-gib 180
```

This rechecks every planned video. PyAV decodes the first video stream in
presentation order through the last requested frame. Each original PTS must
land exactly on the frame grid relative to the stream start. The candidate
interval is the average period rounded once to a whole stream tick (for
example 1001 ticks at 1/60000). Sequential decoding and seeks share this
interval. No decoded PTS is rounded. Window indices remain unchanged. Variable rate,
missing timestamps and gaps fail closed. The planned FPS still comes from
OpenCV metadata and must agree with the stream rate. Independent PyAV seeks
check the first, random and last windows. Existing JPEGs are reused only
after checking the pre-encode RGB hash and stored JPEG. The resulting index
contains only the current plan. The offline reader and VISOR are unchanged.

For quicker recovery, --decoder repair sends marked videos directly to PyAV.
Other videos run the usual OpenCV build and checks with a PyAV retry on
failure. This leaves successful OpenCV videos without a full PyAV audit.
Both options require build mode and skip pilot timing. A failed video remains
blocked and counts as unavailable until successfully checked.

## Sequential extraction across timestamp discontinuities

For MP4s with gaps in otherwise increasing presentation timestamps, use
the same E3A environment and cache root after the previous writer exits.

```bash
python -u tools/prepare_epic_frames.py --mode build --decoder ordinal --workers 4 --reserve-gib 180
```

This mode counts decoded pictures in presentation order from one. It decodes
to EOF, checks the stream's declared frame count, and saves only the planned
indices. It rechecks existing JPEGs against newly decoded RGB. No pictures
are inserted or dropped to force constant cadence. Independent seeks use
observed PTS. The per-video pts_changes count compares spacings with the
first spacing. Positive timing changes alone do not block extraction.
A corrupt frame, missing or non-increasing timestamp, frame count mismatch,
or seek failure blocks that video and counts all its requests as unavailable.

The late counter reports windows whose last actual presentation time relative
to stream start exceeds the observation cutoff. Those pictures remain on disk,
but the video stays unverified and the tool exits without Ready. See
late_windows in the build report. The mode preserves existing planned indices,
without claiming an external annotation or a constant frame interval is exact.

Append `--retry-incomplete` to the ordinal build command to select only
videos marked unverified or with missing/invalid index entries, missing
JPEGs or size mismatches for this plan. The check skips RGB and checksum
verification on other videos. It writes a separate *_retry.json report
and preserves the original *_build.json. Counts in the retry report refer
only to that subset. Skipped videos retain their previous checks, including
any limitations of the original decoder's cutoff handling.

### Optional V3.1 subset after a completed ordinal retry

For exploratory training only, keep the same videos, annotations, cache,
sampling schedule and resolution. Set E3A_EPIC_FRAMES, E3A_EPIC_STRICT=1
and E3A_EPIC_RETRY_REPORT to the full path of the completed ordinal retry JSON.
Run prepare_epic_frames.py --mode plan first. Both training and validation
exclude videos with matching decode failure markers and omit late narration IDs
from otherwise verified ordinal stores. Markers stay in place. Other videos keep
their earlier checks. The retry report cannot attest to the actual cutoff times
of videos skipped by that retry. Use a new output directory, preserve a copy
of the report, and identify metrics as subset results. Unset E3A_EPIC_RETRY_REPORT
before rebuilding data or running full evaluations.
