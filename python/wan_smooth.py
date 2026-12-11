#!/usr/bin/env python3
"""wan_smooth.py - fix the choppy cadence of Wan-family clips (the Happy Wan model etc.) locally.

USAGE
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt        (numpy + opencv; ffmpeg/ffprobe must be on PATH)
  python3 wan_smooth.py  IN.mp4  OUT.mp4

  --analyze-only   print the diagnosis (dup pattern, unique fps, frame timing, cuts) and stop
  --fps N          output fps (default: same as input, 24 -> same frame count and duration)
  --crf 15         x264 quality (default 15, preset slow, yuv420p, +faststart)
  --uniform        treat the real frames as evenly spaced (plain dedupe + RIFE)
  --jobs 3         parallel RIFE workers
  --cpu            run RIFE on the CPU instead of the GPU (much slower; for machines without Vulkan)
  --tmp DIR        work folder (default: a new folder in $TMPDIR, deleted afterwards)
  --keep-temp      keep the work folder (frames, plan.json)
  --local-fix strong|light  how eagerly fast-moving subjects get a real-frame patch (default strong)
  --no-local-fix   plain RIFE everywhere (no real-frame patch around fast-moving subjects)
  --rife-dir DIR   folder holding rife-ncnn-vulkan + rife-v4.6/ (else $RIFE_NCNN_DIR, else
                   $WAN_SMOOTH_CACHE or ~/.cache/wan_smooth/, where the official nihui release
                   20221029 is downloaded on first run: ~440 MB zip, only binary + v4.6 kept)
Needs ffmpeg/ffprobe, numpy and opencv-python. Free and local: RIFE v4.6 runs
on the Mac GPU through rife-ncnn-vulkan (MoltenVK). Audio is stream-copied, never re-encoded.

WHAT IT DOES (measured on our own Happy Wan clips: clip A = a talking kitten, clip B = a second take)
  Happy Wan output is 24 fps, 1 + 4*k frames (Wan VAE: one first frame, then 4-frame latent
  chunks). In every chunk the first frame is shown twice, so only 3 of 4 frames are real
  (18 unique fps), and the 3 real frames are unevenly spaced: at about 0, 0.18 and 0.52 of the
  chunk instead of 0, 0.33 and 0.67. The result is a hold plus a speed wobble 6 times a second.
  Clip B has the same layout but the repeat is often a near-copy, and the spacing differs
  (0, 0.25, 0.41), so both are detected and measured per clip, never hard-coded.
  1. Find the period + phase in which one frame step carries (almost) no motion (exact or
     near-repeated frame) from per-step optical flow; merge those repeats.
  2. Measure where each real frame sits in time (optical-flow projection, median over the clip).
  3. Split at pairs the interpolator cannot bridge: hard cuts (histogram), whip pans (forward/
     backward flow disagreement), moves of more than 22% of the frame width per step, and fast
     LOCAL motion: a small subject moving fast near the lens over a still background (a kitten
     hopping onto a toy or walking past the camera). The whole-frame tests miss that (median
     motion ~0%, 2-19% inconsistent pixels), but RIFE turns it into see-through double images
     and smears, so it is caught per block (worst 1/32 of the frame) instead.
     No frame is ever synthesized across such a boundary; frames near it are held instead,
     so extreme whip-pan stretches keep their original cadence rather than getting ghosts.
  4. For every output frame, take the true time, find the two real frames around it in the
     same segment and render the in-between with RIFE at the exact timestep (or copy the real
     frame when it already sits on the time).
  5. Local fix: where only part of the picture moves too fast for RIFE (a cat jumping off a bench
     while the others sit still), that part is taken from the nearest real frame through a soft
     patch, and the rest stays interpolated. Off with --no-local-fix.
  6. Encode H.264 and copy the original audio.
"""
import argparse, concurrent.futures as cf, json, math, os, platform, shutil, subprocess, sys
import tempfile, time, urllib.request

import numpy as np
import cv2

RIFE_TAG = "20221029"
ANALYSIS_W = 360          # analysis width in px
DUP_THR = 1.5             # mean |diff| (0..255 gray) below which two frames count as identical
                          # (repeats measure <0.6 from encoder noise, real new frames >2.9)
FB_BAD_MAX = 0.6          # fraction of flow-inconsistent pixels above which a pair is unbridgeable
MAG_MAX = 0.22            # median motion per step (fraction of frame width) above which: unbridgeable
                          # (on clip A RIFE v4.6 smeared/ghosted at 25-27%, was clean up to ~24%)
HIST_MIN = 0.70           # HSV histogram correlation below which: hard cut
LOCAL_BAD_MAX = 0.40      # fast local motion = worst block (1/32 of the frame) has more than this
LOCAL_P95_MAX = 0.05      # fraction of flow-inconsistent pixels AND the 95th-percentile motion per
                          # step exceeds this fraction of the width. Measured on a clip with a kitten
                          # hopping past the lens: ghosted RIFE frames sat at block 44-96% / p95 5.6-20%
COPY_EPS = 0.04           # timestep this close to 0/1 -> copy the real frame
CADENCE_MIN = 0.5         # a period counts as broken cadence if its weakest step carries less than
                          # half an even share of the motion (clip A: ~0.00, clip B: ~0.06 of 0.25)
MERGE_SHARE = 0.10        # frames whose step carries <10% of the period's motion = repeats (merged)
# Local fix: inside an in-between that RIFE would smear because one subject moves fast
# (test clip C, 16-18 s: two kittens jump off a bench, ~5% of the frame, while the rest is
# calm), show the nearest real frame in a soft patch around that subject and keep RIFE everywhere
# else. Pixels count as unreliable when they move relative to the frame's median motion (so camera
# pans don't trigger it) and the forward/backward flow disagrees, or when they simply move very fast.
# On clip C it fires only during the jump (15-19 s, 3-9% of the frame), never on the talking.
# Presets (rel_min, rel_fast, blob_min): inconsistent pixels count when they move more than rel_min of
# the width per step relative to the median; pixels moving more than rel_fast always count; unreliable
# blobs smaller than blob_min of the frame are ignored. "strong" (default; we prefer no
# ghosting over a little local stutter) patches the clip C jump fully (3-9% of the frame) and also
# the ghosting hands in clip A; "light" patches only big blobs (jump partly, clip A
# about 65 in-betweens instead of ~200).
FIX_PRESETS = {"strong": (0.02, 0.06, 0.0), "light": (0.04, 0.08, 0.005)}
FIX_REL_MIN, FIX_REL_FAST, FIX_BLOB_MIN = FIX_PRESETS["strong"]
FIX_AREA_MIN = 0.002      # patch only when unreliable pixels cover more than 0.2% of the frame
FIX_AREA_MAX = 0.35       # above this the whole in-between is replaced by the nearest real frame
FIX_GROW = 15             # patch grows by this many px (at ANALYSIS_W) around the unreliable pixels
FIX_SOFT = 6.0            # Gaussian feather sigma in px (at ANALYSIS_W)


def log(*a):
    print(*a, flush=True)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


# ---------------------------------------------------------------- RIFE binary
RIFE_EXE = "rife-ncnn-vulkan.exe" if os.name == "nt" else "rife-ncnn-vulkan"


def ensure_rife(rife_dir):
    cands = [rife_dir, os.environ.get("RIFE_NCNN_DIR")]
    osname = {"Darwin": "macos", "Linux": "ubuntu"}.get(platform.system())
    folder = f"rife-ncnn-vulkan-{RIFE_TAG}-{osname}"
    cache = os.path.abspath(os.environ.get("WAN_SMOOTH_CACHE") or os.path.expanduser("~/.cache/wan_smooth"))
    cands.append(os.path.join(cache, folder))
    for d in cands:
        if d and os.path.isfile(os.path.join(d, RIFE_EXE)) and os.path.isdir(os.path.join(d, "rife-v4.6")):
            return os.path.abspath(d)
    if rife_dir:
        sys.exit(f"rife-ncnn-vulkan or rife-v4.6/ not found in {rife_dir}")
    if not osname:
        sys.exit("no rife-ncnn-vulkan build for this OS; pass --rife-dir")
    os.makedirs(cache, exist_ok=True)
    url = f"https://github.com/nihui/rife-ncnn-vulkan/releases/download/{RIFE_TAG}/{folder}.zip"
    zpath = os.path.join(cache, folder + ".zip")
    log(f"downloading RIFE ({url}) -> {cache} (one time, ~440 MB)")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(zpath, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    # unzip keeps the exec bit; keep only the binary and the v4.6 model
    run(["unzip", "-q", "-o", zpath, f"{folder}/rife-ncnn-vulkan", f"{folder}/rife-v4.6/*",
         f"{folder}/LICENSE", "-d", cache])
    os.remove(zpath)
    return os.path.join(cache, folder)


# ---------------------------------------------------------------- probing / decoding
def probe(path):
    j = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = [s for s in j["streams"] if s["codec_type"] == "audio"]
    num, den = map(int, v["r_frame_rate"].split("/"))
    return dict(w=int(v["width"]), h=int(v["height"]), fps=num / den, fps_str=v["r_frame_rate"],
                space=v.get("color_space"), trc=v.get("color_transfer"), prim=v.get("color_primaries"),
                rng=v.get("color_range"), audio=bool(a), duration=float(j["format"]["duration"]))


def matrix_of(info):
    # SD-matrix only if tagged so; untagged HD from these services is BT.709
    return "bt601" if info["space"] in ("smpte170m", "bt470bg") else "bt709"


def extract_frames(path, info, outdir):
    os.makedirs(outdir, exist_ok=True)
    rng = "pc" if info["rng"] == "pc" else "tv"
    run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vf",
         f"scale=in_color_matrix={matrix_of(info)}:in_range={rng}:flags=accurate_rnd+full_chroma_int+bicubic,format=rgb24",
         "-fps_mode", "passthrough", "-compression_level", "1", os.path.join(outdir, "%06d.png")])
    return len([f for f in os.listdir(outdir) if f.endswith(".png")])


def fpath(d, i):          # 0-based index -> png path
    return os.path.join(d, f"{i + 1:06d}.png")


def load_small(fdir, n, w, h):
    small = [cv2.resize(cv2.imread(fpath(fdir, i)), (w, h), interpolation=cv2.INTER_AREA) for i in range(n)]
    gray = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in small]
    return small, gray


# ---------------------------------------------------------------- analysis
class Flow:
    def __init__(self, w, h):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.gx, self.gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.w, self.h = w, h

    def __call__(self, a, b):
        return self.dis.calc(a, b, None)

    def pair_stats(self, a, b):
        """(fraction of flow-inconsistent pixels, median motion / width, mean motion px,
            inconsistent fraction in the worst of 32 blocks, 95th-percentile motion / width)"""
        f, r = self(a, b), self(b, a)
        gx, gy = self.gx, self.gy
        rb = cv2.remap(r, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb = np.hypot(f[..., 0] + rb[..., 0], f[..., 1] + rb[..., 1])
        mag = np.hypot(f[..., 0], f[..., 1])
        inside = (gx + f[..., 0] >= 0) & (gx + f[..., 0] < self.w) & (gy + f[..., 1] >= 0) & (gy + f[..., 1] < self.h)
        badpx = (fb > np.maximum(1.0, 0.1 * mag)) & inside
        bad = badpx.sum() / max(inside.sum(), 1)
        grid = (4, 8) if self.h > self.w else (8, 4)          # (cols, rows) -> 32 blocks
        block = float(cv2.resize(badpx.astype(np.float32), grid, interpolation=cv2.INTER_AREA).max())
        return (float(bad), float(np.median(mag)) / self.w, float(mag.mean()),
                block, float(np.percentile(mag, 95)) / self.w)


def hsv_hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def find_cadence(step, breaks, w):
    """Look for a repeating period P in which one frame step carries (almost) no motion, i.e. a
    repeated or near-repeated frame. step[i] = mean flow (px) from frame i to i+1.
    Returns (P, rho, profile, score) or None. rho = phase of the frame that gets repeated."""
    n1 = len(step)
    best = None
    for P in range(2, 9):
        shares = []
        for s in range(0, n1 - P + 1, P):
            win = step[s:s + P]
            if any(i in breaks for i in range(s, s + P)) or win.sum() < 2 or win.max() > MAG_MAX * w:
                continue
            shares.append(win / win.sum())
        if len(shares) < 8:
            continue
        prof = np.median(shares, axis=0)
        prof = prof / prof.sum()
        score = 1 - prof.min() * P          # 1: one step has no motion at all; 0: perfectly even
        if best is None or score > best[3] + 0.05:
            best = (P, int(np.argmin(prof)), prof, float(score))
    if best is None or best[3] < CADENCE_MIN:
        return None
    return best


def analyze(gray, small, uniform, flow):
    n = len(gray)
    W = gray[0].shape[1]
    diff = np.array([np.abs(gray[i].astype(np.float32) - gray[i + 1]).mean() for i in range(n - 1)])
    dup = diff < DUP_THR
    hists = [hsv_hist(s) for s in small]

    # unbridgeable pairs (cuts, whips, huge moves) + motion per step; exact repeats are trivially fine
    breaks, step = {}, np.zeros(n - 1)
    for i in range(n - 1):
        if dup[i]:
            continue
        corr = cv2.compareHist(hists[i], hists[i + 1], cv2.HISTCMP_CORREL)
        bad, mag, mean, block, p95 = flow.pair_stats(gray[i], gray[i + 1])
        step[i] = mean
        why = []
        if corr < HIST_MIN:
            why.append(f"cut(hist {corr:.2f})")
        if bad > FB_BAD_MAX:
            why.append(f"flow-inconsistent {bad:.2f}")
        if mag > MAG_MAX:
            why.append(f"motion {mag:.0%} of width")
        if block > LOCAL_BAD_MAX and p95 > LOCAL_P95_MAX:
            why.append(f"fast local motion (block {block:.0%} inconsistent, p95 {p95:.0%} of width)")
        if why:
            breaks[i] = why

    res = dict(n=n, dup_pairs=int(dup.sum()), breaks=breaks, pattern=None)
    cad = find_cadence(step, breaks, W)
    if cad is None:
        res.update(P=1, rho=0, src={0: 0}, alpha={0: 0.0}, delta=0.0)
        return res
    P, rho, prof, score = cad
    # step k of the period = from offset k to k+1 (offset 0 = the repeated frame at phase rho)
    share = {k: float(prof[(rho + k) % P]) for k in range(P)}
    kept = [0] + [o for o in range(1, P) if share[o - 1] >= MERGE_SHARE]
    srcoff = {o: max(k for k in kept if k <= o) for o in range(P)}
    src = {(rho + o) % P: (rho + srcoff[o]) % P for o in range(P)}
    m = len(kept)
    alpha = {o: k / m for k, o in enumerate(kept)}            # even spacing (fallback / --uniform)
    measured = False
    if not uniform and m > 1:
        est = {o: [] for o in kept[1:]}
        for b in range(rho, n - P, P):
            if any(i in breaks for i in range(b, b + P)):
                continue
            Fp = flow(gray[b], gray[b + P])
            mag = np.hypot(Fp[..., 0], Fp[..., 1])
            if np.median(mag) < 1.5 or np.median(mag) > MAG_MAX * W:
                continue
            sel = mag > np.percentile(mag, 50)
            den = float((Fp[sel] ** 2).sum())
            for o in kept[1:]:
                Fo = flow(gray[b], gray[b + o])
                est[o].append(float((Fo[sel] * Fp[sel]).sum()) / den)
        cnt = len(est[kept[1]])
        res["alpha_periods_used"] = cnt
        if cnt >= 8:
            med = [float(np.median(est[o])) for o in kept[1:]]
            if all(0 < x < 1 for x in med) and all(a < b for a, b in zip(med, med[1:])):
                alpha = {0: 0.0, **dict(zip(kept[1:], med))}
                measured = True
    # anchor: on average a displayed frame's content time equals its display time (keeps A/V sync)
    delta = float(np.mean([o - P * alpha[srcoff[o]] for o in range(P)]))
    exact = np.bincount(np.where(dup)[0] % P, minlength=P)
    res.update(pattern=dict(period=P, rho=rho, score=score, share=[share[k] for k in range(P)],
                            exact_repeats_at_phase=int(exact[rho]), periods=len(range(rho, n - 1, P))),
               P=P, rho=rho, src=src, alpha=alpha, delta=delta, measured=measured, kept=kept)
    return res


def timestamp(slot, A):
    """Content time of a decoded frame, in input-frame units."""
    P, rho = A["P"], A["rho"]
    if P == 1:
        return float(slot)
    off = (slot - rho) % P
    base = slot - off
    srco = (A["src"][(off + rho) % P] - rho) % P
    return base + P * A["alpha"][srco] + A["delta"]


# ---------------------------------------------------------------- plan
def make_plan(A, n, in_fps, out_fps):
    # segments: consecutive input frames with no unbridgeable pair between them
    seg_of = np.zeros(n, int)
    for i in range(1, n):
        seg_of[i] = seg_of[i - 1] + (1 if (i - 1) in A["breaks"] else 0)
    keys = {}
    for i in range(n):
        ts = timestamp(i, A)
        lst = keys.setdefault(int(seg_of[i]), [])
        if lst and abs(lst[-1][0] - ts) < 1e-6:
            continue                      # repeated frame: same instant, keep the first copy
        if lst and ts < lst[-1][0]:
            raise RuntimeError(f"non-monotonic timestamps at frame {i}")
        lst.append((ts, i))
    n_out = int(round(n * out_fps / in_fps))
    plan = []
    for k in range(n_out):
        tau = k * in_fps / out_fps
        slot = min(int(math.floor(tau + 1e-9)), n - 1)
        ks = keys[int(seg_of[slot])]
        tss = [t for t, _ in ks]
        if tau <= tss[0]:
            plan.append(("copy", ks[0][1]))
            continue
        if tau >= tss[-1]:
            plan.append(("copy", ks[-1][1]))
            continue
        j = int(np.searchsorted(tss, tau, side="right")) - 1
        (t0, a), (t1, b) = ks[j], ks[j + 1]
        t = (tau - t0) / (t1 - t0)
        if t < COPY_EPS:
            plan.append(("copy", a))
        elif t > 1 - COPY_EPS:
            plan.append(("copy", b))
        else:
            plan.append(("rife", a, b, round(t, 4)))
    return plan, seg_of


# ---------------------------------------------------------------- local fix
def fix_mask(flow, ga, gb):
    """Soft patch (float32 0..1 at analysis size) over the parts of a->b that RIFE can't bridge,
    and the fraction of the frame that is unreliable. (None, area) when there is nothing to patch."""
    w = flow.w
    f, r = flow(ga, gb), flow(gb, ga)
    rb = cv2.remap(r, flow.gx + f[..., 0], flow.gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb = np.hypot(f[..., 0] + rb[..., 0], f[..., 1] + rb[..., 1])
    mag = np.hypot(f[..., 0], f[..., 1])
    med = np.median(f.reshape(-1, 2), axis=0)
    rel = np.hypot(f[..., 0] - med[0], f[..., 1] - med[1])          # motion relative to the camera move
    bad = ((fb > np.maximum(1.0, 0.1 * mag)) & (rel > FIX_REL_MIN * w)) | (rel > FIX_REL_FAST * w)
    bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # drop speckle
    n, lab, st, _ = cv2.connectedComponentsWithStats(bad)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= FIX_BLOB_MIN * bad.size
    bad = keep[lab].astype(np.uint8)
    area = float(bad.mean())
    if area <= FIX_AREA_MIN:
        return None, area
    m = cv2.dilate(bad, np.ones((FIX_GROW, FIX_GROW), np.uint8)).astype(np.float32)
    m = np.clip(cv2.GaussianBlur(m, (0, 0), FIX_SOFT) * 1.5, 0, 1)
    return m, area


def apply_local_fix(plan, gray, flow):
    """Patch masks for the RIFE in-betweens that need one. Pairs whose unreliable area exceeds
    FIX_AREA_MAX become copies of the nearest real frame. Returns (plan, masks, stats)."""
    masks, cache, patched, held, worst = {}, {}, 0, 0, 0.0
    plan = list(plan)
    for k, p in enumerate(plan):
        if p[0] != "rife":
            continue
        _, a, b, t = p
        if (a, b) not in cache:
            cache[(a, b)] = fix_mask(flow, gray[a], gray[b])
        m, area = cache[(a, b)]
        worst = max(worst, area)
        if area > FIX_AREA_MAX:
            plan[k] = ("copy", a if t < 0.5 else b)
            held += 1
        elif m is not None:
            masks[k] = (m, a if t < 0.5 else b)
            patched += 1
    return plan, masks, dict(patched=patched, held=held, worst=worst)


# ---------------------------------------------------------------- render
def render(plan, fdir, odir, rife, jobs, masks=None, cpu=False):
    os.makedirs(odir, exist_ok=True)
    binp, model = os.path.join(rife, RIFE_EXE), os.path.join(rife, "rife-v4.6")
    masks = masks or {}

    def do(k):
        p = plan[k]
        out = fpath(odir, k)
        if p[0] == "copy":
            shutil.copyfile(fpath(fdir, p[1]), out)
        else:
            _, a, b, t = p
            cmd = [binp, "-0", fpath(fdir, a), "-1", fpath(fdir, b), "-o", out, "-m", model, "-s", f"{t:.4f}"]
            if cpu:
                cmd += ["-g", "-1"]              # ncnn: gpu id -1 = run on the CPU
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.isfile(out):
                raise RuntimeError(f"rife failed on frame {k}: {r.stderr[-400:]}")
            if k in masks:                       # local fix: nearest real frame inside the soft patch
                m, near = masks[k]
                o = cv2.imread(out).astype(np.float32)
                nf = cv2.imread(fpath(fdir, near)).astype(np.float32)
                mm = cv2.resize(m, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_LINEAR)[..., None]
                cv2.imwrite(out, np.clip(mm * nf + (1 - mm) * o + 0.5, 0, 255).astype(np.uint8),
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return k

    # warm up once (first run compiles shaders)
    first = next((k for k, p in enumerate(plan) if p[0] == "rife"), None)
    if first is not None:
        do(first)
    with cf.ThreadPoolExecutor(jobs) as ex:
        done = 0
        for _ in ex.map(do, [k for k in range(len(plan)) if k != first]):
            done += 1
            if done % 100 == 0:
                log(f"  rendered {done}/{len(plan)}")


def encode(odir, src, out, info, out_fps, crf):
    # copy the input's colour tags (setparams: CLI -color_* flags are overridden by frame props)
    rng = "pc" if info["rng"] == "pc" else "tv"
    tags = [f"range={rng}"]
    for opt, key in (("color_primaries", "prim"), ("color_trc", "trc"), ("colorspace", "space")):
        if info[key] and info[key] != "unknown":
            tags.append(f"{opt}={info[key]}")
    fps = info["fps_str"] if abs(out_fps - info["fps"]) < 1e-6 else str(out_fps)
    vf = (f"scale=out_color_matrix={matrix_of(info)}:out_range={rng}:flags=accurate_rnd+full_chroma_int+bicubic,"
          f"format=yuv420p,setparams={':'.join(tags)}")
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-i", os.path.join(odir, "%06d.png"),
           "-i", src, "-map", "0:v:0", "-map", "1:a?", "-vf", vf,
           "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-c:a", "copy", "-movflags", "+faststart", out]
    run(cmd)


def cadence(path, w, h, P, flow):
    """repeated-frame count and mean share of motion per step position in each P-frame window"""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    g = []
    while True:
        b = p.stdout.read(w * h)
        if len(b) < w * h:
            break
        g.append(np.frombuffer(b, np.uint8).reshape(h, w))
    p.wait()
    diff = np.array([np.abs(g[i].astype(np.float32) - g[i + 1]).mean() for i in range(len(g) - 1)])
    step = np.array([np.hypot(*np.moveaxis(flow(g[i], g[i + 1]), -1, 0)).mean() for i in range(len(g) - 1)])
    shares = []
    for s in range(0, len(step) - P, P):
        win = step[s:s + P]
        if win.sum() >= 2 and win.max() <= 0.11 * w and diff[s:s + P].max() < 45:   # steady motion, no cut
            shares.append(win / win.sum())
    prof = np.mean(shares, 0) if shares else np.full(P, np.nan)
    return int((diff < DUP_THR).sum()), prof


def check_output(out, w, h, P, flow):
    if P < 2:
        return
    dups, prof = cadence(out, w, h, P, flow)
    log(f"check  : output has {dups} repeated frames; share of motion per step in each {P}-frame window "
        f"= {', '.join('%.2f' % x for x in prof)} (even = {1 / P:.2f})")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--crf", type=int, default=15)
    ap.add_argument("--uniform", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--cpu", action="store_true", help="run RIFE on the CPU instead of the GPU (much slower)")
    ap.add_argument("--tmp")
    ap.add_argument("--keep-temp", action="store_true")
    ap.add_argument("--rife-dir")
    ap.add_argument("--no-local-fix", action="store_true")
    ap.add_argument("--local-fix", choices=sorted(FIX_PRESETS), default="strong")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite output / process clips with no dup pattern")
    a = ap.parse_args()

    src = os.path.abspath(a.input)
    if not a.analyze_only:
        if not a.output:
            sys.exit("output path required")
        out = os.path.abspath(a.output)
        if out == src:
            sys.exit("refusing to overwrite the input")
        if os.path.exists(out) and not a.force:
            sys.exit(f"{out} exists (use --force)")
    info = probe(src)
    out_fps = a.fps or info["fps"]
    tmp = os.path.abspath(a.tmp) if a.tmp else tempfile.mkdtemp(prefix="wan_smooth_")
    os.makedirs(tmp, exist_ok=True)
    fdir, odir = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    t0 = time.time()
    try:
        for d in (fdir, odir):
            shutil.rmtree(d, ignore_errors=True)
        n = extract_frames(src, info, fdir)
        aw = ANALYSIS_W
        ah = int(round(aw * info["h"] / info["w"] / 2)) * 2
        small, gray = load_small(fdir, n, aw, ah)
        flow = Flow(aw, ah)
        A = analyze(gray, small, a.uniform, flow)

        log(f"input  : {src}")
        log(f"         {info['w']}x{info['h']} {info['fps']:g} fps, {n} frames, {n / info['fps']:.3f} s, audio={'yes' if info['audio'] else 'no'}")
        if A["pattern"]:
            P, pt = A["P"], A["pattern"]
            m = len(A["kept"])
            rep = P - m
            log(f"pattern: period {P} frames starting at index%{P}={A['rho']}; {rep} of every {P} frames repeat the "
                f"previous one (exact copies in {pt['exact_repeats_at_phase']}/{pt['periods']} periods, "
                f"near-copies in the rest) -> {m} real per {P} = {info['fps'] * m / P:g} unique fps shown at "
                f"{info['fps']:g} fps")
            log(f"         motion share per step of the period: "
                f"{', '.join('%.2f' % x for x in pt['share'])} (even = {1 / P:.2f})")
            how = "measured by optical flow" if A["measured"] else "assumed even"
            got = ", ".join("%.3f" % A["alpha"][o] for o in A["kept"])
            even = ", ".join("%.3f" % (k / m) for k in range(m))
            log(f"timing : real frames sit at {got} of each {P}-frame period ({how}; even would be {even}), "
                f"anchor shift {A['delta']:+.2f} frames")
        else:
            log(f"pattern: no broken cadence found ({A['dup_pairs']} exact repeated frames, no period with a "
                f"motion-free step)")
            cuts = sum(1 for why in A["breaks"].values() if any(w.startswith("cut(") for w in why))
            if cuts >= 3:   # an edit: every shot has its own pattern, so none runs through the whole video
                log(f"hint   : this looks like an edited video ({cuts} cuts). Smooth each original clip first, "
                    f"then edit" + (", and export at 24 fps (25 fps repeats a frame every second)"
                                    if round(info["fps"]) == 25 else ""))
        log(f"breaks : {len(A['breaks'])} pairs never interpolated:")
        for i, why in sorted(A["breaks"].items()):
            log(f"         {i}|{i + 1}  t={(i + 1) / info['fps']:.3f}s  {', '.join(why)}")
        if a.analyze_only:
            return
        if not A["pattern"] and not a.force and abs(out_fps - info["fps"]) < 1e-6:
            sys.exit("nothing to fix (no repeat pattern); use --force or --fps to resample anyway")

        plan, seg_of = make_plan(A, n, info["fps"], out_fps)
        masks = {}
        if not a.no_local_fix:
            global FIX_REL_MIN, FIX_REL_FAST, FIX_BLOB_MIN
            FIX_REL_MIN, FIX_REL_FAST, FIX_BLOB_MIN = FIX_PRESETS[a.local_fix]
            plan, masks, fx = apply_local_fix(plan, gray, flow)
            log(f"local  : {fx['patched']} in-betweens get a real-frame patch over fast local motion, "
                f"{fx['held']} fully held (unreliable area > {FIX_AREA_MAX:.0%}); worst area {fx['worst']:.1%}")
        n_r = sum(p[0] == "rife" for p in plan)
        log(f"plan   : {len(plan)} output frames at {out_fps:g} fps: {n_r} RIFE in-betweens, "
            f"{len(plan) - n_r} real frames, {int(seg_of[-1]) + 1} segments")
        with open(os.path.join(tmp, "plan.json"), "w") as f:
            json.dump(dict(plan=plan, alpha={str(k): v for k, v in A["alpha"].items()}, delta=A["delta"],
                           breaks={str(k): v for k, v in A["breaks"].items()}), f)
        rife = ensure_rife(a.rife_dir)
        log(f"rife   : {rife} (rife-v4.6)")
        render(plan, fdir, odir, rife, a.jobs, masks, cpu=a.cpu)
        encode(odir, src, out, info, out_fps, a.crf)
        o = probe(out)
        log(f"output : {out}")
        log(f"         {o['w']}x{o['h']} {o['fps']:g} fps, {o['duration']:.3f} s (input {info['duration']:.3f} s)"
            f", done in {time.time() - t0:.0f} s")
        check_output(out, aw, ah, A["P"], flow)

    finally:
        if not a.keep_temp and not a.tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        elif not a.keep_temp:
            shutil.rmtree(fdir, ignore_errors=True)
            shutil.rmtree(odir, ignore_errors=True)


if __name__ == "__main__":
    main()
