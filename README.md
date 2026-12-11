# Happy Wan Smooth

Fix the choppy, stuttering motion of AI video made with the **Happy Wan** model (and other Wan 2.x clips).
Free and local. Use it in the browser or from the command line.

- **Web:** [robbercat.com/happy-wan-smooth](https://robbercat.com/happy-wan-smooth). Runs on your device and uploads nothing.
- **Python:** `python/wan_smooth.py`, for batch work and full-quality H.264 output.

## The problem

Wan's video VAE builds a clip in 4-frame chunks. In a typical 24 fps Happy Wan clip, the first frame of each
chunk is shown twice, so only **18 of every 24 frames are real**. Those real frames are also **unevenly spaced**:
they sit at about 0, 0.18 and 0.52 of the chunk, instead of 0, 0.33 and 0.67. You see a small hitch plus a
speed wobble about 6 times a second. Some clips show other patterns, such as 4 repeats in 8 frames (12 real fps).

**Why not just drop the repeated frames or change the frame rate?** Dropping the repeats leaves 18 (or 12)
real frames per second, and they are still unevenly spaced, so the wobble stays and 12 fps looks choppy.
Showing each frame at its true time (variable frame rate) avoids the wobble, but social apps re-encode to a
constant frame rate and the repeats come back.

## How it works

1. **Find the repeat pattern.** Optical flow between neighbouring frames shows which step carries almost no
   motion. Those repeats are merged.
2. **Measure the timing.** Flow projection measures where each real frame actually sits in time (median over the clip).
3. **Find what can't be bridged.** Hard cuts, whip pans and very fast motion are marked. Nothing is ever
   interpolated across these points.
4. **Re-time.** Each output frame is rendered at its exact true time with **RIFE** at that timestep, or the real
   frame is copied when it already sits there.
5. **Local fix (anti-ghosting).** When one subject moves too fast for RIFE (a cat jumping off a bench while the rest
   of the scene is calm), the nearest real frame is used inside a soft patch around that subject, and RIFE is kept
   everywhere else. Presets: `strong` (default), `light`, `off`.
6. **Encode.** Same frame rate and duration as the input. The audio is copied as-is, never re-encoded.

## Web version (`web/`)

A static page with no build step:
- **Mediabunny + WebCodecs** decode and encode the video.
- **OpenCV.js** runs the optical flow in a worker.
- **onnxruntime-web** runs RIFE 4.9 on WebGPU (or WebAssembly as a fallback).

Use it on the **raw Happy Wan clips, before editing**: in an edited video every shot has its own pattern
(and a 25 fps export of 24 fps clips adds a repeated frame every second), so there is no single pattern to fix.
The page says so when it sees one.

Drop one video or several: they queue up, each is analysed on its own, and **Smooth all** runs them in
order. Every result has a synced before/after player and its own download; **Download all** gives one ZIP.
Ghost protection (Strong / Light / None) and the AI engine (graphics chip or CPU) are settings next to the
Smooth button.

Best in desktop Chrome or Edge. Recent Safari also works. **Use a laptop or desktop computer:** the AI needs
more memory than phones give a web page, so on phones the page usually reloads itself in the middle of
smoothing (the page shows a notice there).

Run it locally (the page needs cross-origin isolation headers, which `serve.py` sets):

```sh
cd web
python3 tools/serve.py 8765      # then open http://localhost:8765
node --test tests/*.test.mjs      # unit tests (Node 20+)
node tools/syntax-check.mjs       # every browser module parses as an ES module
```

The RIFE model (21.5 MB) loads from Hugging Face at a pinned revision. See `web/src/constants.js` if you want to self-host it.

## Python version (`python/`)

Needs Python 3.9+, `ffmpeg` and `ffprobe` on PATH. On first run it downloads
[rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) (RIFE v4.6). The build runs on the GPU through Vulkan
(MoltenVK on macOS). macOS and Linux are supported. Windows is untested: download the Windows build of
rife-ncnn-vulkan yourself, unzip it and pass its folder with `--rife-dir`.

Install ffmpeg first if you don't have it (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on
Debian/Ubuntu). Then install the Python packages in a virtual environment, so they stay separate from
the rest of your system:

```sh
git clone https://github.com/robbercat-dev/happy-wan-smooth.git
cd happy-wan-smooth/python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run it (next time, just `source .venv/bin/activate` in this folder first):

```sh
python3 wan_smooth.py input.mp4 output.mp4
python3 wan_smooth.py input.mp4 --analyze-only      # just print the diagnosis
```

Useful options:

| Option | Effect |
| --- | --- |
| `--local-fix strong\|light` | how eagerly fast-moving subjects get a real-frame patch (default `strong`) |
| `--no-local-fix` | plain RIFE everywhere |
| `--fps N` | output frame rate (default: same as input) |
| `--crf 15` | x264 quality |
| `--jobs 3` | parallel RIFE workers |
| `--cpu` | run RIFE on the CPU instead of the GPU (much slower) |
| `--uniform` | assume evenly spaced real frames (plain dedupe + RIFE) |

## Credits

- **RIFE**: Huang et al., *Real-Time Intermediate Flow Estimation for Video Frame Interpolation*
  (ECCV 2022), MIT ([hzwer/ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE),
  [Practical-RIFE](https://github.com/hzwer/Practical-RIFE))
- [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) by nihui, MIT (Python version)
- RIFE 4.9 ONNX export: [yuvraj108c/rife-onnx](https://huggingface.co/yuvraj108c/rife-onnx) (web version)
- [onnxruntime-web](https://github.com/microsoft/onnxruntime), MIT
- [OpenCV.js](https://github.com/TechStark/opencv-js) (OpenCV), Apache-2.0
- [Mediabunny](https://github.com/Vanilagy/mediabunny), MPL-2.0

Not affiliated with the makers of Happy Wan or the Wan team.

## Support

Happy Wan Smooth is free and stays free. If it saved one of your videos, follow the creator on
[Instagram @hojicha_cat.z](https://www.instagram.com/hojicha_cat.z/) or [X @RobberCat_SOL](https://x.com/RobberCat_SOL),
or buy us a coffee: SOL or any Solana token, **Solana network only**, to our creator wallet:

```
2ZjLAQiaAYCMgGD8hHapA3UjGGHUnf9wjzrLYKW1CAYE
```

Coins sent over any other network (Ethereum, BSC, Base…) will not arrive. Please double-check the address after you paste it.

## License

MIT. See [LICENSE](LICENSE). Made by [RobberCat](https://robbercat.com).
