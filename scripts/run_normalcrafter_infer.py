#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from thund.registry.local import LocalAdapter


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a NormalCrafter modular-diffusers inference smoke test.")
    p.add_argument(
        "--source",
        default="thund/normalcrafter_modular",
        help="Path to local modular pipeline folder.",
    )
    p.add_argument(
        "--video",
        default="",
        help="Optional video file path. If omitted, synthetic frames are used.",
    )
    p.add_argument(
        "--frames-dir",
        default="",
        help="Optional folder of ordered frame images. If provided, conditional input block selects folder branch.",
    )
    p.add_argument("--frames", type=int, default=2, help="Synthetic frame count when --video is not provided.")
    p.add_argument("--width", type=int, default=128, help="Synthetic frame width.")
    p.add_argument("--height", type=int, default=128, help="Synthetic frame height.")
    p.add_argument("--target-fps", type=int, default=8)
    p.add_argument("--process-length", type=int, default=2)
    p.add_argument("--max-res", type=int, default=128)
    p.add_argument("--window-size", type=int, default=2)
    p.add_argument("--time-step-size", type=int, default=2)
    p.add_argument("--decode-chunk-size", type=int, default=1)
    p.add_argument(
        "--output-video",
        default="thund/normalcrafter_output.mp4",
        help="MP4 output path for full generated sequence.",
    )
    p.add_argument(
        "--output-fps",
        type=int,
        default=0,
        help="Override MP4 fps. If 0, uses model output fps (or --target-fps fallback).",
    )
    p.add_argument(
        "--cpu-offload",
        default="model",
        choices=["none", "model", "sequential"],
        help="Offload mode forwarded to the block.",
    )
    return p


def make_synthetic_frames(n: int, width: int, height: int) -> list[Image.Image]:
    frames: list[Image.Image] = []
    for i in range(max(1, n)):
        shade = 30 + (i * 20) % 200
        frames.append(Image.new("RGB", (width, height), color=(shade, shade, shade)))
    return frames


def main() -> int:
    args = build_parser().parse_args()

    source = Path(args.source)
    if not source.exists():
        raise FileNotFoundError(f"Pipeline source path does not exist: {source}")

    adapter = LocalAdapter()
    print(f"[thund] validate source: {source}")
    adapter.validate(str(source))

    print("[thund] load modular pipeline")
    pipe = adapter.load(str(source))
    print(f"[thund] pipe={pipe.__class__.__name__} blocks={pipe.blocks.__class__.__name__}")

    video_input: str | list[Image.Image] | None = None
    frames_dir_input: str | None = None

    if args.frames_dir:
        frames_dir_input = args.frames_dir
        print(f"[thund] input=frames_dir {args.frames_dir}")
    elif args.video:
        video_input = args.video
        print(f"[thund] input=video_path {args.video}")
    else:
        video_input = make_synthetic_frames(args.frames, args.width, args.height)
        print(f"[thund] input=synthetic_frames count={len(video_input)} size=({args.width},{args.height})")

    print("[thund] starting inference")
    out = pipe(
        video=video_input,
        frames_dir=frames_dir_input,
        target_fps=args.target_fps,
        process_length=args.process_length,
        max_res=args.max_res,
        window_size=args.window_size,
        time_step_size=args.time_step_size,
        decode_chunk_size=args.decode_chunk_size,
        cpu_offload=args.cpu_offload,
    )

    if hasattr(out, "keys"):
        keys = list(out.keys())
    else:
        keys = []
    print(f"[thund] output_keys={keys}")

    normal_frames = out.get("normal_frames", []) if hasattr(out, "get") else []
    fps = out.get("fps") if hasattr(out, "get") else None
    print(f"[thund] normal_frames={len(normal_frames)} fps={fps}")

    if normal_frames:
        preview = Path("thund") / "normalcrafter_preview_0.png"
        normal_frames[0].save(preview)
        print(f"[thund] wrote preview frame: {preview}")

        out_video = Path(args.output_video)
        out_video.parent.mkdir(parents=True, exist_ok=True)
        write_fps = int(args.output_fps) if int(args.output_fps) > 0 else int(fps or args.target_fps or 8)
        frames_np = np.stack([np.array(f.convert("RGB"), dtype=np.uint8) for f in normal_frames], axis=0)
        try:
            import imageio.v3 as iio

            iio.imwrite(str(out_video), frames_np, fps=write_fps)
            print(f"[thund] wrote output video: {out_video} (fps={write_fps})")
        except Exception:
            import imageio

            imageio.mimsave(str(out_video), list(frames_np), fps=write_fps)
            print(f"[thund] wrote output video: {out_video} (fps={write_fps})")

    print("[thund] done")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
