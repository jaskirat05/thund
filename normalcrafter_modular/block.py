from __future__ import annotations

from typing import List, Union

import numpy as np
from PIL import Image

from diffusers.modular_pipelines import (
    ComponentSpec,
    ConditionalPipelineBlocks,
    InputParam,
    ModularPipelineBlocks,
    SequentialPipelineBlocks,
    OutputParam,
    PipelineState,
)
from diffusers import (
    AutoencoderKLTemporalDecoder,
    EulerDiscreteScheduler,
)
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


class VideoInputBlock(ModularPipelineBlocks):
    """
    Load input video or frame list into PIL frames.
    """

    @property
    def description(self) -> str:
        return "Load input video path or frame list."

    @property
    def inputs(self) -> List[InputParam]:
        return [
            InputParam(
                "video",
                type_hint=Union[str, List[Image.Image]],
                required=True,
                description="Video path or list of PIL frames.",
                metadata={"thund": {"control": "video"}},
            ),
            InputParam("max_res", type_hint=int, default=1024),
            InputParam("process_length", type_hint=int, default=-1),
            InputParam("target_fps", type_hint=int, default=-1),
        ]

    @property
    def intermediate_outputs(self) -> List[OutputParam]:
        return [
            OutputParam("frames", type_hint=List[Image.Image], description="Input frames."),
            OutputParam("fps", type_hint=int, description="Effective FPS used for processing."),
        ]

    def _read_video_frames(self, path: str, process_length: int, target_fps: int, max_res: int):
        import imageio.v3 as iio
        from pathlib import Path

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Video file not found: {path}")

        # Detect git-lfs pointer files early to avoid opaque ffmpeg errors.
        with p.open("rb") as fh:
            head = fh.read(256)
        if b"version https://git-lfs.github.com/spec/v1" in head:
            raise ValueError(
                f"Video is a Git LFS pointer, not real media: {path}. "
                "Fetch actual assets with `git lfs pull` (or use a real mp4 path)."
            )

        try:
            meta = iio.immeta(path)
            src_fps = int(round(float(meta.get("fps", 15))))
            arr = iio.imread(path)
        except Exception as e:
            raise ValueError(f"Failed to decode video `{path}`: {e}") from e

        if arr.ndim != 4:
            raise ValueError(f"Unsupported video array shape for `{path}`: {arr.shape}")

        if target_fps and target_fps > 0:
            stride = max(1, int(round(src_fps / target_fps)))
            arr = arr[::stride]
            out_fps = target_fps
        else:
            out_fps = src_fps

        if process_length and process_length > 0:
            arr = arr[:process_length]

        frames: List[Image.Image] = []
        for frame in arr:
            img = Image.fromarray(frame).convert("RGB")
            w, h = img.size
            m = max(w, h)
            if max_res > 0 and m > max_res:
                scale = max_res / float(m)
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                img = img.resize((nw, nh), Image.Resampling.LANCZOS)
            frames.append(img)

        if not frames:
            raise ValueError(f"No frames decoded from video `{path}`.")
        return frames, out_fps

    def __call__(self, components, state: PipelineState):
        s = self.get_block_state(state)
        if isinstance(s.video, str):
            frames, fps = self._read_video_frames(
                s.video,
                process_length=s.process_length,
                target_fps=s.target_fps,
                max_res=s.max_res,
            )
        elif isinstance(s.video, list):
            if not s.video:
                raise ValueError("Input `video` frame list is empty.")
            if not isinstance(s.video[0], Image.Image):
                raise ValueError("Input frame list must contain PIL images.")
            frames = s.video
            fps = s.target_fps if s.target_fps > 0 else 15
        else:
            raise ValueError("`video` must be a path string or list of PIL.Image.Image.")

        s.frames = frames
        s.fps = fps
        self.set_block_state(state, s)
        return components, state


class FolderSequenceInputBlock(ModularPipelineBlocks):
    """
    Load input image sequence from a folder into PIL frames.
    """

    @property
    def description(self) -> str:
        return "Load input image sequence from a folder."

    @property
    def inputs(self) -> List[InputParam]:
        return [
            InputParam(
                "frames_dir",
                type_hint=str,
                required=True,
                description="Folder containing frame images.",
                metadata={"thund": {"control": "folder"}},
            ),
            InputParam("max_res", type_hint=int, default=1024),
            InputParam("process_length", type_hint=int, default=-1),
            InputParam("target_fps", type_hint=int, default=-1),
        ]

    @property
    def intermediate_outputs(self) -> List[OutputParam]:
        return [
            OutputParam("frames", type_hint=List[Image.Image], description="Input frames."),
            OutputParam("fps", type_hint=int, description="Effective FPS used for processing."),
        ]

    def _read_frames_from_folder(self, frames_dir: str, process_length: int, target_fps: int, max_res: int):
        import imageio.v3 as iio
        import re
        from pathlib import Path

        p = Path(frames_dir)
        if not p.exists() or not p.is_dir():
            raise FileNotFoundError(f"Frame folder not found: {frames_dir}")

        allowed_ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".exr"}
        frame_paths = [x for x in p.iterdir() if x.is_file() and x.suffix.lower() in allowed_ext]
        if not frame_paths:
            raise ValueError(f"No frame images found in folder: {frames_dir}")

        def _natural_key(path_obj):
            return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\\d+)", path_obj.name)]

        frame_paths = sorted(frame_paths, key=_natural_key)
        if process_length and process_length > 0:
            frame_paths = frame_paths[:process_length]

        def _load_frame(frame_path: Path):
            if frame_path.suffix.lower() != ".exr":
                return Image.open(frame_path).convert("RGB")

            arr = iio.imread(str(frame_path))
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=2)
            if arr.ndim != 3:
                raise ValueError(f"Unsupported EXR shape: {arr.shape} for {frame_path}")
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[2] >= 3:
                arr = arr[..., :3]

            if np.issubdtype(arr.dtype, np.floating):
                # Preserve EXR dynamic range; only sanitize invalid values.
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
            else:
                arr = arr.astype(np.float32) / 255.0

            return arr

        frames = []
        for frame_path in frame_paths:
            img = _load_frame(frame_path)
            w, h = img.size
            m = max(w, h)
            if max_res > 0 and m > max_res:
                scale = max_res / float(m)
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                img = img.resize((nw, nh), Image.Resampling.LANCZOS)
            frames.append(img)

        if not frames:
            raise ValueError(f"No decodable frames in folder: {frames_dir}")

        fps = target_fps if target_fps and target_fps > 0 else 15
        return frames, fps

    def __call__(self, components, state: PipelineState):
        s = self.get_block_state(state)
        frames, fps = self._read_frames_from_folder(
            s.frames_dir,
            process_length=s.process_length,
            target_fps=s.target_fps,
            max_res=s.max_res,
        )

        s.frames = frames
        s.fps = fps
        self.set_block_state(state, s)
        return components, state


class NormalCrafterInputBlock(ConditionalPipelineBlocks):
    block_names = ["video_input", "folder_input"]
    block_classes = [VideoInputBlock, FolderSequenceInputBlock]
    block_trigger_inputs = ["video", "frames_dir"]
    default_block_name = "video_input"

    @property
    def description(self) -> str:
        return "Select video file/list input or frame-folder input."

    def select_block(self, **kwargs) -> str | None:
        frames_dir = kwargs.get("frames_dir")
        video = kwargs.get("video")

        if isinstance(frames_dir, str) and frames_dir.strip():
            return "folder_input"
        if video is not None:
            return "video_input"
        return None


class NormalCrafterInferBlock(ModularPipelineBlocks):
    """
    Diffusers-only inference block using HF components.
    """

    DEFAULT_NORMALCRAFTER_WEIGHTS = "Yanrui95/NormalCrafter"
    DEFAULT_BASE_SVD_WEIGHTS = "stabilityai/stable-video-diffusion-img2vid-xt"

    @property
    def description(self) -> str:
        return "Run NormalCrafter-like inference using HF-loaded SVD-compatible components."

    @property
    def expected_components(self):
        return [
            ComponentSpec(
                name="vae",
                type_hint=AutoencoderKLTemporalDecoder,
                repo=self.DEFAULT_NORMALCRAFTER_WEIGHTS,
                subfolder="vae",
            ),
            ComponentSpec(
                name="image_encoder",
                type_hint=CLIPVisionModelWithProjection,
                repo=self.DEFAULT_BASE_SVD_WEIGHTS,
                subfolder="image_encoder",
            ),
            ComponentSpec(
                name="feature_extractor",
                type_hint=CLIPImageProcessor,
                repo=self.DEFAULT_BASE_SVD_WEIGHTS,
                subfolder="feature_extractor",
            ),
            ComponentSpec(
                name="scheduler",
                type_hint=EulerDiscreteScheduler,
                repo=self.DEFAULT_BASE_SVD_WEIGHTS,
                subfolder="scheduler",
            ),
        ]

    @property
    def inputs(self) -> List[InputParam]:
        return [
            InputParam(
                "frames",
                type_hint=List[Image.Image],
                required=True,
                description="Frames produced by the video input block.",
            ),
            InputParam(
                "fps",
                type_hint=int,
                required=False,
                default=15,
                description="Effective FPS from the video input block.",
            ),
            InputParam("window_size", type_hint=int, default=14),
            InputParam("time_step_size", type_hint=int, default=10),
            InputParam("decode_chunk_size", type_hint=int, default=7),
            InputParam("seed", type_hint=int, default=42),
            InputParam(
                "cpu_offload",
                type_hint=str,
                default="model",
                description="None, model, or sequential.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> List[OutputParam]:
        return [
            OutputParam(
                "normal_frames",
                type_hint=List[Image.Image],
                description="Output frames from the diffusion pipeline.",
                metadata={"thund": {"display": "video", "preview": True}},
            ),
        ]

    def __call__(self, components, state: PipelineState):
        s = self.get_block_state(state)
        import torch
        from .custom_pipeline import NormalCrafterPipeline
        from .custom_unet import DiffusersUNetSpatioTemporalConditionModelNormalCrafter

        torch.manual_seed(int(s.seed))
        components.load_components(
            names=["vae", "image_encoder", "feature_extractor", "scheduler"],
        )

        # Keep UNet dtype aligned with loaded HF components to avoid Half/Float matmul mismatches.
        target_dtype = next(components.image_encoder.parameters()).dtype

        unet = DiffusersUNetSpatioTemporalConditionModelNormalCrafter.from_pretrained(
            self.DEFAULT_NORMALCRAFTER_WEIGHTS,
            subfolder="unet",
            low_cpu_mem_usage=True,
            torch_dtype=target_dtype,
        )

        pipe = NormalCrafterPipeline(
            vae=components.vae,
            image_encoder=components.image_encoder,
            unet=unet,
            scheduler=components.scheduler,
            feature_extractor=components.feature_extractor,
        )

        if s.cpu_offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif s.cpu_offload == "model":
            pipe.enable_model_cpu_offload()
        elif s.cpu_offload in ("none", "", None):
            pipe.to("cuda")
        else:
            raise ValueError(f"Unknown cpu_offload value: {s.cpu_offload}")

        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

        input_frames = getattr(s, "frames", None)
        if not input_frames:
            raise ValueError("Missing `frames` from previous block.")

        with torch.inference_mode():
            pred = pipe(
                images=input_frames,
                decode_chunk_size=s.decode_chunk_size,
                time_step_size=s.time_step_size,
                window_size=s.window_size,
            ).frames

        if isinstance(pred, np.ndarray):
            # NormalCrafterPipeline returns np in range [-1, 1] with batch dim.
            if pred.ndim == 5:
                pred = pred[0]
            pred = np.clip((pred + 1.0) * 0.5, 0.0, 1.0)
            pred = (pred * 255.0).astype(np.uint8)
            out_frames = [Image.fromarray(frame).convert("RGB") for frame in pred]
        else:
            out_frames = list(pred)

        s.normal_frames = out_frames
        self.set_block_state(state, s)
        return components, state


class NormalCrafterVideoBlock(SequentialPipelineBlocks):
    block_names = ["input", "infer"]
    block_classes = [NormalCrafterInputBlock, NormalCrafterInferBlock]

    @property
    def description(self) -> str:
        return "Sequential modular pipeline for NormalCrafter-style video output via video or frame-folder input."
