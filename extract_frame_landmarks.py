"""
extract_frame_landmarks.py  —  multi-GPU edition
=================================================
Extracts 68 2-D facial landmarks (PIPNet / FaceBoxes) from every PNG frame
in the video-frames directory and writes one .txt file per clip.

Multi-GPU strategy:
  - The list of clip directories is shuffled for balanced load distribution.
  - Clips are split into N equal chunks, one chunk per GPU.
  - A separate OS process is spawned for each GPU (using `spawn` context,
    which is required for CUDA safety).
  - Each worker loads its own model instance on its assigned GPU and runs
    inference independently — zero inter-process synchronisation needed.
  - Model weights are pre-downloaded to disk cache in the main process
    before spawning, so workers never race to download the same file.

Typical usage (5× RTX A4000):
    python extract_frame_landmarks.py \\
        --from_dir  ./data_processing/specified_formats/videos/video_frames/ \\
        --lmd_output_dir ./data_processing/specified_formats/videos/landmarks/ \\
        --skip_existing \\
        --num_gpus 5
"""

import argparse
import os
import sys
import numpy as np
import multiprocessing as mp
from typing import List, Optional


# ---------------------------------------------------------------------------
# I/O helper
# ---------------------------------------------------------------------------

def save_lmds(dict_item: dict, txt_path: str):
    """Write landmarks dict to text file (one line per frame)."""
    with open(txt_path, 'w') as f:
        for img_name, landmarks in dict_item.items():
            f.write(img_name + " ")
            for x, y in landmarks:
                f.write(f"{int(x)}_{int(y)} ")
            f.write("\n")


# ---------------------------------------------------------------------------
# Worker — runs in a spawned subprocess, owns one GPU
# ---------------------------------------------------------------------------

def _landmark_worker(
    worker_id: int,
    gpu_id: int,
    clip_dirs: list,
    from_dir: str,
    lmd_output_dir: str,
    skip_existing: bool,
    check_and_padding: bool,
):
    """
    Spawned subprocess entry point.

    Imports are done *inside* the function so that the spawn context starts a
    clean Python interpreter with no inherited CUDA state.
    """
    # ---- deferred imports (inside spawned process) -------------------------
    import torch
    import cv2
    import torchlm
    from torchlm.tools import faceboxesv2
    from torchlm.models import pipnet
    from tqdm import tqdm

    # ---- device setup -------------------------------------------------------
    if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    print(
        f"[Worker {worker_id}] Starting on {device} — "
        f"{len(clip_dirs)} clips assigned.",
        flush=True,
    )

    # ---- model initialisation on this GPU -----------------------------------
    torchlm.runtime.bind(faceboxesv2(device=device))
    torchlm.runtime.bind(
        pipnet(
            backbone="resnet18",
            pretrained=True,
            num_nb=10,
            num_lms=68,
            net_stride=32,
            input_size=256,
            meanface_type="300w",
            map_location=device,
            checkpoint=None,
        )
    )

    # ---- per-clip processing ------------------------------------------------
    for clip_dir in tqdm(
        clip_dirs,
        desc=f"GPU{gpu_id}",
        position=worker_id,
        leave=True,
        dynamic_ncols=True,
    ):
        frames_path = os.path.join(from_dir, clip_dir)
        if not os.path.isdir(frames_path):
            continue

        lmd_path = os.path.join(lmd_output_dir, f"{clip_dir}.txt")
        img_lists = sorted(
            f for f in os.listdir(frames_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        )

        # --- skip / check logic ----------------------------------------------
        if check_and_padding and os.path.exists(lmd_path):
            with open(lmd_path, 'r') as fh:
                lines = fh.readlines()
            if len(img_lists) == len(lines):
                continue
            print(
                f"\n[GPU{gpu_id}] {clip_dir}: size mismatch "
                f"{len(img_lists)}≠{len(lines)}, re-processing ...",
                flush=True,
            )
        elif skip_existing and os.path.exists(lmd_path):
            continue

        # --- frame-level inference -------------------------------------------
        current_dict: dict = {}
        last_landmarks = None

        for image_name in img_lists:
            frame = cv2.imread(os.path.join(frames_path, image_name))
            if frame is None:
                break

            landmarks, bboxes = torchlm.runtime.forward(frame)

            if len(bboxes) == 0:
                if check_and_padding:
                    if last_landmarks is None:
                        print(
                            f"\n[GPU{gpu_id}] {clip_dir}/{image_name}: "
                            "no face in first frame — skipping clip.",
                            flush=True,
                        )
                        break
                    print(
                        f"\n[GPU{gpu_id}] {clip_dir}/{image_name}: "
                        "no face — padding with last-frame landmarks.",
                        flush=True,
                    )
                    landmarks = last_landmarks
                else:
                    print(
                        f"\n[GPU{gpu_id}] {clip_dir}/{image_name}: "
                        "no face detected — stopping clip.",
                        flush=True,
                    )
                    break

            current_dict[image_name] = [(x, y) for x, y in landmarks[0][:68]]
            last_landmarks = landmarks

        save_lmds(current_dict, lmd_path)

    print(f"[Worker {worker_id} / GPU{gpu_id}] Finished.", flush=True)


# ---------------------------------------------------------------------------
# Model pre-download (main process, CPU only)
# ---------------------------------------------------------------------------

def _pre_download_models():
    """
    Download PIPNet + FaceBoxes weights to the disk cache BEFORE spawning
    worker processes, so that no two workers race to download the same file.
    The spawned workers will find the files already on disk and skip downloading.
    """
    import torch
    import torchlm
    from torchlm.tools import faceboxesv2
    from torchlm.models import pipnet

    print("Pre-caching model weights on CPU (runs once) ...", flush=True)
    cpu = torch.device("cpu")
    try:
        torchlm.runtime.bind(faceboxesv2(device=cpu))
        torchlm.runtime.bind(
            pipnet(
                backbone="resnet18",
                pretrained=True,
                num_nb=10,
                num_lms=68,
                net_stride=32,
                input_size=256,
                meanface_type="300w",
                map_location=cpu,
                checkpoint=None,
            )
        )
        print("Model weights cached.", flush=True)
    except Exception as exc:
        print(f"Pre-cache warning (non-fatal): {exc}", flush=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(
    from_dir: str,
    lmd_output_dir: str,
    skip_existing: bool,
    check_and_padding: bool,
    num_gpus: Optional[int],
    gpu_ids: Optional[List[int]],
):
    import torch

    os.makedirs(lmd_output_dir, exist_ok=True)

    # ---- resolve GPU list ---------------------------------------------------
    available = torch.cuda.device_count()
    if available == 0:
        print("No CUDA GPUs detected — running single-process on CPU.")
        gpu_list = [0]
    else:
        if gpu_ids is not None:
            gpu_list = [g for g in gpu_ids if g < available]
            if not gpu_list:
                raise ValueError(
                    f"None of the requested gpu_ids {gpu_ids} are available "
                    f"(detected {available} GPU(s))."
                )
        else:
            want = num_gpus if num_gpus else available
            gpu_list = list(range(min(want, available)))

    num_workers = len(gpu_list)
    print(
        f"\n{'='*60}\n"
        f"  extract_frame_landmarks  [multi-GPU edition]\n"
        f"  GPUs in use: {gpu_list}  |  Workers: {num_workers}\n"
        f"{'='*60}\n"
    )

    # ---- collect and shuffle clip directories for load balance --------------
    all_dirs = [
        d for d in sorted(os.listdir(from_dir))
        if os.path.isdir(os.path.join(from_dir, d))
    ]
    if not all_dirs:
        print(f"No subdirectories found in {from_dir!r} — nothing to do.")
        return

    np.random.shuffle(all_dirs)
    print(f"Clips found: {len(all_dirs)}")

    # ---- pre-download model weights before spawning -------------------------
    _pre_download_models()

    # ---- single-GPU fast path (no spawn overhead) ---------------------------
    if num_workers == 1:
        _landmark_worker(
            0, gpu_list[0],
            all_dirs, from_dir, lmd_output_dir,
            skip_existing, check_and_padding,
        )
        return

    # ---- multi-GPU: round-robin chunk distribution --------------------------
    # e.g. 5 workers, 23 clips → worker 0 gets clips 0,5,10,15,20
    #                             worker 1 gets clips 1,6,11,16,21 …
    chunks = [all_dirs[i::num_workers] for i in range(num_workers)]

    for i, (chunk, gid) in enumerate(zip(chunks, gpu_list)):
        print(f"  Worker {i} → GPU {gid} → {len(chunk)} clips")

    print("\nSpawning worker processes ...\n")
    ctx = mp.get_context("spawn")   # CUDA requires spawn (not fork)
    processes: List[mp.Process] = []

    for w_id, (chunk, gpu_id) in enumerate(zip(chunks, gpu_list)):
        p = ctx.Process(
            target=_landmark_worker,
            args=(
                w_id, gpu_id,
                chunk, from_dir, lmd_output_dir,
                skip_existing, check_and_padding,
            ),
            name=f"LandmarkWorker-GPU{gpu_id}",
            daemon=False,
        )
        p.start()
        processes.append(p)

    # ---- wait for all workers -----------------------------------------------
    for p in processes:
        p.join()

    failed = [i for i, p in enumerate(processes) if p.exitcode != 0]
    if failed:
        print(f"\n[ERROR] Worker(s) {failed} exited with errors.", file=sys.stderr)
        sys.exit(1)
    else:
        print(f"\nAll {num_workers} workers completed successfully.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract 68 facial landmarks per frame — multi-GPU edition."
    )
    parser.add_argument(
        "--from_dir", type=str,
        default="./data_processing/specified_formats/videos/video_frames/",
        help="Directory containing per-clip subdirectories of PNG frames.",
    )
    parser.add_argument(
        "--lmd_output_dir", type=str,
        default="./data_processing/specified_formats/videos/landmarks/",
        help="Output directory for landmark .txt files.",
    )
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="Skip a clip if its .txt file already exists.",
    )
    parser.add_argument(
        "--check_and_padding", action="store_true",
        help="If .txt exists but frame count mismatches, re-process and pad "
             "missing frames with the previous frame's landmarks.",
    )
    parser.add_argument(
        "--num_gpus", type=int, default=None,
        help="How many GPUs to use (default: all available). "
             "Overridden by --gpu_ids if both are given.",
    )
    parser.add_argument(
        "--gpu_ids", type=int, nargs="+", default=None,
        help="Explicit list of GPU device IDs to use, e.g. --gpu_ids 0 1 2 3 4. "
             "Takes precedence over --num_gpus.",
    )
    args = parser.parse_args()

    main(
        from_dir=args.from_dir,
        lmd_output_dir=args.lmd_output_dir,
        skip_existing=args.skip_existing,
        check_and_padding=args.check_and_padding,
        num_gpus=args.num_gpus,
        gpu_ids=args.gpu_ids,
    )
