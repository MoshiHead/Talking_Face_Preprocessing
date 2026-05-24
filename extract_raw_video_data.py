"""
extract_raw_video_data.py  —  multi-GPU / parallel-FFmpeg edition
==================================================================
Converts raw cropped-face videos to:
  • 25 fps video  (GPU-accelerated CUDA decode + libx264 encode, CPU fallback)
  • 16 kHz mono WAV audio  (CPU, inherently fast)
  • per-frame PNG images   (GPU-accelerated CUDA decode, CPU PNG encode)

Multi-GPU strategy:
  - ThreadPoolExecutor runs `num_workers` FFmpeg sub-processes in parallel.
  - GPU device IDs are round-robin assigned to workers so all cards stay busy.
  - `-hwaccel cuda -hwaccel_device N` enables hardware decode on the Nth GPU.
  - If the FFmpeg build lacks CUDA support the command returns a non-zero code
    and we transparently retry with a pure-CPU fallback command.

Typical usage (5× RTX A4000):
    python extract_raw_video_data.py \\
        --source_folder   data_processing/cropped_faces/ \\
        --num_gpus 5 --num_workers 10
"""

import os
import sys
import subprocess
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def str2bool(v):
    """Accept both Python booleans and CLI strings like 'True'/'False'."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def _auto_gpus():
    """Return the number of visible CUDA GPUs (1 if none found)."""
    try:
        import torch
        n = torch.cuda.device_count()
        if n > 0:
            return n
    except Exception:
        pass
    return 1


def _run_ffmpeg(cmd_gpu: list, cmd_cpu: list) -> int:
    """
    Try the GPU-accelerated FFmpeg command first.
    If it fails (non-zero exit, e.g. because ffmpeg has no CUDA support),
    silently fall back to the CPU command.
    Returns the final exit code.
    """
    res = subprocess.run(cmd_gpu, capture_output=True, text=True)
    if res.returncode == 0:
        return 0

    # GPU path failed — retry with CPU command
    res = subprocess.run(cmd_cpu, capture_output=True, text=True)
    if res.returncode != 0:
        print(
            f"\n[FFmpeg ERROR] {cmd_cpu}\n{res.stderr[-600:]}",
            file=sys.stderr,
        )
    return res.returncode


# ---------------------------------------------------------------------------
# Per-file worker functions (called from threads)
# ---------------------------------------------------------------------------

def _task_convert_video(args):
    source_path, target_path, gpu_id = args
    cmd_gpu = [
        'ffmpeg', '-y',
        '-hwaccel', 'cuda', '-hwaccel_device', str(gpu_id),
        '-i', source_path,
        '-r', '25',
        target_path,
    ]
    cmd_cpu = ['ffmpeg', '-y', '-i', source_path, '-r', '25', target_path]
    return source_path, _run_ffmpeg(cmd_gpu, cmd_cpu)


def _task_convert_audio(args):
    source_path, target_path = args
    cmd = [
        'ffmpeg', '-y',
        '-i', source_path,
        '-ar', '16000', '-ac', '1',
        target_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(
            f"\n[FFmpeg ERROR] audio {source_path}\n{res.stderr[-600:]}",
            file=sys.stderr,
        )
    return source_path, res.returncode


def _task_extract_frames(args):
    source_path, frame_dir, gpu_id = args
    os.makedirs(frame_dir, exist_ok=True)
    out_pattern = os.path.join(frame_dir, '%06d.png')
    cmd_gpu = [
        'ffmpeg', '-y',
        '-hwaccel', 'cuda', '-hwaccel_device', str(gpu_id),
        '-i', source_path,
        '-vf', 'fps=25',
        out_pattern,
    ]
    cmd_cpu = ['ffmpeg', '-y', '-i', source_path, '-vf', 'fps=25', out_pattern]
    return source_path, _run_ffmpeg(cmd_gpu, cmd_cpu)


# ---------------------------------------------------------------------------
# Task-list builders
# ---------------------------------------------------------------------------

def _video_tasks(source_folder, target_folder, num_gpus):
    tasks = []
    for i, fname in enumerate(sorted(os.listdir(source_folder))):
        if not fname.lower().endswith('.mp4'):
            continue
        src = os.path.join(source_folder, fname)
        dst = os.path.join(target_folder, fname)
        if not os.path.exists(dst):
            tasks.append((src, dst, i % num_gpus))
    return tasks


def _audio_tasks(source_folder, target_folder):
    tasks = []
    for fname in sorted(os.listdir(source_folder)):
        if not fname.lower().endswith('.mp4'):
            continue
        src = os.path.join(source_folder, fname)
        wav = os.path.splitext(fname)[0] + '.wav'
        dst = os.path.join(target_folder, wav)
        if not os.path.exists(dst):
            tasks.append((src, dst))
    return tasks


def _frames_tasks(source_folder, target_folder, num_gpus):
    tasks = []
    for i, fname in enumerate(sorted(os.listdir(source_folder))):
        if not fname.lower().endswith('.mp4'):
            continue
        src = os.path.join(source_folder, fname)
        subdir = os.path.splitext(fname)[0]
        dst = os.path.join(target_folder, subdir)
        if not os.path.exists(dst):           # only skip if the output folder already exists
            tasks.append((src, dst, i % num_gpus))
    return tasks


# ---------------------------------------------------------------------------
# Parallel runner
# ---------------------------------------------------------------------------

def _run_parallel(tasks, worker_fn, description, num_workers):
    if not tasks:
        print(f"  [{description}] Nothing to do — all outputs already exist.")
        return

    errors = 0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(worker_fn, t): t for t in tasks}
        with tqdm(total=len(tasks), desc=description, dynamic_ncols=True) as pbar:
            for fut in as_completed(futures):
                _, rc = fut.result()
                if rc != 0:
                    errors += 1
                pbar.update(1)

    if errors:
        print(f"  [{description}] WARNING: {errors}/{len(tasks)} file(s) had errors.")
    else:
        print(f"  [{description}] Done — {len(tasks)} file(s) processed.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def convert_video_to_25fps(source_folder, target_folder, num_workers, num_gpus):
    os.makedirs(target_folder, exist_ok=True)
    tasks = _video_tasks(source_folder, target_folder, num_gpus)
    _run_parallel(tasks, _task_convert_video, "Video → 25 fps", num_workers)


def convert_audio_to_16k(source_folder, target_folder, num_workers):
    os.makedirs(target_folder, exist_ok=True)
    tasks = _audio_tasks(source_folder, target_folder)
    _run_parallel(tasks, _task_convert_audio, "Audio → 16 kHz", num_workers)


def extract_frames_to_png(source_folder, target_folder, num_workers, num_gpus):
    os.makedirs(target_folder, exist_ok=True)
    tasks = _frames_tasks(source_folder, target_folder, num_gpus)
    _run_parallel(tasks, _task_extract_frames, "Frames → PNG", num_workers)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert cropped-face videos to 25 fps / 16 kHz audio / PNG frames "
                    "using parallel GPU-accelerated FFmpeg."
    )
    parser.add_argument("--convert_video",   type=str2bool, default=True,
                        help="Convert videos to 25 fps (default: True).")
    parser.add_argument("--convert_audio",   type=str2bool, default=True,
                        help="Extract audio at 16 kHz (default: True).")
    parser.add_argument("--extract_frames",  type=str2bool, default=True,
                        help="Extract PNG frames at 25 fps (default: True).")
    parser.add_argument("--source_folder",   type=str,
                        default='data_processing/cropped_faces/',
                        help="Folder containing source .mp4 files.")
    parser.add_argument("--video_target_folder", type=str,
                        default='data_processing/specified_formats/videos/videos_25fps/')
    parser.add_argument("--audio_target_folder", type=str,
                        default='data_processing/specified_formats/audios/audios_16k/')
    parser.add_argument("--frames_target_folder", type=str,
                        default='data_processing/specified_formats/videos/video_frames/')
    parser.add_argument("--num_gpus", type=int, default=None,
                        help="Number of GPUs to use for hw-decode (default: auto-detect). "
                             "Each GPU is assigned to round-robin worker slots.")
    parser.add_argument("--num_workers", type=int, default=None,
                        help="Number of parallel FFmpeg workers (default: num_gpus × 2). "
                             "Increase for I/O-heavy workloads; decrease if NVENC session "
                             "limits are hit.")
    args = parser.parse_args()

    num_gpus   = args.num_gpus   or _auto_gpus()
    num_workers = args.num_workers or (num_gpus * 2)

    print(
        f"\n{'='*60}\n"
        f"  extract_raw_video_data  [multi-GPU / parallel-FFmpeg]\n"
        f"  GPUs: {num_gpus}  |  Workers: {num_workers}\n"
        f"{'='*60}\n"
    )

    if args.convert_video:
        convert_video_to_25fps(
            args.source_folder, args.video_target_folder,
            num_workers, num_gpus,
        )

    if args.convert_audio:
        # Audio is CPU-only but benefits from parallelism (many short files)
        convert_audio_to_16k(
            args.source_folder, args.audio_target_folder,
            num_workers,
        )

    if args.extract_frames:
        extract_frames_to_png(
            args.video_target_folder, args.frames_target_folder,
            num_workers, num_gpus,
        )

    print("\nAll steps complete.")


if __name__ == "__main__":
    main()
