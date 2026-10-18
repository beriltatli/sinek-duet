"""Hardware / runtime report for the first notebook cell."""
import platform
import subprocess
import sys


def _sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def _mem_total_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return None


def hardware_report(verbose=True):
    """Collect GPU/RAM/disk/Python/torch facts. Returns a dict (no secrets)."""
    rep = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ram_total_gb": _mem_total_gb(),
        "nvidia_smi": _sh("nvidia-smi"),
        "free_h": _sh("free -h"),
        "df_content": _sh("df -h /content"),
        "ffmpeg": _sh("ffmpeg -version | head -1"),
    }
    try:
        import torch
        rep["torch"] = torch.__version__
        rep["cuda_available"] = torch.cuda.is_available()
        if rep["cuda_available"]:
            p = torch.cuda.get_device_properties(0)
            rep["gpu_name"] = p.name
            rep["gpu_mem_gb"] = round(p.total_memory / 1e9, 1)
            rep["torch_cuda"] = torch.version.cuda
    except ImportError:
        rep["torch"] = None
        rep["cuda_available"] = False
    if verbose:
        for k in ["nvidia_smi", "free_h", "df_content"]:
            print(f"$ {k}\n{rep[k]}\n")
        for k, v in rep.items():
            if k not in ("nvidia_smi", "free_h", "df_content"):
                print(f"{k:16s}: {v}")
        if not rep["cuda_available"]:
            print("\n!! No GPU visible. In VS Code pick a GPU Colab server "
                  "(Select Kernel > Colab > New Colab Server > GPU). "
                  "Without a GPU we continue on CPU with a subgraph.")
    return rep


def summary_line(rep):
    gpu = f"{rep.get('gpu_name')} ({rep.get('gpu_mem_gb')} GB)" if rep.get("cuda_available") else "none"
    ram = f"{rep['ram_total_gb']:.1f} GB" if rep.get("ram_total_gb") else "?"
    return (f"GPU: {gpu}; RAM: {ram}; Python {rep['python']}; torch {rep.get('torch')} "
            f"(CUDA {rep.get('torch_cuda')})")
