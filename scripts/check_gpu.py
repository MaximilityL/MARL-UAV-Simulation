#!/usr/bin/env python3
"""Inspect PyTorch/ROCm GPU availability for this project environment."""

from __future__ import annotations

import os
import platform
import pwd
import grp

from _common import bootstrap_project

bootstrap_project()

import torch


def configured_in_group(group_name: str) -> bool:
    """Return whether the current user is configured to belong to a named Unix group."""
    user_name = pwd.getpwuid(os.getuid()).pw_name
    try:
        group = grp.getgrnam(group_name)
    except KeyError:
        return False
    if os.getgid() == group.gr_gid:
        return True
    return user_name in group.gr_mem


def active_in_group(group_name: str) -> bool:
    """Return whether the current process is actively running with a named Unix group."""
    try:
        target_gid = grp.getgrnam(group_name).gr_gid
    except KeyError:
        return False
    return target_gid == os.getgid() or target_gid in os.getgroups()


def device_access(path: str) -> str:
    """Report whether the current process can open a device node."""
    try:
        fd = os.open(path, os.O_RDWR)
        os.close(fd)
        return "ok"
    except FileNotFoundError:
        return "missing"
    except PermissionError:
        return "permission-denied"
    except OSError as exc:
        return f"os-error:{exc.errno}"


def main() -> int:
    configured_render = configured_in_group("render")
    configured_video = configured_in_group("video")
    active_render = active_in_group("render")
    active_video = active_in_group("video")
    dev_kfd = device_access("/dev/kfd")
    render_node = device_access("/dev/dri/renderD128")

    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={getattr(torch.version, 'cuda', None)}")
    print(f"torch_hip={getattr(torch.version, 'hip', None)}")
    print(f"user={pwd.getpwuid(os.getuid()).pw_name}")
    print(f"configured_in_render_group={configured_render}")
    print(f"active_in_render_group={active_render}")
    print(f"configured_in_video_group={configured_video}")
    print(f"active_in_video_group={active_video}")
    print(f"effective_gids={','.join(str(gid) for gid in sorted(set([os.getgid(), *os.getgroups()])))}")
    print(f"dev_kfd_access={dev_kfd}")
    print(f"renderD128_access={render_node}")

    if getattr(torch.version, "hip", None) and dev_kfd == "permission-denied":
        if configured_render and not active_render:
            print(
                "hint=Your user is already listed in the 'render' group, but this login session has not "
                "picked it up yet. Log out and back in, or launch with sg render -c 'python scripts/train.py "
                "--config configs/default.yaml'."
            )
        else:
            print(
                "hint=ROCm needs access to /dev/kfd. Add your user to the 'render' and 'video' groups, then "
                "start a new login session."
            )

    is_available = torch.cuda.is_available()
    print(f"cuda_available={is_available}")
    print(f"cuda_device_count={torch.cuda.device_count()}")
    if not is_available:
        return 0

    for device_idx in range(torch.cuda.device_count()):
        print(f"device_{device_idx}={torch.cuda.get_device_name(device_idx)}")

    tensor = torch.ones(4, device="cuda")
    print(f"test_tensor_device={tensor.device}")
    print(f"test_tensor_sum={float(tensor.sum().item())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
