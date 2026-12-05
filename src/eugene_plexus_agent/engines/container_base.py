"""Reusable container launch and validation primitives for containerized engines.

Shared audited base for engines that run inside Docker or Podman containers
(vLLM and future container engines). Enforces the security invariants every
containerized engine relies on:

- images are always pinned or configured by immutable digest (`by_digest`);
- host paths are bind-mounted read-only via CSV-escaped `--mount` specs
  (never `-v`, never host sockets, never `--privileged` or `--ipc=host`);
- container environment variable names are validated and any variable that
  would steer the container CLI itself (`DOCKER_*`, `PODMAN_*`, `LD_*`,
  `PATH`, proxies, etc.) is refused (`steers_the_cli`);
- environment values ride in the CLI's own environment (`-e NAME`), never
  on the command line;
- containers always run with `--rm`, `--pull never`, and
  `--security-opt no-new-privileges`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from .._generated.models import (
    Accelerator,
    ContainerImageSource,
    ContainerRuntimeKind,
    HostAccelerator,
)

if TYPE_CHECKING:
    from .. import container_runtime

#: The profile's choice between the image and the owner's own binary.
KEY_SOURCE = "source"
SOURCE_CONTAINER = "container"
SOURCE_BINARY = "binary"
#: Shared memory for the container, GiB.
KEY_SHM = "shmSizeGiB"
DEFAULT_SHM_GIB = 8
VARIANT_CUSTOM = "custom"

MODELS = PurePosixPath("/models")

_DIGEST = re.compile(r"(?:[a-z0-9][a-z0-9._/:-]*@)?sha256:[0-9a-f]{64}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
#: Variables the `docker`/`podman` CLI reads for itself: which daemon, which
#: credentials, which program and libraries. A profile may not set them.
_CLI_PREFIXES = ("DOCKER_", "PODMAN_", "CONTAINERS_", "CONTAINER_", "BUILDKIT_", "LD_", "DYLD_")
_CLI_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "XDG_RUNTIME_DIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "REGISTRY_AUTH_FILE",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "all_proxy",
        "TMPDIR",
    }
)
#: The variable that chooses NVIDIA cards; it becomes device options instead.
_NVIDIA_PINS = "CUDA_VISIBLE_DEVICES"


def steers_the_cli(name: str) -> bool:
    """Whether `name` would steer the docker/podman CLI itself instead of the engine."""
    return name in _CLI_NAMES or name.upper().startswith(_CLI_PREFIXES)


def by_digest(reference: str) -> bool:
    """`name@sha256:<64 hex>`, or a local image ID `sha256:<64 hex>`."""
    return bool(_DIGEST.fullmatch(reference))


def validate_container_env(
    declared: Mapping[str, object] | None,
    *,
    gpu: Gpu,
    engine_label: str = "the engine",
) -> tuple[dict[str, str], str | None]:
    """Validate profile environment variables for a container launch.

    Pops `CUDA_VISIBLE_DEVICES` into device pins when `gpu is Gpu.nvidia`,
    rejects invalid variable names and any name that would steer the container
    CLI itself, and returns `(validated_env, nvidia_pins)`.
    """
    env = {k: str(v) for k, v in (declared or {}).items()}
    pins = env.pop(_NVIDIA_PINS, None) if gpu is Gpu.nvidia else None
    for name in env:
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"{name!r} is not a variable name a container accepts")
        if steers_the_cli(name):
            # Values ride in the CLI's own environment (`-e NAME`), so one of
            # these would choose the daemon, its credentials or the program.
            raise ValueError(
                f"{name} would steer the container program itself, not {engine_label} inside the "
                "container; remove it from this runtime's environment"
            )
    return env, pins


@dataclass(frozen=True)
class Pinned:
    variant: str
    image: str
    version: str
    untested: bool = False


@dataclass(frozen=True)
class ImageChoice:
    """What a pull fetches now."""

    image: str
    version: str | None
    source: ContainerImageSource
    variant: str
    untested: bool = False


def resolve_image_choice(
    get_config: Callable[[str], Any] | None,
    config_key: str,
    host: HostAccelerator,
    pinned_for_host: Callable[[HostAccelerator], Pinned],
) -> ImageChoice:
    """The owner's configured image when set, else the pinned image for `host`.

    Raises ValueError for an owner's image not named by digest: a moving tag
    would run something nobody chose.
    """
    configured = get_config(config_key) if get_config is not None else None
    if isinstance(configured, str) and configured.strip():
        reference = configured.strip()
        if not by_digest(reference):
            raise ValueError(
                f"{config_key} must name the image by digest "
                f"(name@sha256:<64 hex digits>), not {reference!r}"
            )
        return ImageChoice(reference, None, ContainerImageSource.configured, VARIANT_CUSTOM)
    pinned = pinned_for_host(host)
    return ImageChoice(
        pinned.image,
        pinned.version,
        ContainerImageSource.pinned,
        pinned.variant,
        pinned.untested,
    )


class Gpu(StrEnum):
    """Which cards a container is given."""

    nvidia = "nvidia"
    rocm = "rocm"
    none = "none"


def gpu_for(host: HostAccelerator | None, containers_see_gpus: bool) -> Gpu:
    """AMD's device nodes on a ROCm host; NVIDIA's when the host has an NVIDIA
    card or the container runtime says GPUs reach it; nothing on a machine
    with neither (a CPU runner), where the engine says what it found."""
    accelerator = host.accelerator if host is not None else None
    if accelerator is Accelerator.rocm:
        return Gpu.rocm
    if accelerator is Accelerator.cuda or containers_see_gpus:
        return Gpu.nvidia
    return Gpu.none


def detect_container_runtime(*, max_age: float | None = None) -> container_runtime.Found:
    """Return the cached (or refreshed) Docker/Podman runtime detection."""
    from .. import container_runtime

    if max_age is None:
        return container_runtime.current()
    return container_runtime.current(max_age=max_age)


@dataclass(frozen=True)
class Context:
    """What a container launch needs beyond the runtime's own declaration."""

    cli: str
    kind: ContainerRuntimeKind
    image: str
    #: This agent's label value (`container_runtime.agent_id`).
    agent: str
    node: str | None
    #: `<agent data>/<engine>-cache`; each runtime gets its own folder below it.
    cache_root: Path
    gpu: Gpu
    #: The daemon's kernel is WSL 2's (Docker Desktop on Windows).
    wsl: bool
    #: The CLI's own environment (`DOCKER_HOST` and the like).
    base_env: Mapping[str, str]
    #: Every `--long-flag` this image's help output lists, or None.
    offered: Callable[[], frozenset[str] | None] = field(default=lambda: None)


@dataclass(frozen=True)
class Mount:
    source: str
    target: str
    readonly: bool

    def arg(self) -> str:
        """`--mount`'s value. Docker reads it as CSV, so a field holding a
        comma or a quote is quoted."""
        fields = ["type=bind", f"source={self.source}", f"target={self.target}"]
        if self.readonly:
            fields.append("readonly")
        return ",".join(
            '"' + f.replace('"', '""') + '"' if ("," in f or '"' in f) else f for f in fields
        )


@dataclass(frozen=True)
class ContainerLaunch:
    argv: list[str]
    #: The CLI's environment, the container's values included.
    env: dict[str, str]
    name: str
    image: str
    mounts: list[Mount]


def safe(name: str) -> str:
    return _UNSAFE.sub("-", name).strip("-.") or "model"


def inside(path: str, folder: str) -> str | None:
    """`path` relative to `folder` in `/` form, "" for the folder itself, or
    None when it is not inside it (links resolved, so one pointing out is out)."""
    try:
        relative = os.path.relpath(os.path.realpath(path), os.path.realpath(folder))
    except ValueError:  # another drive
        return None
    if relative == ".":
        return ""
    if relative == ".." or relative.startswith(".." + os.sep) or os.path.isabs(relative):
        return None
    return PurePosixPath(*Path(relative).parts).as_posix()


def folder_of(path: str) -> tuple[str, str]:
    """(the folder to mount, the name inside it) for a model path."""
    if os.path.isdir(path):
        return path, ""
    return os.path.dirname(path) or ".", os.path.basename(path)


def map_container_path(path: str, places: Sequence[tuple[str, PurePosixPath]]) -> str | None:
    """Translate a host path into its container path if it lies inside a mounted place."""
    for source, at in places:
        relative = inside(path, source)
        if relative is not None:
            return (at / relative).as_posix() if relative else at.as_posix()
    return None


def mount_readonly_folder(
    path: str, *, prefix: str = ""
) -> tuple[Mount, str, tuple[str, PurePosixPath]]:
    """Prepare a read-only `/models/<prefix><name>` bind mount for a file or folder."""
    folder, inner = folder_of(path)
    segment = f"{prefix}{safe(os.path.basename(os.path.normpath(folder)))}"
    target = MODELS / segment
    mount = Mount(folder, target.as_posix(), readonly=True)
    inside_path = (target / inner).as_posix() if inner else target.as_posix()
    return mount, inside_path, (folder, target)


def publish_port(host: str | None, host_port: int, container_port: int) -> str:
    bind = host or "127.0.0.1"
    if bind == "localhost":
        bind = "127.0.0.1"
    if ":" in bind:
        bind = f"[{bind.strip('[]')}]"
    return f"{bind}:{host_port}:{container_port}"


def shm_size_arg(flags: Mapping[str, object], *, default_gib: int = DEFAULT_SHM_GIB) -> str:
    value = flags.get(KEY_SHM)
    size = (
        float(value)
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0
        else float(default_gib)
    )
    return f"{int(size)}g" if size.is_integer() else f"{int(size * 1024)}m"


def gpu_args(kind: ContainerRuntimeKind, gpu: Gpu, pins: str | None) -> list[str]:
    if gpu is Gpu.rocm:
        return ["--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video"]
    if gpu is Gpu.none:
        return []
    ids = None if pins is None else [t.strip() for t in pins.split(",") if t.strip()]
    if ids is not None and not ids:
        return []  # pinned to no card
    if kind is ContainerRuntimeKind.podman:
        out: list[str] = []
        for card in ids or ["all"]:
            out += ["--device", f"nvidia.com/gpu={card}"]
        return out
    # Docker parses `--gpus` as CSV: a list of devices is quoted inside the value.
    return ["--gpus", "all" if ids is None else '"device=' + ",".join(ids) + '"']


def build_run_argv(
    *,
    context: Context,
    runtime_name: str,
    host: str | None,
    host_port: int,
    container_port: int,
    shm_size: str,
    mounts: Sequence[Mount],
    pins: str | None,
    env_names: Iterable[str],
    entrypoint: str | None,
    engine_args: Sequence[str],
) -> tuple[str, list[str]]:
    """Build an audited `docker run` / `podman run` argv and return `(name, argv)`."""
    from .. import container_runtime

    name = container_runtime.container_name(context.agent, runtime_name)
    argv = [context.cli, "run", "--rm", "--name", name]
    argv += ["--label", f"{container_runtime.LABEL_AGENT}={context.agent}"]
    argv += ["--label", f"{container_runtime.LABEL_RUNTIME}={runtime_name}"]
    if context.node:
        argv += ["--label", f"{container_runtime.LABEL_NODE}={context.node}"]
    argv += ["--pull", "never", "--security-opt", "no-new-privileges"]
    argv += ["--shm-size", shm_size]
    argv += ["-p", publish_port(host, host_port, container_port)]
    for mount in mounts:
        argv += ["--mount", mount.arg()]
    argv += gpu_args(context.kind, context.gpu, pins)
    for variable in env_names:
        argv += ["-e", variable]
    if entrypoint is not None:
        argv += ["--entrypoint", entrypoint]
    argv += [context.image, *engine_args]
    return name, argv


__all__ = [
    "DEFAULT_SHM_GIB",
    "KEY_SHM",
    "KEY_SOURCE",
    "MODELS",
    "SOURCE_BINARY",
    "SOURCE_CONTAINER",
    "VARIANT_CUSTOM",
    "ContainerLaunch",
    "Context",
    "Gpu",
    "ImageChoice",
    "Mount",
    "Pinned",
    "build_run_argv",
    "by_digest",
    "detect_container_runtime",
    "folder_of",
    "gpu_args",
    "gpu_for",
    "inside",
    "map_container_path",
    "mount_readonly_folder",
    "publish_port",
    "resolve_image_choice",
    "safe",
    "shm_size_arg",
    "steers_the_cli",
    "validate_container_env",
]
