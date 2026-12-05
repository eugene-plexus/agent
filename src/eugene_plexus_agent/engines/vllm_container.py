"""vLLM from its official container image: the images and the launch (row 42).

`specs/docs/design/rows/row-42.md`. The same `vllm serve` arguments the
native path builds (`VllmAdapter._serve_args`), after the image's `vllm`
entrypoint, inside `docker run` (or `podman run`) with:

- the model's own folder bind-mounted **read only** at `/models/<name>`, and a
  drafting companion's folder the same way when it is elsewhere; nothing else
  of the host's files but a per-runtime compile cache;
- the port published on loopback, or on the host the profile names, as a
  native runtime binds;
- `--shm-size` (a profile field), never `--ipc=host`;
- `--gpus` (or Podman's CDI devices, or AMD's device nodes) from the cards
  this launch uses;
- the profile's environment as `-e NAME` pairs whose values ride in the
  CLI's own environment, so no value is ever in a command line;
- `--pull never`: an image is pulled only by an install, with progress.

The image is named by digest, always: the one this release pins for the
machine's GPUs (`vllm_images.json`, equal to specs `release/manifest.json`
`vllmImages`), or the owner's `vllmContainerImage`.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from .._generated.models import (
    Accelerator,
    HostAccelerator,
    RuntimeSpec,
)
from . import same_answer, speculation
from .base import default_model_alias
from .container_base import (
    DEFAULT_SHM_GIB,
    KEY_SHM,
    KEY_SOURCE,
    MODELS,
    SOURCE_BINARY,
    SOURCE_CONTAINER,
    VARIANT_CUSTOM,
    ContainerLaunch,
    Context,
    Gpu,
    ImageChoice,
    Mount,
    Pinned,
    build_run_argv,
    by_digest,
    detect_container_runtime,
    folder_of,
    gpu_args,
    gpu_for,
    inside,
    map_container_path,
    mount_readonly_folder,
    publish_port,
    resolve_image_choice,
    safe,
    shm_size_arg,
    steers_the_cli,
    validate_container_env,
)

#: The agent's expert override for the image (`state.py`).
CONFIG_IMAGE_KEY = "vllmContainerImage"

#: Where vLLM listens inside the container; the host side is the runtime's port.
CONTAINER_PORT = 8000
CACHE_TARGET = "/root/.cache/vllm"


@functools.cache
def pinned_images() -> dict[str, Pinned]:
    raw = json.loads(Path(__file__).with_name("vllm_images.json").read_text(encoding="utf-8"))
    return {
        variant: Pinned(
            variant=variant,
            image=str(entry["image"]),
            version=str(entry["version"]),
            untested=bool(entry.get("untested")),
        )
        for variant, entry in raw.items()
        if isinstance(entry, dict)
    }


def _major(version: str | None) -> int | None:
    try:
        return int((version or "").partition(".")[0])
    except ValueError:
        return None


def pinned_for(host: HostAccelerator) -> Pinned:
    """The pinned image for this machine's GPUs: AMD's for ROCm (untested,
    offered), CUDA 12's for a driver that says CUDA 12, else CUDA 13's."""
    images = pinned_images()
    if host.accelerator is Accelerator.rocm:
        return images["rocm"]
    major = _major(host.acceleratorVersion)
    if host.accelerator is Accelerator.cuda and major is not None and major < 13:
        return images["cuda12"]
    return images["cuda"]


def image_choice(get_config: Callable[[str], Any] | None, host: HostAccelerator) -> ImageChoice:
    """The owner's `vllmContainerImage` when set, else the pinned image.

    Raises ValueError for an owner's image not named by digest: a moving tag
    would run something nobody chose."""
    return resolve_image_choice(get_config, CONFIG_IMAGE_KEY, host, pinned_for)


def plan_launch(
    spec: RuntimeSpec,
    port: int,
    context: Context,
    serve_args: Callable[[RuntimeSpec], list[str]],
) -> ContainerLaunch:
    """The `docker run` for this runtime. `spec` carries the paths as this
    machine opens them; `serve_args` builds `serve <model> ...` for the spec
    as the container sees it.

    Raises ValueError for a declaration a container cannot honour (a tokenizer
    outside the model's folder, a variable name that is not one)."""
    from .. import container_runtime

    flags = dict(spec.flags or {})
    model_mount, inside_path, model_place = mount_readonly_folder(spec.modelPath)
    mounts = [model_mount]
    places: list[tuple[str, PurePosixPath]] = [model_place]

    draft = speculation.companion(flags)
    if draft is not None:
        local = map_container_path(draft, places)
        if local is None:
            draft_mount, local, draft_place = mount_readonly_folder(draft, prefix="draft-")
            mounts.append(draft_mount)
            places.append(draft_place)
        flags[speculation.DRAFT_MODEL_KEY] = local

    tokenizer = flags.get("tokenizer")
    if isinstance(tokenizer, str) and tokenizer:
        local = map_container_path(tokenizer, places)
        if local is None:
            raise ValueError(
                f"The tokenizer {tokenizer} is outside the model's folder, and a container "
                "is given only the model's folder. Put it in the model's folder, or run "
                "this model with your own vLLM (Source: My own vLLM)."
            )
        flags["tokenizer"] = local

    cache = context.cache_root / container_runtime.safe_name(spec.name)
    cache.mkdir(parents=True, exist_ok=True)
    mounts.append(Mount(str(cache), CACHE_TARGET, readonly=False))

    inside_spec = spec.model_copy(
        update={
            "modelPath": inside_path,
            "host": "0.0.0.0",  # inside the container; the publish below decides who reaches it
            "port": CONTAINER_PORT,
            "modelAlias": spec.modelAlias or default_model_alias(spec.modelPath),
            "flags": flags,
        }
    )

    container_env: dict[str, str] = {"HF_HUB_OFFLINE": "1"}
    if context.wsl:
        # Docker Desktop's kernel is WSL 2's: vLLM turns pinned memory off there
        # and then needs it (`VllmAdapter.default_env`).
        container_env["VLLM_WSL2_ENABLE_PIN_MEMORY"] = "1"
    if same_answer.KEY in flags:
        container_env[same_answer.VLLM_ENV] = str(int(flags.get(same_answer.KEY) is True))
    validated_env, pins = validate_container_env(spec.env, gpu=context.gpu, engine_label="vLLM")
    container_env.update(validated_env)

    name, argv = build_run_argv(
        context=context,
        runtime_name=spec.name,
        host=spec.host,
        host_port=port,
        container_port=CONTAINER_PORT,
        shm_size=shm_size_arg(flags),
        mounts=mounts,
        pins=pins,
        env_names=container_env,
        entrypoint="vllm",
        engine_args=serve_args(inside_spec),
    )

    env = dict(context.base_env)
    env.update(container_env)
    return ContainerLaunch(argv=argv, env=env, name=name, image=context.image, mounts=mounts)


__all__ = [
    "CACHE_TARGET",
    "CONFIG_IMAGE_KEY",
    "CONTAINER_PORT",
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
    "image_choice",
    "inside",
    "pinned_for",
    "pinned_images",
    "plan_launch",
    "publish_port",
    "safe",
    "shm_size_arg",
    "steers_the_cli",
    "validate_container_env",
]
