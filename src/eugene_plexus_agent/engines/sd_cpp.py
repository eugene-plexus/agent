"""The stable-diffusion.cpp adapter: `sd-server`, the image engine (row 67a).

The sixth engine and the first that makes images. Every claim here was read
in upstream's source at `master-1206-baf0da0` (2026-12-08,
`examples/server/main.cpp`, `routes_*.cpp`, `common.cpp`,
`.github/workflows/build.yml`) and is recorded in specs
`docs/design/rows/row-67.md`, "what building found":

  * **The port opens before the model is on the card** (row 67a-4, measured
    on an RTX 5090, specs#149). `main` creates the context and then listens,
    but `--eager-load` only reads the files early: the weights reach the card
    at the first picture, and `GET /sdcpp/v1/models/status` answers
    `configured` the moment the port opens. So the supervisor makes one
    smallest picture after the first answer (`warm_up`) and the runtime is
    `loading` until it succeeds; a failed warm-up is a failed start.
  * **One image at a time.** Every generation route takes the one
    `sd_ctx_mutex`; a second request waits for the first. The companion
    driver therefore has nothing to batch.
  * **Files, and the folders it may read.** The model and each part are named
    with the same flags `sd-cli` takes (`-m`, `--diffusion-model`, `--vae`,
    `--llm`, `--t5xxl`, `--clip_l`, ...). sd-server opens any other file only
    under a model root (`--model-dir`, repeatable; `--lora-model-dir`;
    `--hires-upscalers-dir`; `async_jobs.cpp` `allowed_dgl_path`). The first
    `--model-dir` (sd-server's primary root) is an empty folder of the
    runtime's own; each Library folder, as this node opens it, follows, so a
    LoRA a request names can be read. A root is never written: sd-server
    writes only under its output folder (`<working directory>/output`), and
    `--autodl` (downloads into a root) is never passed.
  * **LoRAs are per request.** On the OpenAI-shaped route a prompt may carry
    `<sd_cpp_extra_args>{"lora": [{"path": ..., "multiplier": ...}]}`, parsed
    WITHOUT a path resolver, so an absolute path is used as written, and read
    only inside a model root. The profile's stack therefore rides to the
    companion driver, which adds it to each request (and refuses that tag in
    a person's own prompt).
  * **Releases**: tag `master-<n>-<sha>`, one to three a day, assets
    `sd-master-<sha>-bin-<platform>.zip` with a SHA-256 digest in the release
    API. Windows CUDA is built with CUDA 12.8.1 for compute capabilities
    6.1 through 12.0 and needs `cudart-sd-bin-win-cu12-x64.zip` beside it.
    There is no Linux CUDA build, and the Linux builds are made on the newest
    Ubuntu, so an older C library refuses them (`explain_exit` says so).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import struct
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import httpx

from .._generated.models import (
    Accelerator,
    Arch,
    ConfigField,
    ConfigSchema,
    ConfigValueType,
    EngineFitModel,
    EngineKind,
    EngineRecipe,
    FitModelKind,
    HostAccelerator,
    ModelFormat,
    ModelRequirement,
    ModelRequirementAuthority,
    ModelTask,
    Os,
    RuntimeMode,
    RuntimeSpec,
)
from ..child_env import child_environment
from . import sd_cpp_recipes
from .acquisition import (
    AcquisitionPlan,
    GitHubReleases,
    Release,
    ReleaseAsset,
    Unavailable,
    engine_root,
)
from .base import (
    DiscoveredBinary,
    EngineAdapter,
    NotAnswering,
    Readiness,
    Ready,
)
from .base import (
    probe_client as _probe_client,
)

log = logging.getLogger(__name__)

SD_CPP_REPO = "leejet/stable-diffusion.cpp"

_PROBE_TIMEOUT_SECONDS = 5.0
_VERSION_TIMEOUT_SECONDS = 10.0
#: The route that answers once the server listens. Cheap: it reads the
#: server's own state. It does NOT mean the model is on the card (row 67a-4).
READINESS_PATH = "/sdcpp/v1/models/status"
#: Row 67a-4: the warm-up picture's route. sd-server's A1111-style route runs
#: the same generation as the native job route (`generate_server_images`) but
#: answers with the picture and keeps nothing; a native job is kept, picture
#: included, for `--completed-ttl-seconds` (600 s) under an id made of the
#: time and a counter.
WARM_UP_PATH = "/sdapi/v1/txt2img"
#: The smallest side sd-server takes (`/sdcpp/v1/capabilities` `limits`).
WARM_UP_SIDE = 64
_WARM_UP_CAPS_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
#: The picture itself has no limit of its own: a large model from a slow disk
#: loads in minutes, and the startup budget flags a load that runs on.
_WARM_UP_TIMEOUT = httpx.Timeout(None, connect=5.0)

_TAG_RE = re.compile(r"^master-(\d+)-([0-9a-f]+)$")
_ASSET_RE = re.compile(r"^sd-master-[0-9a-f]+-bin-(?P<variant>.+)\.zip$")
_CUDART_RE = re.compile(r"^cudart-sd-bin-win-cu(?P<major>\d+)-(?P<arch>x64|arm64)\.zip$")
_VERSION_RE = re.compile(r"master-\d+-[0-9a-f]+")

#: The lowest compute capability the Windows CUDA 12 build carries code for:
#: upstream's `CMAKE_CUDA_ARCHITECTURES='61;70;75;80;86;89;90;100;120'`
#: (build.yml at master-1206-baf0da0), each real code plus PTX. An RTX 5090
#: (12.0) is in it; a Maxwell card (5.x) is not.
CUDA12_LOWEST_CAPABILITY = (6, 1)

#: sd.cpp's flag for each slot id, where its spelling is not `--<slot>`. A slot
#: id from a newer recipe that is not here is passed as `--<slot>` with `_`
#: written `-`, which is how upstream spells every newer flag; sd.cpp refuses
#: an unknown one by name, and `explain_exit` shows that.
_SLOT_FLAGS: dict[str, str] = {
    "model": "-m",
    "diffusion_model": "--diffusion-model",
    "high_noise_diffusion_model": "--high-noise-diffusion-model",
    "uncond_diffusion_model": "--uncond-diffusion-model",
    "embeddings_connectors": "--embeddings-connectors",
    "audio_vae": "--audio-vae",
    "audio_encoder": "--audio-encoder",
    "control_net": "--control-net",
    "vae": "--vae",
    "tae": "--tae",
    "taesd": "--taesd",
    "llm": "--llm",
    "llm_vision": "--llm_vision",
    "clip_l": "--clip_l",
    "clip_g": "--clip_g",
    "clip_vision": "--clip_vision",
    "t5xxl": "--t5xxl",
    "tokenizer": "--tokenizer",
}
#: The slots that name the model itself: `modelPath` fills them, so a value
#: in `RuntimeSpec.slots` only says which flag it takes.
_WEIGHT_SLOTS = ("model", "diffusion_model")

#: Tensor-name prefixes of the parts a whole checkpoint carries inside it
#: (SD1/SDXL/SD3 single files): its VAE and text encoders. A file without any
#: holds the diffusion network alone and is passed as `--diffusion-model`.
_BUNDLED_PARTS = (
    "first_stage_model.",
    "cond_stage_model.",
    "conditioner.",
    "text_encoders.",
)


def slot_flag(slot: str) -> str:
    """sd.cpp's flag for an image model's part, by the engine's slot id."""
    return _SLOT_FLAGS.get(slot) or "--" + slot.replace("_", "-")


def _safetensors_names(path: Path) -> list[str] | None:
    try:
        with path.open("rb") as stream:
            (size,) = struct.unpack("<Q", stream.read(8))
            if size <= 0 or size > 100 * 1024 * 1024:
                return None
            header = json.loads(stream.read(size))
    except (OSError, ValueError, struct.error):
        return None
    return [k for k in header if k != "__metadata__"] if isinstance(header, dict) else None


def whole_checkpoint(path: str) -> bool | None:
    """Whether the file at `path` (as this node opens it) is a whole checkpoint,
    VAE and text encoders inside; None when it cannot be read.

    A folder is a diffusers layout, which sd.cpp opens with `-m`.
    """
    from ..gguf_context import tensor_names

    target = Path(path)
    if target.is_dir():
        return True
    suffix = target.suffix.lower()
    names = tensor_names(target) if suffix == ".gguf" else _safetensors_names(target)
    if names is None:
        return None
    return any(name.startswith(_BUNDLED_PARTS) for name in names)


def _gib(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _inside(child: str, root: str) -> bool:
    """Whether `child` lies in `root`, as this node spells both."""
    here = os.path.normcase(os.path.normpath(child))
    top = os.path.normcase(os.path.normpath(root))
    try:
        return os.path.commonpath([here, top]) == top
    except ValueError:  # different drives, or one relative
        return False


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _whole(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


async def _smallest_size(client: httpx.AsyncClient, url: str) -> tuple[int, int]:
    """The smallest picture the loaded model takes: sd-server's own lower
    limits, rounded up to the model's size multiple; `WARM_UP_SIDE` square
    when it cannot be asked."""
    width = height = WARM_UP_SIDE
    multiple = 8
    try:
        response = await client.get(f"{url}/sdcpp/v1/capabilities", timeout=_WARM_UP_CAPS_TIMEOUT)
        body = response.json() if response.is_success else {}
    except (httpx.HTTPError, ValueError):
        body = {}
    if isinstance(body, dict):
        limits = _mapping(body.get("limits"))
        width = max(width, _whole(limits.get("min_width")) or 0)
        height = max(height, _whole(limits.get("min_height")) or 0)
        recipe = _mapping(_mapping(body.get("runtime")).get("runtime_recipe"))
        multiple = _whole(recipe.get("size_multiple")) or multiple
    return (math.ceil(width / multiple) * multiple, math.ceil(height / multiple) * multiple)


def _answer_words(response: httpx.Response) -> str:
    """sd-server's own words from an answer: `{"error": ...}`, or
    `{"error": "server_error", "message": ...}`, else the start of the body."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:300].strip()
    if isinstance(body, dict):
        message = body.get("message")
        error = body.get("error")
        if isinstance(message, str) and message:
            return message[:300]
        if isinstance(error, str) and error:
            return error[:300]
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return str(error["message"])[:300]
    return response.text[:300].strip()


class SdCppAdapter(EngineAdapter):
    kind = EngineKind.sd_cpp
    binary_name = "sd-server"

    model_formats = (ModelFormat.gguf, ModelFormat.safetensors)

    #: What it loads: image models, never a language model. A GGUF image model
    #: is Eugene's to judge (the file names its parts); a safetensors one is
    #: the engine's (it checks the architecture when it loads). `.ckpt` and
    #: `.pt` are not offered: they are pickles, which run code.
    accepts = (
        ModelRequirement(
            format=ModelFormat.gguf,
            task=ModelTask.image_generation,
            preference=10,
        ),
        ModelRequirement(
            format=ModelFormat.safetensors,
            task=ModelTask.image_generation,
            authority=ModelRequirementAuthority.engine,
            preference=10,
            note="stable-diffusion.cpp checks the files when it loads",
        ),
    )

    #: Weights, each resident part and a buffer by image size (the library's
    #: `FitModelKind.image`, estimates until measured on a GPU).
    fit_model = EngineFitModel(kind=FitModelKind.image)

    answers_while_loading = False
    #: A large model from a slow disk loads in minutes; past this the state
    #: stays `loading`, flagged, with a pointer at the output.
    startup_budget_seconds = 900.0
    #: Row 67a-4: the weights reach the card at the first picture.
    warms_up = True
    warm_up_detail = (
        "stable-diffusion.cpp loads the model at its first picture: making one small picture"
    )

    #: Proven on CPU builds in CI only (row 67a); GPU builds await a measured run.
    experimental = True

    releases = GitHubReleases(SD_CPP_REPO)

    # --- recipes (row 67a-2) ----------------------------------------------

    def recipes_for(self, found: DiscoveredBinary | None) -> list[EngineRecipe]:
        """The installed build's own recipes once they have been read from
        its source at its tag; none before that, with no build, or for a
        build with no release tag. Eugene keeps no copy (`sd_cpp_recipes`)."""
        tag = sd_cpp_recipes.build_tag(found.version) if found is not None else None
        if tag is None:
            return []
        return list(self.installed_recipes().get(tag) or [])

    def installed_recipes(self) -> sd_cpp_recipes.InstalledRecipes:
        """Each build's recipes, kept beside the builds by tag. Built once per
        engine root: the root can move under a test."""
        directory = self.managed_store().directory / "recipes"
        if self._recipes is None or self._recipes_dir != directory:
            self._recipes = sd_cpp_recipes.InstalledRecipes(directory)
            self._recipes_dir = directory
        return self._recipes

    _recipes: sd_cpp_recipes.InstalledRecipes | None = None
    _recipes_dir: Path | None = None

    # --- discovery --------------------------------------------------------

    def probe_version(self, binary: Path) -> str | None:
        try:
            proc = subprocess.run(
                [str(binary), "--version"],
                env=child_environment(),
                capture_output=True,
                text=True,
                timeout=_VERSION_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as e:
            log.debug("version probe for %s failed: %s", binary, e)
            return None
        for stream in (proc.stdout or "", proc.stderr or ""):
            match = _VERSION_RE.search(stream)
            if match:
                return match.group(0)
        return None

    # --- acquisition ------------------------------------------------------

    def builds(self, *, force: bool = False) -> list[Release]:
        """Upstream's `master-<n>-<sha>` builds that carry any asset, newest
        first by `<n>`, the counter the tag carries."""
        numbered = [
            (int(m.group(1)), release)
            for release in self.releases.list_releases(force=force)
            if (m := _TAG_RE.match(release.version)) and release.assets
        ]
        numbered.sort(key=lambda pair: pair[0], reverse=True)
        return [release for _, release in numbered]

    def alternatives(self, host: HostAccelerator, release: Release) -> list[str]:
        """Every build `release` publishes for this OS and CPU, by its own name."""
        return sorted(v for v in _published(release) if _fits_platform(v, host))

    def plan_acquisition(
        self, host: HostAccelerator, release: Release, *, variant: str | None = None
    ) -> AcquisitionPlan | Unavailable:
        chosen = _chosen_variant(host, release, variant)
        if isinstance(chosen, Unavailable):
            return chosen
        assets: list[ReleaseAsset] = [_published(release)[chosen]]
        runtimes: frozenset[str] = frozenset()
        if _backend(chosen) == "cuda":
            cudart = _cudart_for(release, chosen)
            if cudart is None:
                return Unavailable(
                    reason=(
                        f"release {release.version} has the CUDA build but not the CUDA "
                        "runtime that goes beside it (cudart-sd-bin-win-cu12-x64.zip)"
                    ),
                    release_bound=True,
                )
            assets.append(cudart)
            runtimes = frozenset({cudart.name})
        return AcquisitionPlan(
            version=release.version,
            variant=chosen,
            assets=tuple(assets),
            binary_name=self.binary_name,
            runtimes=runtimes,
        )

    def acquisition_note(self, host: HostAccelerator, plan: AcquisitionPlan) -> str | None:
        return _note(host, plan.variant)

    # --- launching --------------------------------------------------------

    def accepts_mode(self, mode: RuntimeMode) -> bool:
        """An image model is what this engine starts; `auto` resolves to it."""
        return mode in (RuntimeMode.auto, RuntimeMode.image)

    def build_argv(self, spec: RuntimeSpec, binary: DiscoveredBinary, port: int) -> list[str]:
        """`sd-server` on loopback (or the declared host), the model and each
        part by its own flag, every file read before the port opens, and its
        model roots (`model_roots`).

        `spec` carries this node's paths (`_launch_spec` resolved `modelPath`
        and every slot). Flags the profile set follow; `extraArgs` come last,
        so an expert's own flag wins.
        """
        slots = dict(spec.slots or {})
        argv = [
            str(binary.path),
            "--listen-ip",
            spec.host or "127.0.0.1",
            "--listen-port",
            str(port),
            self._model_flag(spec.modelPath, slots),
            spec.modelPath,
        ]
        for slot, path in slots.items():
            if slot in _WEIGHT_SLOTS or not path:
                continue
            argv += [slot_flag(slot), path]
        argv.append("--eager-load")
        for root in self.model_roots(spec):
            argv += ["--model-dir", root]
        argv += _flag_argv(spec.flags or {}, build_tag_of(binary))
        if spec.extraArgs:
            argv += list(spec.extraArgs)
        return argv

    def _model_flag(self, path: str, slots: Mapping[str, str]) -> str:
        """`-m` for a whole checkpoint or a diffusers folder, `--diffusion-model`
        for a file of the diffusion network alone: what the library's slot says,
        else what the file's tensor names say, else `-m`."""
        if "diffusion_model" in slots:
            return "--diffusion-model"
        if "model" in slots:
            return "-m"
        whole = whole_checkpoint(path)
        return "--diffusion-model" if whole is False else "-m"

    def model_roots(self, spec: RuntimeSpec) -> list[str]:
        """sd-server's `--model-dir` roots, in order (row 67a-4, call 67a-C13).

        1. The runtime's own empty folder (`model_dir`), first, because the
           first root is sd-server's primary one: catalogue ids in it carry no
           root prefix, and LoRA names in a `loras` folder in it are the
           native route's plain names. Nothing is ever in it.
        2. Each Library folder, as this node opens it: the same paths the
           companion is handed as `imageLibraryFolders`, so the engine may
           read exactly the folders the driver opens a request's LoRA in.
        3. The folder of each profile LoRA that lies in none of them: one this
           node opens from its own copy.

        A root is read, never written (module docstring). Folders the agent
        learns after the launch are roots from the next start.
        """
        from ..companions import library_folders_here

        roots = [str(self.model_dir(spec))]
        for _library, local in library_folders_here():
            if local and local not in roots:
                roots.append(local)
        for entry in spec.loras or []:
            if not entry.path or any(_inside(entry.path, root) for root in roots[1:]):
                continue
            folder = os.path.dirname(entry.path)
            if folder and folder not in roots:
                roots.append(folder)
        return roots

    def model_dir(self, spec: RuntimeSpec) -> Path:
        """An empty folder of the runtime's own, the first `--model-dir`:
        never a Library folder (the Library is the home of every model file),
        and never the default `./models` beside the binary."""
        folder = engine_root() / f"{self.kind.value}-model-dirs" / spec.name
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("could not make %s for %s: %s", folder, spec.name, e)
        return folder

    def working_directory(self, spec: RuntimeSpec, binary: DiscoveredBinary) -> str | None:
        """The binary's folder: its shared libraries and backends sit beside it."""
        if spec.workingDirectory:
            return spec.workingDirectory
        return str(binary.path.parent)

    def with_memory_budget(self, spec: RuntimeSpec, reserved_bytes: int | None) -> RuntimeSpec:
        """`--max-vram` from what admission reserved for this launch, unless the
        profile set one: sd.cpp then offloads to the processor instead of
        running out of card memory when the estimate was low."""
        flags = dict(spec.flags or {})
        if reserved_bytes is None or reserved_bytes <= 0 or flags.get("maxVramGiB") is not None:
            return spec
        flags["maxVramGiB"] = math.ceil(reserved_bytes / (1 << 30) * 10) / 10
        return spec.model_copy(update={"flags": flags})

    def companion_overrides(self, spec: RuntimeSpec) -> dict[str, object]:
        """The companion makes images, one at a time, with the profile's LoRA
        stack (paths as this node opens them; `_launch_spec` resolved them)."""
        loras = [
            f"{entry.weight if entry.weight is not None else 1.0:g} {entry.path}"
            for entry in spec.loras or []
        ]
        return {"imageModel": True, "imageLoras": loras or None}

    def companion_files(self, spec: RuntimeSpec) -> tuple[str, ...]:
        """The parts and LoRAs this declaration also loads, as declared."""
        parts = [p for s, p in (spec.slots or {}).items() if s not in _WEIGHT_SLOTS and p]
        return (*parts, *(entry.path for entry in spec.loras or []))

    def declaration_problem(self, spec: RuntimeSpec) -> str | None:
        """A part with no file, or a slot id that is not a part, refused by
        name before anything runs.

        A slot id becomes a flag (`slot_flag`), so it must be spelled as a
        slot is (lower case, digits, `_`) and must not name a flag the launch
        sets itself or a curated flag: a slot may only add a model file, never
        move the listen address, the model folder or the memory limit."""
        for slot, path in (spec.slots or {}).items():
            if not _SLOT_ID_RE.match(slot):
                return (
                    f"{slot!r} is not an image model part: a part's name is lower case "
                    "letters, digits and _ (vae, t5xxl, clip_l, ...)"
                )
            if slot_flag(slot) in _RESERVED_FLAGS:
                return (
                    f"{slot!r} is not an image model part: {slot_flag(slot)} is a setting "
                    "Eugene or the profile's flags control"
                )
            if not str(path or "").strip():
                return f"the {slot} part of this image model has no file; pick one"
        return None

    def explain_exit(self, return_code: int, output_tail: str) -> str | None:
        for signature, explanation in _EXIT_EXPLANATIONS:
            found = signature.search(output_tail)
            if found is not None:
                return explanation(found)
        return None

    # --- observing --------------------------------------------------------

    async def probe_readiness(
        self,
        base_url: str,
        *,
        established: bool = False,
        headers: dict[str, str] | None = None,
    ) -> Readiness:
        """`GET /sdcpp/v1/models/status`: any answer means the server listens.
        It does not mean the model is on the card: the supervisor then runs
        `warm_up` before it reports `ready` (row 67a-4). A refused connection
        is silence, which `interpret_readiness` reads as loading while the
        process lives."""
        del established, headers
        url = base_url.rstrip("/")
        try:
            response = await _probe_client().get(
                f"{url}{READINESS_PATH}", timeout=_PROBE_TIMEOUT_SECONDS
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            return NotAnswering(detail=str(e), reached=False)
        except httpx.HTTPError as e:
            return NotAnswering(detail=str(e), reached=True)
        if not response.is_success:
            return NotAnswering(
                detail=f"{READINESS_PATH} returned {response.status_code}", reached=True
            )
        return Ready()

    async def warm_up(self, base_url: str) -> str | None:
        """One picture, 1 step, at the smallest size the model takes, waited
        to its end: the weights reach the card at the first picture, so this
        is the load (row 67a-4, call 67a-C14). None when a picture came back;
        else what sd-server answered.

        On `WARM_UP_PATH`, which keeps nothing once it answers (no job, no
        output file); its answer is read for success and dropped."""
        url = base_url.rstrip("/")
        client = _probe_client()
        width, height = await _smallest_size(client, url)
        body = {
            "prompt": "a plain grey square",
            "steps": 1,
            "width": width,
            "height": height,
            "batch_size": 1,
            "seed": 1,
        }
        try:
            response = await client.post(
                f"{url}{WARM_UP_PATH}", json=body, timeout=_WARM_UP_TIMEOUT
            )
        except httpx.HTTPError as e:
            return (
                "stable-diffusion.cpp did not answer its first picture, which loads the model "
                f"({type(e).__name__}: {e or 'no answer'})"
            )
        words = _answer_words(response)
        if not response.is_success:
            return (
                f"stable-diffusion.cpp could not make its first picture, which loads the model: "
                f"{response.status_code} {words}"
            )
        try:
            images = response.json().get("images")
        except (ValueError, AttributeError):
            images = None
        if not isinstance(images, list) or not images:
            return (
                "stable-diffusion.cpp answered its first picture with no picture, so the "
                f"model may not have loaded: {words}"
            )
        return None

    # --- configuring ------------------------------------------------------

    def flag_schema(self) -> ConfigSchema:
        return ConfigSchema(
            component="engine:sd_cpp",
            categories={"memory": "Memory", "generation": "Image defaults"},
            fields=_FLAG_FIELDS,
        )


# --------------------------------------------------------------------------- #
# Which build
# --------------------------------------------------------------------------- #


def _published(release: Release) -> dict[str, ReleaseAsset]:
    """The server builds in `release`, by their own variant name."""
    out: dict[str, ReleaseAsset] = {}
    for asset in release.assets:
        match = _ASSET_RE.match(asset.name)
        if match:
            out[match.group("variant")] = asset
    return out


def _platform(variant: str) -> tuple[Os | None, Arch | None]:
    words = variant.lower().split("-")
    os_name: Os | None = None
    if words[0] == "win":
        os_name = Os.windows
    elif words[0] == "linux":
        os_name = Os.linux
    elif words[0] == "darwin":
        os_name = Os.macos
    arch: Arch | None = None
    if "x64" in words or "x86_64" in words:
        arch = Arch.x64
    elif "arm64" in words or "aarch64" in words:
        arch = Arch.arm64
    return os_name, arch


def _fits_platform(variant: str, host: HostAccelerator) -> bool:
    os_name, arch = _platform(variant)
    return os_name is not None and os_name is host.os and arch is host.arch


def _backend(variant: str) -> str:
    """`cuda`, `vulkan`, `rocm`, `metal` or `cpu`, from a variant's own name."""
    words = variant.lower().split("-")
    for word in words:
        if word.startswith("cuda"):
            return "cuda"
        if word in ("vulkan", "rocm"):
            return word
    if words[0] == "darwin":
        return "metal"
    return "cpu"


def _cudart_for(release: Release, variant: str) -> ReleaseAsset | None:
    _, arch = _platform(variant)
    major = next(
        (w[4:] for w in variant.lower().split("-") if w.startswith("cuda") and w[4:].isdigit()),
        None,
    )
    for asset in release.assets:
        match = _CUDART_RE.match(asset.name)
        if (
            match
            and (major is None or match.group("major") == major)
            and (arch is None or match.group("arch") == arch.value)
        ):
            return asset
    return None


def _capability(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    major, _, minor = value.partition(".")
    try:
        return int(major), int(minor or 0)
    except ValueError:
        return None


def _driver_major(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value.split(".")[0])
    except ValueError:
        return None


def _pick(offered: list[str], backend: str) -> str | None:
    return next((v for v in sorted(offered) if _backend(v) == backend), None)


def _variant_for(host: HostAccelerator, release: Release) -> str | Unavailable:
    """The build for this host, by the rules in row 67a's brief: NVIDIA on
    Windows gets CUDA when the build carries code for the card, else Vulkan;
    NVIDIA on Linux gets Vulkan (no CUDA build exists); AMD gets ROCm where it
    is published, else Vulkan; Intel gets Vulkan; a Mac gets Metal; anything
    else the processor build."""
    if host.os is None or host.arch is None:
        return Unavailable(
            reason=(
                "could not identify this operating system or CPU architecture, so there is "
                "no way to tell which stable-diffusion.cpp build would run here. Point "
                "`binary` at an sd-server you trust."
            )
        )
    offered = [v for v in _published(release) if _fits_platform(v, host)]
    platform_words = f"{host.os.value} on {host.arch.value}"
    if not offered:
        if host.os is Os.macos and host.arch is not Arch.arm64:
            return Unavailable(
                reason=(
                    "stable-diffusion.cpp publishes a Mac build for Apple silicon only. Build "
                    "sd-server from source and set it as the runtime's `binary`."
                )
            )
        if host.os is Os.linux and host.arch is Arch.arm64:
            return Unavailable(
                reason=(
                    "stable-diffusion.cpp publishes no Linux build for arm64. Build sd-server "
                    "from source and set it as the runtime's `binary`."
                )
            )
        return Unavailable(
            reason=f"release {release.version} has no stable-diffusion.cpp build for "
            f"{platform_words}",
            release_bound=True,
        )
    accelerator = host.accelerator or Accelerator.none
    wanted: list[str] = []
    if host.os is Os.macos:
        wanted = ["metal", "cpu"]
    elif accelerator is Accelerator.cuda:
        wanted = ["cuda", "vulkan", "cpu"] if _cuda_fits(host) else ["vulkan", "cpu"]
    elif accelerator is Accelerator.rocm:
        wanted = ["rocm", "vulkan", "cpu"]
    elif accelerator in (Accelerator.vulkan, Accelerator.sycl):
        wanted = ["vulkan", "cpu"]
    else:
        wanted = ["cpu"]
    for backend in wanted:
        found = _pick(offered, backend)
        if found is not None:
            return found
    return Unavailable(
        reason=(
            f"release {release.version} has no {wanted[0]} build of stable-diffusion.cpp for "
            f"{platform_words}. It publishes: {', '.join(sorted(offered))}."
        ),
        release_bound=True,
    )


def _cuda_fits(host: HostAccelerator) -> bool:
    """Whether upstream's CUDA 12 build runs on this card and driver.

    Windows only (there is no other CUDA build). The card must be at least
    6.1 (`CUDA12_LOWEST_CAPABILITY`) and the driver from the CUDA 12 family or
    newer: NVIDIA's drivers run older toolkits, and the cudart beside the build
    is its own runtime. An unknown capability or driver is not a refusal.
    """
    if host.os is not Os.windows:
        return False
    capability = _capability(host.computeCapability)
    if capability is not None and capability < CUDA12_LOWEST_CAPABILITY:
        return False
    driver = _driver_major(host.acceleratorVersion)
    return not (driver is not None and driver < 12)


def _chosen_variant(
    host: HostAccelerator, release: Release, requested: str | None
) -> str | Unavailable:
    if requested is None:
        return _variant_for(host, release)
    offered = sorted(v for v in _published(release) if _fits_platform(v, host))
    if requested in offered:
        return requested
    return Unavailable(
        reason=(
            f"{requested!r} is not a build release {release.version} publishes for this "
            f"machine. It publishes: {', '.join(offered) or '(none)'}."
        ),
        release_bound=_fits_platform(requested, host),
    )


def _note(host: HostAccelerator, variant: str) -> str | None:
    """What the engine panel says about the build chosen, beside offering it."""
    accelerator = host.accelerator or Accelerator.none
    backend = _backend(variant)
    if accelerator is Accelerator.cuda and backend != "cuda":
        if host.os is Os.linux:
            return (
                "stable-diffusion.cpp publishes no CUDA build for Linux, so this NVIDIA card "
                "gets the Vulkan build: it runs, more slowly than CUDA would. Build sd-server "
                "with CUDA from source and set it as the runtime's binary for full speed."
            )
        capability = _capability(host.computeCapability)
        if capability is not None and capability < CUDA12_LOWEST_CAPABILITY:
            return (
                f"stable-diffusion.cpp's CUDA build has no code for this card (compute "
                f"capability {host.computeCapability}; it starts at 6.1), so it gets the "
                "Vulkan build."
            )
        return (
            f"This NVIDIA driver reports CUDA {host.acceleratorVersion}, older than the "
            "CUDA 12 stable-diffusion.cpp is built with, so it gets the Vulkan build. Update "
            "the driver to use CUDA."
        )
    if accelerator is Accelerator.rocm and backend != "rocm":
        return (
            "stable-diffusion.cpp publishes no ROCm build for this system, so this AMD card "
            "gets the Vulkan build."
        )
    return None


# --------------------------------------------------------------------------- #
# Flags and failures
# --------------------------------------------------------------------------- #

#: The curated flags, each with sd.cpp's own spelling. Everything else is
#: reachable through `extraArgs`.
_FLAG_CLI: dict[str, str] = {
    "maxVramGiB": "--max-vram",
    "offloadToCpu": "--offload-to-cpu",
    "vaeTiling": "--vae-tiling",
    "threads": "--threads",
    "steps": "--steps",
    "cfgScale": "--cfg-scale",
    "samplingMethod": "--sampling-method",
    "loraApplyMode": "--lora-apply-mode",
}
_SWITCHES = frozenset({"offloadToCpu", "vaeTiling"})

#: How a slot id is spelled (recipe slot ids), and the flags no slot may
#: become: those `build_argv` sets itself, `--autodl` (downloads into the
#: model roots), the folders sd-server may read or write besides its model
#: roots (row 67a-4: a slot adds a file, never a folder it may open), and
#: every curated flag, which has its own field.
_SLOT_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_RESERVED_FLAGS = frozenset(
    {
        "--listen-ip",
        "--listen-port",
        "--model-dir",
        "--eager-load",
        "--autodl",
        "--api-key",
        "--lora-model-dir",
        "--hires-upscalers-dir",
        "--output-dir",
        "--dgl-dir",
        *_FLAG_CLI.values(),
    }
)


#: How sd-server applies a LoRA when the profile sets none (library#28). The
#: engine's own default merges the LoRA into a copy of every weight it
#: touches, and keeps the copy until it stops: up to the model's size again
#: for each stack and weight a request uses. Applying it per picture costs
#: about the LoRA files' size and does not grow, at 0.2 to 0.5 s a picture
#: (measured on an RTX 5090, specs `docs/design/rows/row-67.md`). Admission
#: counts the same mode (`admission.image_lora_bytes`).
LORA_APPLY_DEFAULT = "at_runtime"
LORA_APPLY_MODES = ("at_runtime", "immediately", "auto")


def lora_apply_mode(flags: Mapping[str, object] | None) -> str:
    """The mode in effect: the profile's, else `LORA_APPLY_DEFAULT`."""
    value = (flags or {}).get("loraApplyMode")
    return str(value) if value not in (None, "") else LORA_APPLY_DEFAULT


#: Upstream renamed the modes in bdf4642 (2026-12-09, #2559): `merge` and `forward`
#: replace `immediately` and `at_runtime`, which stay as deprecated aliases "removed
#: in a future release" (`docs/models/lora.md`, `str_to_lora_apply_mode`). Builds
#: before it know only the old names. The first published build with it is
#: master-1217-e3a0da8 (1214 to 1216 were not published; 1213 lacks it). The
#: profile keeps the stored values (`LORA_APPLY_MODES`); the launch line spells
#: them as the installed build does.
_LORA_RENAMED_AT_BUILD = 1217
_LORA_NEW_NAMES = {"at_runtime": "forward", "immediately": "merge"}


def build_tag_of(binary: DiscoveredBinary) -> str | None:
    """The release tag of the build `binary` is: its recorded version, else the
    folder it sits in (Eugene installs each build under its tag). `sd-server
    --version` of a release build prints `version unknown, commit <sha>`, so a
    binary named by path alone (a runtime's own `binary`) has no tag to read."""
    for candidate in (binary.version, binary.path.parent.name):
        if _TAG_RE.match((candidate or "").strip()):
            return (candidate or "").strip()
    return None


def lora_apply_word(mode: str, version: str | None) -> str:
    """`mode` as the installed build spells it. A build whose version is not a
    release tag (a local build, an unknown binary) gets the old names: every
    build to date takes them."""
    match = _TAG_RE.match((version or "").strip())
    if match is not None and int(match.group(1)) >= _LORA_RENAMED_AT_BUILD:
        return _LORA_NEW_NAMES.get(mode, mode)
    return mode


def _flag_argv(flags: Mapping[str, object], version: str | None = None) -> list[str]:
    argv: list[str] = []
    for key, cli in _FLAG_CLI.items():
        value = flags.get(key)
        if key == "loraApplyMode":
            argv += [cli, lora_apply_word(lora_apply_mode(flags), version)]
            continue
        if value is None or value == "":
            continue
        if key in _SWITCHES:
            if value is True:
                argv.append(cli)
            continue
        if key == "maxVramGiB":
            gib = _gib(value)
            if gib is None:
                continue
            argv += [cli, f"{gib:g}"]
            continue
        argv += [cli, str(value)]
    return argv


_FLAG_FIELDS: list[ConfigField] = [
    ConfigField(
        key="loraApplyMode",
        label="How LoRAs are applied",
        description=(
            "How stable-diffusion.cpp applies a LoRA (`--lora-apply-mode`).\n\n"
            "Applied per picture, a LoRA costs about its file size of memory, and each "
            "picture with a LoRA takes 0.2 to 0.5 s longer. Merged, the LoRA is added into "
            "a copy of the model's weights that stays in memory until the engine stops: up "
            "to the model's size again for each stack and each weight a request uses. When "
            "memory runs out, it moves copies out, which is slower, not a failure."
        ),
        category="memory",
        valueType=ConfigValueType.enum,
        enumValues=list(LORA_APPLY_MODES),
        enumLabels=[
            "Apply per picture (less memory)",
            "Merge into the weights (faster, uses up to the model's size again per stack)",
            "Let stable-diffusion.cpp choose (merges, except for quantized models)",
        ],
        requiresRestart=True,
        unsetMeans=(
            "Not set: Eugene applies LoRAs per picture (at_runtime; newer builds call it "
            "forward), so a LoRA costs about its file size of memory."
        ),
    ),
    ConfigField(
        key="maxVramGiB",
        label="Card memory limit (GiB)",
        description=(
            "The most card memory stable-diffusion.cpp may use; past it, it keeps "
            "weights in system memory instead of failing (`--max-vram`)."
        ),
        category="memory",
        valueType=ConfigValueType.number,
        minimum=0,
        requiresRestart=True,
        unsetMeans=(
            "Not set: the memory Eugene reserved for this launch, or the card's free "
            "memory when nothing was reserved."
        ),
    ),
    ConfigField(
        key="offloadToCpu",
        label="Keep weights in system memory",
        description=(
            "Keeps the weights in system memory and moves each part to the card when used "
            "(`--offload-to-cpu`). Slower, but needs much less card memory."
        ),
        category="memory",
        valueType=ConfigValueType.boolean,
        default=False,
        requiresRestart=True,
    ),
    ConfigField(
        key="vaeTiling",
        label="Decode in tiles",
        description=(
            "Decodes large images in tiles, so a big image needs less memory at the end "
            "(`--vae-tiling`)."
        ),
        category="memory",
        valueType=ConfigValueType.boolean,
        default=False,
        requiresRestart=True,
    ),
    ConfigField(
        key="threads",
        label="Processor threads",
        description="Threads for the parts that run on the processor (`--threads`).",
        category="memory",
        valueType=ConfigValueType.integer,
        minimum=1,
        requiresRestart=True,
        unsetMeans="Not set: stable-diffusion.cpp's own choice for this processor.",
    ),
    ConfigField(
        key="steps",
        label="Steps",
        description=(
            "Sampling steps for each image when a request does not say (`--steps`). "
            "Turbo models need 1 to 4."
        ),
        category="generation",
        valueType=ConfigValueType.integer,
        minimum=1,
        maximum=200,
        requiresRestart=True,
        unsetMeans="Not set: stable-diffusion.cpp's default for the model.",
    ),
    ConfigField(
        key="cfgScale",
        label="Guidance scale",
        description=(
            "How closely an image follows the prompt when a request does not say "
            "(`--cfg-scale`). Turbo models want 1."
        ),
        category="generation",
        valueType=ConfigValueType.number,
        minimum=0,
        maximum=50,
        requiresRestart=True,
        unsetMeans="Not set: stable-diffusion.cpp's default for the model.",
    ),
    ConfigField(
        key="samplingMethod",
        label="Sampler",
        description=(
            "The sampler, by stable-diffusion.cpp's own name (`euler`, `euler_a`, "
            "`dpm++2m`, ...), when a request does not say (`--sampling-method`)."
        ),
        category="generation",
        valueType=ConfigValueType.string,
        requiresRestart=True,
        unsetMeans="Not set: stable-diffusion.cpp's default for the model.",
    ),
]


def _c_library(match: re.Match[str]) -> str:
    return (
        "This stable-diffusion.cpp build needs a newer C library than this system has "
        f"({match.group(0)}): upstream builds on the newest Ubuntu. Update the system, or "
        "build sd-server from source and set it as the runtime's binary."
    )


def _out_of_memory(match: re.Match[str]) -> str:
    return (
        f"stable-diffusion.cpp ran out of memory loading this model ({match.group(0).strip()}). "
        "Set a lower card memory limit, turn on Keep weights in system memory, or choose a "
        "smaller quantization."
    )


def _missing_part(match: re.Match[str]) -> str:
    return (
        f"stable-diffusion.cpp could not find part of this model ({match.group(0).strip()}). "
        "It usually means a VAE or text encoder is missing or is the wrong one: pick it on the "
        "model's page, or in its settings profile."
    )


def _refused_argument(match: re.Match[str]) -> str:
    return f"stable-diffusion.cpp refused its command line: {match.group(0).strip()}."


def _did_not_load(match: re.Match[str]) -> str:
    return (
        f"stable-diffusion.cpp could not load the model: {match.group(0).strip()}. If this "
        "build is older than the model's architecture, update the engine."
    )


#: Signatures read in upstream's source at master-1206-baf0da0 (`common.cpp`,
#: `model_manager*.cpp`, `examples/server/main.cpp`) and the dynamic linker's
#: own words; the first that matches names the cause.
_EXIT_EXPLANATIONS: list[tuple[re.Pattern[str], Callable[[re.Match[str]], str]]] = [
    (re.compile(r"GLIBC(?:XX)?_[0-9.]+' not found"), _c_library),
    (
        re.compile(
            r"CUDA error: out of memory|cannot fit params buffer[^\n]*"
            r"|ErrorOutOfDeviceMemory|failed to allocate[^\n]*"
        ),
        _out_of_memory,
    ),
    (
        re.compile(
            r"required tensor '[^']*' is missing from model metadata"
            r"|tensor '[^']*' not in model file"
        ),
        _missing_part,
    ),
    (
        re.compile(r"error: (?:unknown argument|invalid parameter for argument)[^\n]*"),
        _refused_argument,
    ),
    (re.compile(r"sd_ctx_create failed[^\n]*"), _did_not_load),
]
