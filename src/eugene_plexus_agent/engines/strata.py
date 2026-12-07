"""Experimental, prepared-config Strata integration (upstream v0.2.28).

The HTTP server owns the native child. Text chat, with optional parallel requests;
weights/tokenizers/MTP packs stay in the operator's model folder.

Since LS3 a prepared model is a Library model (library-sources-and-engines.md
§4.5): its path is a provenance file, `<name>.eugene-prepared.json`, whose
`entry` is Strata's JSON configuration. A runtime is declared on that
provenance file, never on the configuration itself.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

import httpx
from pydantic import ValidationError

from .._generated.models import (
    ComputeDevice,
    ComputeDeviceKind,
    ConfigField,
    ConfigSchema,
    ConfigValueType,
    EngineFitModel,
    EngineKind,
    ModelFormat,
    ModelRequirement,
    PreparationVisionMode,
    PreparedProvenance,
    RuntimeCapabilities,
    RuntimeSpec,
    SupportedModel,
)
from ..preparation import Recipe
from ..supervisor import SpawnPlanError
from . import strata_settings as settings
from .base import (
    PREPARED_SUFFIX,
    DiscoveredBinary,
    EngineAdapter,
    Loading,
    NotAnswering,
    PreparedFacts,
    PreparedInspectError,
    Readiness,
    Ready,
    default_model_alias,
    probe_client,
)
from .devices import DeviceSnapshot, DevicesReader, detect_devices
from .strata_models import (
    PREPARATION,
    STRATA_FILES,
    SUPPORTED_MODELS,
    SetupChoice,
    choice_for_file,
    fit_table,
    supported_here,
)

VERSION = "v0.2.28"
COMMIT = "e654c31512de7dce66cd767c210ffb28d8e26fb9"

# A deliberately small native surface. Unknown switches are refused, never
# silently discarded. In particular no output files, commands or plugin loading.
PATH_ARGS = {
    "--pack",
    "--native",
    "--native-dense-gguf",
    "--ple-gguf",
    "--expert-profile",
    "--mtp",
    "--engram",
    "--loop",
    "--draft-model",
    "--conversation-cache-dir",
}
VALUE_ARGS = {
    "--expert-cache",
    "--prefill",
    "--spec",
    "--spec-min-p",
    "--max-context",
    "--kv",
    "--rope-scaling",
    "--rope-scale",
    "--ple-io",
    "--kv-resident",
    "--resident-budget-gib",
    "--vram-reserve-mib",
    "--peer-reserve-mib",
    "--vram-budget-gib",
    "--ram-budget-gib",
    "--pool-workers",
    "--pcie-frac",
    "--effort",
    "--thinking",
    "--drafter",
    "--draft-beam",
    "--conversation-cache-gb",
    "--expert-skip",
    "--cpu-coexec",
}
BOOL_ARGS = {
    "--resident-experts",
    "--mmap-experts",
    "--vision",
    "--remote-expert-opt",
    "--turbo-ssd",
    "--draft-adapt",
}
#: The arguments naming the source model's own files, its GGUF shards: a
#: node copies them as that model's, and a provenance file does not list them.
SOURCE_ARGS = frozenset({"--native", "--ple-gguf", "vision.model"})
#: Files every model setup prepared in one data folder uses (setup fetches
#: the MTP helper once per data folder): kept while any of them is (LS7).
SHARED_ARGS = frozenset({"--mtp", "vision.mmproj"})
PASS_KEYS = {
    "arch",
    "shape_title",
    "qwen4_mtp_spec",
    "conversation_cache_gb",
    "drafting",
    "effort",
    "thinking",
    "sampling",
    "reasoning_budget_tokens",
    "repeat_stop_tokens",
    "engine_silence_s",
    "fit_max_tokens",
    "anthropic_thinking",
    "gpu",
    "layer_split",
}
# Setup writes these; Eugene supplies its own copies. Nontrivial unsupported
# features must be refused instead of silently changing the operator's intent.
OWNED_KEYS = {"exe", "cwd", "model_name", "log", "port", "host", "lib_dirs", "aliases"}
# Setup-only bookkeeping. The selected GPU and prepared MTP files already
# carry these choices; the HTTP server does not read either field.
SETUP_KEYS = {"gpus_asked", "draft_vocab"}


#: The provenance layout this agent reads.
PROVENANCE_VERSION = 1


def prepared_entry(path: Path) -> Path:
    """Strata's configuration for a model path: the provenance file's
    `entry`. Read at every launch, so a prepared model re-adopted with a new
    entry starts from the new one."""
    if not path.name.lower().endswith(PREPARED_SUFFIX):
        raise SpawnPlanError(
            f"{path} is not a prepared model. Strata runs prepared models from the Library, "
            f"so declare the runtime on its {PREPARED_SUFFIX} file, not on Strata's "
            "configuration"
        )
    where = f"Prepared model {path}"
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise SpawnPlanError(f"{where}: cannot read its provenance file: {exc}") from exc
    except ValueError as exc:
        raise SpawnPlanError(f"{where}: its provenance file is not JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise SpawnPlanError(f"{where}: its provenance file is not a JSON object")
    version = raw.get("formatVersion", PROVENANCE_VERSION)
    if isinstance(version, int) and version > PROVENANCE_VERSION:
        raise SpawnPlanError(
            f"{where}: its provenance file was written by a newer Eugene (formatVersion "
            f"{version}); update this node's agent"
        )
    try:
        provenance = PreparedProvenance.model_validate(raw)
    except ValidationError as exc:
        raise SpawnPlanError(f"{where}: its provenance file is not valid: {exc}") from exc
    if provenance.engine is not EngineKind.strata:
        raise SpawnPlanError(
            f"{where} was prepared for {provenance.engine.value}, not Strata; "
            "only the engine it was prepared for can load it"
        )
    entry = provenance.entry
    if (
        PurePosixPath(entry).is_absolute()
        or PureWindowsPath(entry).is_absolute()
        or bool(PureWindowsPath(entry).drive)
        or ".." in re.split(r"[\\/]", entry)
    ):
        raise SpawnPlanError(
            f"{where}: provenance entry {entry} escapes {path.parent}; "
            "a prepared model entry must stay inside its Library folder"
        )
    root = path.parent.resolve()
    candidate = (root / entry).resolve()
    if not candidate.is_relative_to(root):
        raise SpawnPlanError(
            f"{where}: provenance entry {entry} resolves outside {path.parent}; "
            "a prepared model entry must stay inside its Library folder"
        )
    return candidate


def choice_of_runtime(path: Path) -> SetupChoice | None:
    """Which of setup's choices a runtime's model is (LS6), for its fit: a
    provenance file names the file it was made from (`source.file`). None
    for a model made outside Eugene that names no source on the list, or a
    file that cannot be read: its fit is then not estimated."""
    name = path.name.lower()
    if name.endswith(PREPARED_SUFFIX):
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None
        source = raw.get("source") if isinstance(raw, dict) else None
        file = source.get("file") if isinstance(source, dict) else None
        found = choice_for_file(file) if isinstance(file, str) and file else None
        return found[1] if found else None
    return None


def read_config(entry: Path) -> dict[str, object]:
    """Strata's configuration as a JSON object with its `args`, or why not."""
    try:
        cfg = json.loads(entry.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise PreparedInspectError(f"cannot read {entry}: {exc}") from exc
    except ValueError as exc:
        raise PreparedInspectError(f"{entry} is not JSON: {exc}") from exc
    if not isinstance(cfg, dict) or not isinstance(cfg.get("args"), list):
        raise PreparedInspectError(
            f"{entry} is not one of Strata's configurations: it has no `args` list"
        )
    return cfg


def named_paths(entry: Path, cfg: dict[str, object]) -> list[tuple[str, Path]]:
    """Each path the configuration names, as (its argument, the path as
    `prepared_config` resolves it: beside the configuration when relative).
    The tokenizer is named by its key."""
    named: list[tuple[str, str]] = []
    args = cfg.get("args")
    if isinstance(args, list):
        for flag, value in itertools.pairwise(args):
            if flag in PATH_ARGS and isinstance(value, str):
                named.append((str(flag), value))
    tokenizer = cfg.get("tokenizer")
    if isinstance(tokenizer, str):
        named.append(("tokenizer", tokenizer))
    vision = cfg.get("vision")
    if isinstance(vision, dict):
        for key in ("mmproj", "model"):
            value = vision.get(key)
            if isinstance(value, str):
                named.append((f"vision.{key}", value))
    out = []
    for flag, value in named:
        path = Path(os.path.expanduser(value))
        path = path if path.is_absolute() else entry.parent / path
        out.append((flag, Path(os.path.normpath(path))))
    return out


def files_of(path: Path) -> list[Path] | None:
    """A named path as files: a folder by every file in it, a GGUF by all
    its shards. None when it is not there."""
    from ..model_copies import shards_of

    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file())
    if path.is_file():
        return [Path(s) for s in shards_of(str(path))]
    return None


def run_mode(args: list[str]) -> str:
    """How the configuration has Strata hold the model's experts, in the
    words setup uses for its modes (setup.py: `--resident-budget-gib`,
    the low-RAM mode's `--resident-experts` and `--mmap-experts`)."""
    if "--resident-budget-gib" in args:
        at = args.index("--resident-budget-gib")
        budget = args[at + 1] if at + 1 < len(args) else "?"
        return f"a RAM budget of {budget} GiB of its experts, the rest read from the SSD"
    if "--resident-experts" in args:
        return "the low-RAM mode: the experts the GPU does not hold copied into RAM once"
    if "--mmap-experts" in args:
        return "the low-RAM mode: the experts the GPU does not hold read from the SSD as needed"
    return "every expert in RAM"


def inspect_config(entry: Path) -> PreparedFacts:
    """What Strata's configuration at `entry` says about the model it runs
    (LS7, B22 replaced and B26): the GGUF it was made from (`--native`),
    which entry on setup's list that is, the context it was prepared for
    (`--max-context`), how it holds the experts, and every file beside the
    source model, the MTP helper's marked shared. A file it names that is
    not there is named."""
    cfg = read_config(entry)
    raw = cfg["args"]
    args = [str(a) for a in raw] if isinstance(raw, list) else []
    named = named_paths(entry, cfg)
    source = next((path for flag, path in named if flag == "--native"), None)
    files: list[tuple[Path, bool]] = [(entry, False)]
    for flag, path in named:
        found = files_of(path)
        if found is None:
            raise PreparedInspectError(
                f"{entry} names {path} ({flag}), which is not there: the model is not whole"
            )
        if flag in SOURCE_ARGS:
            continue
        files += [(f, flag in SHARED_ARGS) for f in found]
    seen: set[str] = set()
    unique = []
    for path, shared in files:
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            unique.append((path, shared))
    context: int | None = None
    if "--max-context" in args:
        at = args.index("--max-context")
        try:
            context = int(args[at + 1]) if at + 1 < len(args) else None
        except ValueError:
            context = None
    listed = choice_for_file(str(source)) if source is not None else None
    model = listed[0] if listed else None
    return PreparedFacts(
        source_file=source,
        repo_id=model.source.repoId if model else None,
        hub_file=model.source.file if model else None,
        title=model.title if model else None,
        architecture=model.architecture if model else None,
        quantization=model.quantization if model else None,
        context_length=context if context and context > 0 else None,
        mode=run_mode(args),
        files=tuple(unique),
    )


def runtime_lib_dirs(root: Path) -> list[str]:
    """CUDA 13 wheels nest Windows DLLs under cu13/bin/x86_64."""
    libraries = root / ".venv" / "Lib" / "site-packages" / "nvidia"
    return sorted({str(p.parent) for p in libraries.rglob("*.dll")})


def prepared_config(
    path: Path, *, alias: str, root: Path, flags: dict[str, object] | None = None
) -> dict[str, object]:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError("expected a JSON object")
        flags = flags or {}
        if "speedProjection" in flags:
            settings.apply_projection(cfg, flags["speedProjection"], root)
        if "gpus" in flags:
            cfg["gpu"] = settings.gpu_selection(flags["gpus"])
            if "layerSplit" not in flags:
                cfg["layer_split"] = "auto" if len(cfg["gpu"]) > 1 else None
        if "layerSplit" in flags:
            cfg["layer_split"] = flags["layerSplit"]
        allowed = (
            PASS_KEYS
            | OWNED_KEYS
            | SETUP_KEYS
            | {"args", "tokenizer", "parallel", "cuda", "backend", "vision"}
        )
        unsupported = sorted(
            k for k, v in cfg.items() if k not in allowed and v not in (None, False, [], {})
        )
        if unsupported:
            raise ValueError("unsupported config features: " + ", ".join(unsupported))
        parallel = cfg.get("parallel", 1)
        if type(parallel) is not int or not 1 <= parallel <= 8:
            raise ValueError("parallel must be a whole number from 1 to 8")
        if cfg.get("backend", "cuda") not in ("cuda", "hip", "metal", "sycl"):
            raise ValueError(
                f"unsupported backend {cfg.get('backend')!r}; expected cuda, hip, metal, or sycl"
            )
        if cfg.get("backend", "cuda") == "cuda" and cfg.get("cuda", 13) not in (12, 13):
            raise ValueError("Strata supports CUDA 12 or 13 engines only")
        cwd = Path(cfg.get("cwd") or path.parent)
        if not cwd.is_absolute():
            cwd = path.parent / cwd

        def existing(value: object) -> str:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("model paths must be nonempty strings")
            target = Path(value).expanduser()
            target = (cwd / target).resolve() if not target.is_absolute() else target.resolve()
            if not target.exists():
                raise ValueError(f"prepared model asset is missing: {target}")
            return str(target)

        args = cfg.get("args")
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError("args must be a list of strings")
        sampling = cfg.get("sampling")
        if sampling is not None:
            if not isinstance(sampling, dict):
                raise ValueError("sampling must be an object")
            mode = sampling.get("experimental_speed_projection")
            if mode is not None and type(mode) is not bool:
                raise ValueError("sampling.experimental_speed_projection must be true or false")
        normalized: list[str] = []
        seen: set[str] = set()
        i = 0
        while i < len(args):
            flag = args[i]
            if flag in seen:
                raise ValueError(f"duplicate native flag: {flag}")
            seen.add(flag)
            normalized.append(flag)
            i += 1
            if flag in BOOL_ARGS:
                continue
            if flag in settings.PROJECTION_ARGS:
                count = settings.PROJECTION_ARGS[flag]
                values = args[i : i + count]
                if len(values) != count or any(v.startswith("--") for v in values):
                    raise ValueError(f"missing value for {flag}")
                if flag == "--control-vector-scaled":
                    values = [settings.vector_value(values[0], root=root, cwd=cwd)]
                elif flag == "--control-vector-layer-range":
                    if (
                        not all(v.isdigit() for v in values)
                        or not 0 <= int(values[0]) <= int(values[1]) < 48
                    ):
                        raise ValueError(
                            "control vector layer range must rise within the model's 48 layers"
                        )
                elif flag == "--cvec-mode" and values[0] != "project":
                    raise ValueError("speed projection requires --cvec-mode project")
                elif flag == "--cvec-dir" and values[0] != "per-layer":
                    raise ValueError("speed projection requires --cvec-dir per-layer")
                normalized.extend(values)
                i += count
                continue
            if flag not in PATH_ARGS | VALUE_ARGS:
                raise ValueError(f"unsupported native flag: {flag}")
            if i == len(args) or args[i].startswith("--"):
                raise ValueError(f"missing value for {flag}")
            normalized.append(existing(args[i]) if flag in PATH_ARGS else args[i])
            i += 1
        if not {"--pack", "--native", "--max-context"} <= seen:
            raise ValueError("args must include --pack, --native and --max-context")
        if (
            any(flag in seen for flag in settings.PROJECTION_ARGS)
            and not settings.PROJECTION_ARGS.keys() <= seen
        ):
            raise ValueError(
                "speed projection requires the vector, layer range, mode and direction together"
            )
        gpu = cfg.get("gpu")
        if gpu is not None:
            cards = settings.gpu_selection([gpu] if type(gpu) is int else gpu)
            native_model = Path(normalized[normalized.index("--native") + 1])
            cfg["layer_split"] = settings.layer_split(
                cfg.get("layer_split"), len(cards), settings.layer_count(native_model)
            )
            if len(cards) > 1 and "--resident-experts" in seen:
                raise ValueError(
                    "--resident-experts has no layer split in this engine; prepare the model "
                    "for several cards to use --mmap-experts"
                )
            if len(cards) > 1 and "--resident-budget-gib" in seen:
                raise ValueError(
                    "--resident-budget-gib has no layer split in this engine; prepare the "
                    "model for several cards without its RAM budget"
                )
        elif cfg.get("layer_split") not in (None, "auto"):
            raise ValueError("layer boundaries require several selected cards")
        tokenizer = Path(existing(cfg.get("tokenizer")))
        for name in ("vocab.json", "merges.txt", "token_type.json"):
            if not (tokenizer / name).is_file():
                raise ValueError(f"prepared tokenizer is missing {name}")
        from . import strata_install

        exe_raw = cfg.get("exe")
        if isinstance(exe_raw, str) and exe_raw.startswith(strata_install.COMPONENT_PREFIX):
            try:
                native = strata_install.resolve_component_binary(root, exe_raw)
            except FileNotFoundError as exc:
                raise ValueError(
                    f"{exc}; prepare or install the matching Strata shape engine first"
                ) from exc
        else:
            try:
                native = strata_install.resolve_component_binary(root, "component:strata-engine")
            except FileNotFoundError as exc:
                legacy = root / "engine" / ("strata.exe" if os.name == "nt" else "strata")
                if not legacy.is_file():
                    raise ValueError(f"native engine is missing: {legacy}") from exc
                native = legacy
        vision = cfg.get("vision")
        normalized_vision: dict[str, object] = {}
        if vision is not None and vision is not False:
            if not isinstance(vision, dict):
                raise ValueError("vision must be an image encoder object")
            if not {"mmproj", "model"} <= vision.keys():
                raise ValueError("vision requires mmproj and model paths")
            unknown = set(vision) - {"exe", "mmproj", "model", "gpu", "max_tokens", "threads"}
            if unknown:
                raise ValueError("unsupported vision settings: " + ", ".join(sorted(unknown)))
            vision_name = "strata-vision.exe" if os.name == "nt" else "strata-vision"
            encoder = native.parent / vision_name
            if not encoder.is_file():
                encoder = root / "engine" / vision_name
            if not encoder.is_file():
                raise ValueError(f"vision encoder is missing: {encoder}; reinstall Strata")
            normalized_vision = {
                "exe": str(encoder),
                "mmproj": existing(vision.get("mmproj")),
                "model": existing(vision.get("model")),
                "gpu": vision.get("gpu", False),
            }
            if type(normalized_vision["gpu"]) is not bool:
                raise ValueError("vision.gpu must be true or false")
            for key in ("max_tokens", "threads"):
                if key in vision:
                    value = vision[key]
                    if type(value) is not int or value < 1:
                        raise ValueError(f"vision.{key} must be a positive whole number")
                    normalized_vision[key] = value
        if bool(normalized_vision) != ("--vision" in seen):
            raise ValueError(
                "vision settings and the native --vision flag must be supplied together"
            )
        return {
            **{k: v for k, v in cfg.items() if k in PASS_KEYS},
            **({"vision": normalized_vision} if normalized_vision else {}),
            "exe": str(native),
            "cwd": str(root),
            "args": normalized,
            "tokenizer": str(tokenizer),
            "model_name": alias,
            "parallel": parallel,
            "lazy_load": False,
            "idle_unload_s": 0,
            "open_browser": False,
            "lib_dirs": runtime_lib_dirs(root),
        }
    except (OSError, ValueError, TypeError) as exc:
        raise SpawnPlanError(f"Strata prepared config {path}: {exc}") from exc


#: The cards Strata runs on: NVIDIA CUDA, AMD HIP, Apple Metal, and Intel SYCL.
STRATA_CARDS = (
    ComputeDeviceKind.cuda,
    ComputeDeviceKind.rocm,
    ComputeDeviceKind.metal,
    ComputeDeviceKind.xpu,
)


def strata_card(snapshot: DeviceSnapshot) -> ComputeDevice | None:
    """The card Strata's setup would take alone: the most memory, then the
    lowest number (setup.py `choose_gpus`, as `strata_prepare.main_gpu`).
    None when there is no card it runs on, or none says its size."""
    cards = [
        d
        for d in snapshot.devices
        if d.kind in STRATA_CARDS
        and (not d.sharedMemory or d.kind is ComputeDeviceKind.metal)
        and (d.memoryTotalBytes or 0) > 0
    ]
    if not cards:
        return None
    return min(cards, key=lambda d: (-round((d.memoryTotalBytes or 0) / 2**30), d.index or 0))


def runtime_cards(spec: RuntimeSpec, path: Path, snapshot: DeviceSnapshot) -> list[ComputeDevice]:
    """The profile override, otherwise the prepared selection, for admission."""
    flags = spec.flags or {}
    selection = flags.get("gpus")
    if "gpus" not in flags:
        try:
            cfg = read_config(prepared_entry(path))
            selection = cfg.get("gpu")
            if type(selection) is int:
                selection = [selection]
        except (SpawnPlanError, PreparedInspectError):
            selection = None
    if selection is not None:
        return settings.selected_cards(snapshot, selection)
    card = strata_card(snapshot)
    return [card] if card is not None else []


class StrataAdapter(EngineAdapter):
    kind = EngineKind.strata
    binary_name = "strata-server"  # never mistake an arbitrary server.py on PATH for Strata
    configured_binary_key = "strataServer"
    #: What it loads as it is: models it prepared, never an arbitrary GGUF.
    model_formats = (ModelFormat.prepared,)
    #: The models it prepared, which are Library models since LS3; and the
    #: Qwen3.8-Flash-Next GGUFs on its own list (`general.architecture`
    #: qwen4exp, read off ISTA-DASLab's repo 2026-10-09), once Strata has
    #: prepared them. Only those by name (LS4): upstream's setup refuses any
    #: other GGUF of the same architecture, an Unsloth K-quant for one.
    accepts = (
        ModelRequirement(
            format=ModelFormat.prepared,
            preparedFor=EngineKind.strata,
            preference=50,
        ),
        ModelRequirement(
            format=ModelFormat.gguf,
            architectures=["qwen4exp"],
            files=list(STRATA_FILES),
            preparation=PREPARATION,
            preference=50,
            note="Strata's setup prepares only the files on its own list",
        ),
    )
    #: What upstream's setup offers, as files on the hub (LS4).
    supported_models = SUPPORTED_MODELS
    experimental = True

    def supported_models_here(self) -> tuple[SupportedModel, ...]:
        """Each preparation's disk by setup's own rule with this node's RAM (B51)."""
        from .devices import host_memory

        total, _available = host_memory()
        return supported_here(total)

    def prepared_files(self, provenance: Path) -> list[Path] | None:
        """The provenance file, Strata's configuration, and every file the
        configuration names (`PATH_ARGS` and the tokenizer; a folder by every
        file in it; a GGUF by all its shards), as `prepared_config` resolves
        them. Setup's intermediates it does not name (the MTP helper's
        `tensors/`) stay where they are."""
        try:
            entry = prepared_entry(provenance)
            cfg = read_config(entry)
        except (SpawnPlanError, PreparedInspectError):
            return None
        files: list[Path] = [provenance, entry]
        for _flag, path in named_paths(entry, cfg):
            found = files_of(path)
            if found is None:
                return None
            files += found
        seen: set[str] = set()
        out: list[Path] = []
        for path in files:
            key = os.path.normcase(os.path.abspath(path))
            if key not in seen:
                seen.add(key)
                out.append(path)
        return out

    def inspect_prepared(self, entry: Path) -> PreparedFacts:
        return inspect_config(entry)

    def fit_model_here(self, devices: DevicesReader) -> EngineFitModel | None:
        """Setup's own answer for each model on its list, on this node's
        total RAM and the card it would use (LS6)."""
        snapshot = devices()
        card = strata_card(snapshot)
        return fit_table(
            snapshot.ram_total_bytes, card.memoryTotalBytes if card is not None else None
        )

    def plan_preparation(
        self,
        *,
        binary: DiscoveredBinary,
        folder: Path,
        work: Path,
        model: Path,
        source_path: str,
        context: int | None,
        vision: PreparationVisionMode = PreparationVisionMode.off,
        speed_projection: str | None = None,
        gpus: list[int] | None = None,
        layer_split: str | None = None,
    ) -> Recipe:
        """Upstream's setup, into `Strata-data` in this node's folder for the
        Library folder (B43, B45, B101); see `strata_prepare`."""
        from .devices import host_memory
        from .strata_prepare import plan

        total, _available = host_memory()
        return plan(
            root=binary.path.resolve().parent.parent,
            gguf=model,
            folder=folder,
            work=work,
            source_path=source_path,
            context=context,
            ram_bytes=total,
            vision=vision,
            speed_projection=speed_projection,
            gpus=gpus,
            layer_split=layer_split,
        )

    answers_while_loading = False
    startup_budget_seconds = 900.0

    def default_env(self, spec: RuntimeSpec, binary: DiscoveredBinary) -> dict[str, str]:
        from . import strata_install

        root = binary.path.resolve().parent.parent
        env: dict[str, str] = {}
        if strata_install.is_bundled_control(root) or strata_install.components_dir(root).is_dir():
            env["STRATA_COMPONENTS_DIR"] = str(strata_install.components_dir(root))
            env["PYTHONNOUSERSITE"] = "1"
        return env

    def prepare_config(self, spec: RuntimeSpec, binary: DiscoveredBinary) -> dict[str, object]:
        """Validate without writing files, also used before a model switch."""
        from . import strata_install

        root = binary.path.resolve().parent.parent
        python = strata_install.strata_python(root)
        if not python.is_file():
            raise SpawnPlanError(f"Strata's isolated Python is missing: {python}")
        config = prepared_config(
            prepared_entry(Path(spec.modelPath)),
            alias=spec.modelAlias or default_model_alias(spec.modelPath),
            root=root,
            flags=spec.flags,
        )
        try:
            gpu = config.get("gpu")
            cards = settings.selected_cards(detect_devices(), [gpu] if type(gpu) is int else gpu)
            indices = [d.index for d in cards]
            if indices:
                config["gpu"] = indices if len(indices) > 1 else indices[0]
            else:
                config.pop("gpu", None)
            config["layer_split"] = settings.layer_split(config.get("layer_split"), len(cards))
        except ValueError as exc:
            raise SpawnPlanError(str(exc)) from exc
        return config

    def build_argv(self, spec: RuntimeSpec, binary: DiscoveredBinary, port: int) -> list[str]:
        from . import strata_install

        config = self.prepare_config(spec, binary)
        root = binary.path.resolve().parent.parent
        python = strata_install.strata_python(root)
        # Generated configurations are ours. The model's original config is never
        # changed, and two declarations cannot overwrite each other's alias.
        key = hashlib.sha256(spec.name.encode()).hexdigest()
        launch = self.managed_store().directory / ".launch" / f"{key}.json"
        launch.parent.mkdir(parents=True, exist_ok=True)
        # The native engine's own log. Without it Strata's server says only
        # "the engine exited before it was ready"; with it, that error carries
        # the engine's last lines (its `start_log_tail`), which `explain_exit`
        # hands on as the runtime's lastError (LS5's real run, 2026-10-09).
        config["log"] = str(launch.with_suffix(".log"))
        temporary = launch.with_suffix(".tmp")
        temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
        temporary.replace(launch)
        return [
            str(python),
            str(binary.path),
            "--engine",
            "strata",
            "--config",
            str(launch),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

    def explain_exit(self, return_code: int, output_tail: str) -> str | None:
        """Strata's server ends a failed start with `RuntimeError: the engine
        exited before it was ready (see <log>)` and the engine's own last lines
        under it: that is the cause, said by the engine."""
        marker = "RuntimeError: "
        at = output_tail.rfind(marker)
        if at < 0:
            return None
        said = output_tail[at + len(marker) :].strip()
        if not said:
            return None
        if len(said) > 1500:
            said = "..." + said[-1500:]
        return f"Strata stopped before its model was ready: {said}"

    def companion_overrides(self, spec: RuntimeSpec) -> dict[str, object]:
        return {"provider": "strata_local", "slotPinning": False}

    def companion_secrets(self, spec: RuntimeSpec) -> dict[str, str]:
        key = (spec.env or {}).get("STRATA_API_KEY") or os.environ.get("STRATA_API_KEY")
        return {"apiKey": str(key)} if key else {}

    def readiness_headers(self, spec: RuntimeSpec) -> dict[str, str]:
        key = self.companion_secrets(spec).get("apiKey")
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def probe_readiness(
        self, base_url: str, *, established: bool = False, headers: dict[str, str] | None = None
    ) -> Readiness:
        try:
            response = await probe_client().get(f"{base_url}/health", headers=headers, timeout=3)
            body = response.json()
        except (httpx.HTTPError, ValueError):
            return NotAnswering()
        if (
            response.status_code != 200
            or not isinstance(body, dict)
            or body.get("service") != "strata"
        ):
            return NotAnswering(
                detail="the endpoint did not identify itself as Strata", reached=True
            )
        if body.get("loaded") is not True:
            return Loading(detail="Strata is answering but its model is not loaded")
        context = body.get("max_context")
        if type(context) is not int or context <= 0:
            return Loading(detail="Strata has not reported a loaded model context yet")
        parallel = 1
        vision = False
        # /slots is a llama.cpp compatibility stub with one entry. Only the
        # native status endpoint reports the slots the engine actually obtained.
        try:
            status_response = await probe_client().get(
                f"{base_url}/v1/status", headers=headers, timeout=3
            )
            status = status_response.json()
            if (
                status_response.status_code == 200
                and isinstance(status, dict)
                and status.get("service") == "strata"
                and status.get("loaded") is True
            ):
                concurrency = status.get("concurrency")
                serving = concurrency.get("serving") if isinstance(concurrency, dict) else None
                if type(serving) is int and 1 <= serving <= 8:
                    parallel = serving
                images = status.get("vision")
                vision = (
                    isinstance(images, dict)
                    and images.get("enabled") is True
                    and images.get("available") is True
                    and not images.get("error")
                )
        except (httpx.HTTPError, ValueError):
            pass  # health is still ready; unknown capacity stays conservatively at one
        return Ready(
            capabilities=RuntimeCapabilities(
                contextLength=context if type(context) is int and context > 0 else None,
                parallelSlots=parallel,
                embeddings=False,
                vision=vision,
                multimodal=vision,
            )
        )

    def flag_schema(self) -> ConfigSchema:
        return ConfigSchema(
            component="engine:strata",
            categories={"launch": "Launch settings"},
            fields=[
                ConfigField(
                    key="speedProjection",
                    label="Speed projection (experimental)",
                    category="launch",
                    valueType=ConfigValueType.enum,
                    enumValues=["off", "on"],
                    description=(
                        "Changes answers; experimental.\nStrata describes this as a "
                        "refusal-direction projection: it removes a direction from layers 4-44, "
                        "reduces refusals and shifts ordinary predictions. On identical text "
                        "upstream measures a 0.2-0.4% cost per token; chat speed depends on the "
                        "text generated. See https://github.com/Niko1221/Strata/blob/"
                        "6f32ec070f23ced9f50e704d854d775da52591ab/"
                        "data/experimental-speed-projection/README.md"
                    ),
                    unsetMeans=(
                        "Keep the prepared projection and sampling default. "
                        "New preparations default off."
                    ),
                ),
                ConfigField(
                    key="gpus",
                    label="Graphics cards, main first",
                    category="launch",
                    valueType=ConfigValueType.string_list,
                    description=(
                        "Add this node's card numbers in order, main first, for example 0 then 2. "
                        "Each card must be present and compatible. Several cards share the layers."
                    ),
                    unsetMeans=(
                        "Keep the prepared cards. If none were prepared, "
                        "choose the compatible card with the most memory."
                    ),
                ),
                ConfigField(
                    key="layerSplit",
                    label="Layer boundaries",
                    category="launch",
                    valueType=ConfigValueType.string,
                    description=(
                        "Use auto for placement by free graphics memory. For three cards, "
                        "16,32 starts each later card at that layer. These are boundaries, "
                        "not layer counts."
                    ),
                    unsetMeans=(
                        "Keep the prepared boundaries. New card selections use auto "
                        "with several cards, and no split with one."
                    ),
                ),
            ],
        )
