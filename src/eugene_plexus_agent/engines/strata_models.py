"""The models Strata v0.1.39 publishes as supported (LS4, design §4.4).

Read off upstream's own setup at the commit the adapter pins
(`strata.COMMIT`), never written from memory: `setup.py`'s `MODELS` (the
sizes, each with the families that have it), `FAMILIES` (whose files, in
which repo, under which name) and `HF_REVISIONS` (the commit of each repo
setup downloads from); `docs/MODELS.md` for the one it recommends. Setup's
menu offers nine choices: the original model in four sizes, Swift 1.5 in two
(its Q2_0 files are on the hub, but setup cannot prepare them yet, upstream
#171), the Coder's one size and Unsloth's two.

Each file was checked on the hub at that revision (2026-10-09): every first
shard exists, the hub reads each as `qwen4exp`, and `sizeBytes` is the sum
of the shards as the hub lists them. Upstream's setup accepts a GGUF by
these names alone (`gguf_choice`, `SUPPORTED_GGUFS`), so the adapter's GGUF
requirement names them too (`STRATA_FILES`).

Moving the Strata pin means reading these again from the new setup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from .._generated.models import (
    Context,
    EngineFit,
    EngineFitModel,
    EngineTableFit,
    FitModelKind,
    FitVerdict,
    ModelFormat,
    ModelPreparation,
    PreparationVisionMode,
    PreparedSource,
    SpeedProjectionMode,
    SupportedModel,
)
from .strata_feed import component_id_for

#: setup.py `CONTEXTS`: the context sizes it offers, which a preparation
#: fixes (LS5, B50).
SETUP_CONTEXTS: tuple[int, ...] = (8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288)

#: What a GGUF on the list needs before Strata runs it. The same words the
#: adapter's GGUF requirement carries.
PREPARATION = ModelPreparation(
    recipe="strata-prepare",
    note="an expert pack, a lookup table and an MTP helper",
    contexts=[Context(c) for c in SETUP_CONTEXTS],
    visionModes=list(PreparationVisionMode),
    speedProjectionModes=list(SpeedProjectionMode),
)

_QWEN = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
_SWIFT = "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
_CODER = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF"
_UNSLOTH = "unsloth/Qwen3.8-Flash-Next-GGUF"
_QWEN4_UNSLOTH = "unsloth/Qwen4-35B-A3B-GGUF"

#: setup.py `HF_REVISIONS` and `qwen4_family.GGUF_REVISION`.
_REVISIONS = {
    _QWEN: "ed59f92082b1e93c0e96d60a8b11aab089b52f09",
    _SWIFT: "b22d729eae29b5796f76fb70f91aef549b9fc52c",
    _CODER: "5348543e0147355ac9cbcb031184a3546350988e",
    _UNSLOTH: "38bb39ee97821de2c9009abb7e93950eec396e66",
    _QWEN4_UNSLOTH: "85a51187d937d87d799be9a10fa30732ee31432c",
}

#: setup.py `FAMILIES[...]["by"]`.
_BY = {
    _QWEN: "Qwen; GSQ-RCO quants by ISTA-DASLab",
    _SWIFT: "UkisAI's fine-tune of Qwen3.8-Flash-Next",
    _CODER: "ISTA-DASLab's coding version",
    _UNSLOTH: "Unsloth's ~4-bit quantizations",
    _QWEN4_UNSLOTH: "Qwen; Unsloth Dynamic GGUF quantizations (q4_lite engine)",
}

_SWIFT_ABOUT = (
    "thinks much shorter (-63% thinking tokens, 1.8x sooner answers by its authors' numbers)"
)


def _entry(
    *,
    id: str,
    title: str,
    repo: str,
    file: str,
    quantization: str,
    about: str,
    size: int,
    recommended: bool = False,
    experimental: bool = False,
    license: str | None = None,
    min_engine: str | None = None,
) -> SupportedModel:
    preparation = PREPARATION
    if repo not in (_QWEN, _CODER):
        preparation = preparation.model_copy(
            update={"speedProjectionModes": [SpeedProjectionMode.off]}
        )
    if min_engine is not None:
        preparation = preparation.model_copy(update={"minEngineVersion": min_engine})
    if id == "unsloth-UD-Q4_K_XL":
        preparation = preparation.model_copy(update={"visionModes": None})
    return SupportedModel(
        id=id,
        title=title,
        about=about,
        publisher=_BY[repo],
        license=license,
        format=ModelFormat.gguf,
        architecture="qwen4exp",
        quantization=quantization,
        source=PreparedSource(repoId=repo, file=file, revision=_REVISIONS[repo]),
        sizeBytes=size,
        preparation=preparation,
        recommended=recommended,
        experimental=experimental,
    )


#: In setup's menu order: families as `FAMILIES` lists them, each family's
#: sizes as `MODELS` does with an experimental one last. `id` is setup's own
#: tag for the choice (`FAMILIES[f]["tag"] + model`), which names its pack
#: and configuration. `about` is setup's line for the size, or the family's
#: where the family says more.
SUPPORTED_MODELS: tuple[SupportedModel, ...] = (
    _entry(
        id="Q2_0",
        title="Qwen3.8-Flash-Next Q2_0",
        repo=_QWEN,
        file="Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
        quantization="Q2_0",
        about="2-bit, the fastest",
        size=66_423_878_624,
    ),
    _entry(
        id="IQ2_XS",
        title="Qwen3.8-Flash-Next IQ2_XS",
        repo=_QWEN,
        file="IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
        quantization="IQ2_XS",
        about="2-bit i-quant, a little better quality, close in speed",
        size=68_026_093_024,
        # docs/MODELS.md: "Not sure? Take IQ2_XS."
        recommended=True,
    ),
    _entry(
        id="IQ3_XXS",
        title="Qwen3.8-Flash-Next IQ3_XXS",
        repo=_QWEN,
        file="IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        quantization="IQ3_XXS",
        about="3-bit i-quant, better quality, slower (more CPU work per token)",
        size=75_839_998_528,
    ),
    _entry(
        id="IQ3_S",
        title="Qwen3.8-Flash-Next IQ3_S",
        repo=_QWEN,
        file="IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        quantization="IQ3_S",
        about=(
            "3.5-bit i-quant, the best quality (matches the full model), the slowest; needs a "
            "64 GB PC with little else running"
        ),
        size=83_617_662_656,
    ),
    _entry(
        id="swift-IQ2_XS",
        title="Swift 1.5 IQ2_XS",
        repo=_SWIFT,
        file="Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
        quantization="IQ2_XS",
        about=f"{_SWIFT_ABOUT}; 2-bit i-quant, a little better quality, close in speed",
        size=68_152_167_168,
        license=(
            "Swift Open License 1.0: "
            "https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
        ),
    ),
    _entry(
        id="swift-IQ3_XXS",
        title="Swift 1.5 IQ3_XXS",
        repo=_SWIFT,
        file="Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        quantization="IQ3_XXS",
        about=(f"{_SWIFT_ABOUT}; 3-bit i-quant, better quality, slower (more CPU work per token)"),
        size=75_966_073_120,
        license=(
            "Swift Open License 1.0: "
            "https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
        ),
    ),
    _entry(
        id="coder-IQ1_M",
        title="Qwen3.8-Flash-Next Coder IQ1_M",
        repo=_CODER,
        file="IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf",
        quantization="IQ1_M",
        about=(
            "half the experts (code, tools, images kept): needs ~32 GB of RAM, faster; "
            "weaker outside coding"
        ),
        size=58_408_584_928,
    ),
    _entry(
        id="unsloth-UD-IQ4_XS",
        title="Qwen3.8-Flash-Next (Unsloth) UD-IQ4_XS",
        repo=_UNSLOTH,
        file="UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
        quantization="UD-IQ4_XS",
        about=(
            "~4-bit i-quant (Unsloth Dynamic), between IQ3_S and UD-Q4_K_XL in quality; on a "
            "PC with less than ~80 GB of RAM part of its experts are read from the SSD"
        ),
        size=93_682_584_224,
        # setup.py MODELS["UD-IQ4_XS"]["engine"]: (0, 1, 38) (LS7, B30).
        min_engine="v0.1.38",
    ),
    _entry(
        id="unsloth-UD-Q4_K_XL",
        title="Qwen3.8-Flash-Next (Unsloth) UD-Q4_K_XL",
        repo=_UNSLOTH,
        file="UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        quantization="UD-Q4_K_XL",
        about=(
            "4-bit (Unsloth Dynamic), EXPERIMENTAL: the best quality, but most experts come "
            "from the SSD on a 64 GB PC (7-8.5 tokens/s measured)"
        ),
        size=111_334_654_784,
        experimental=True,
    ),
    # Qwen4-35B-A3B Unsloth GGUF builds (Strata v0.2.28 q4_lite shape engine,
    # qwen4_family.GGUF_QUANTS + GGUF_PLE_SHARDS).
    _entry(
        id="qwen4-35b-a3b-UD-Q4_K_XL",
        title="Qwen4-35B-A3B (Unsloth) UD-Q4_K_XL",
        repo=_QWEN4_UNSLOTH,
        file="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        quantization="UD-Q4_K_XL",
        about=(
            "the default Unsloth Qwen4-35B-A3B pick (q4_lite engine); 24.7 GB trunk + "
            "11.5 GB SSD-mapped PLE shard"
        ),
        size=24_719_106_144 + 11_520_258_240,
        min_engine="v0.2.28",
    ),
    _entry(
        id="qwen4-35b-a3b-UD-IQ4_XS",
        title="Qwen4-35B-A3B (Unsloth) UD-IQ4_XS",
        repo=_QWEN4_UNSLOTH,
        file="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        quantization="UD-IQ4_XS",
        about=(
            "faster Qwen4-35B-A3B (q4_lite engine), fits fully on a 24 GB card; "
            "20.5 GB trunk + 11.5 GB SSD-mapped PLE shard"
        ),
        size=20_516_282_464 + 11_520_258_240,
        min_engine="v0.2.28",
    ),
    _entry(
        id="qwen4-35b-a3b-UD-IQ3_XXS",
        title="Qwen4-35B-A3B (Unsloth) UD-IQ3_XXS",
        repo=_QWEN4_UNSLOTH,
        file="UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        quantization="UD-IQ3_XXS",
        about=(
            "the smallest Qwen4-35B-A3B (q4_lite engine), for 12 to 16 GB cards; "
            "17.2 GB trunk + 11.5 GB SSD-mapped PLE shard"
        ),
        size=17_214_963_808 + 11_520_258_240,
        min_engine="v0.2.28",
    ),
    _entry(
        id="qwen4-35b-a3b-UD-Q5_K_XL",
        title="Qwen4-35B-A3B (Unsloth) UD-Q5_K_XL",
        repo=_QWEN4_UNSLOTH,
        file="UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
        quantization="UD-Q5_K_XL",
        about=(
            "higher quality Qwen4-35B-A3B (q4_lite engine); 27.8 GB trunk + "
            "15.4 GB Q5_1 SSD-mapped PLE shard"
        ),
        size=27_838_636_640 + 15_360_344_256,
        min_engine="v0.2.28",
    ),
    _entry(
        id="qwen4-35b-a3b-UD-Q6_K_XL",
        title="Qwen4-35B-A3B (Unsloth) UD-Q6_K_XL",
        repo=_QWEN4_UNSLOTH,
        file="UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
        quantization="UD-Q6_K_XL",
        about=(
            "near-lossless Qwen4-35B-A3B (q4_lite engine); 30.5 GB trunk + "
            "21.8 GB Q8_0 SSD-mapped PLE shard"
        ),
        size=30_450_999_392 + 21_760_487_616,
        min_engine="v0.2.28",
    ),
    _entry(
        id="qwen4-35b-a3b-UD-Q8_K_XL",
        title="Qwen4-35B-A3B (Unsloth) UD-Q8_K_XL",
        repo=_QWEN4_UNSLOTH,
        file="UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
        quantization="UD-Q8_K_XL",
        about=(
            "the highest quality Unsloth Qwen4-35B-A3B (q4_lite engine); 40.5 GB trunk + "
            "21.8 GB Q8_0 SSD-mapped PLE shard"
        ),
        size=40_530_169_952 + 21_760_487_616,
        min_engine="v0.2.28",
    ),
)

#: The GGUF names Strata's setup accepts: each choice's first shard, without
#: its folder. A GGUF of the same architecture by any other name is not one.
STRATA_FILES: tuple[str, ...] = tuple(
    PurePosixPath(m.source.file).name for m in SUPPORTED_MODELS if m.source.file
)


@dataclass(frozen=True)
class SetupChoice:
    """How upstream's setup names a choice and sizes it (LS5): `--family` and
    `--model`, `FAMILIES[f]["name"]` (the start of its `model_name`), and from
    `MODELS[m]` the experts' size in RAM (`arena_gb`), whether it keeps a
    RAM budget of them instead (`budget`, Unsloth's two), and the RAM setup
    says it needs (`ram_gb`, LS6)."""

    family: str
    model: str
    name: str
    arena_gb: float
    budget: bool = False
    ram_gb: float = 0.0
    #: Model-shape engine geometry (`q4_lite`, `hy4`, `inkling2`, `ling32`), or
    #: None for the base `strata-engine`.
    shape: str | None = None
    #: Minimum card VRAM (GiB) to hold the full trunk on GPU (q4_lite MoE).
    vram_min_gb: float = 0.0
    #: Extra disk (GB) beyond the downloaded GGUF written during preparation.
    extra_disk_gb: float | None = None

    @property
    def component_id(self) -> str:
        return component_id_for(self.shape)

    @property
    def tag(self) -> str:
        """Setup's `tag` lowered: its configuration is `strata-<tag>.json`,
        its pack `packs/<tag>`."""
        prefix = "" if self.family == "qwen" else f"{self.family}-"
        return f"{prefix}{self.model}".lower()

    @property
    def model_name(self) -> str:
        """What setup calls the model it configured: `<family name>-<size>`."""
        return f"{self.name}-{self.model.lower()}"


#: setup.py `FAMILIES[f]["name"]`, `MODELS[m]`, and `qwen4_family.GGUF_QUANTS`.
SETUP_CHOICES: dict[str, SetupChoice] = {
    "Q2_0": SetupChoice("qwen", "Q2_0", "qwen3.8-flash-next", 34.0, ram_gb=48),
    "IQ2_XS": SetupChoice("qwen", "IQ2_XS", "qwen3.8-flash-next", 35.5, ram_gb=48),
    "IQ3_XXS": SetupChoice("qwen", "IQ3_XXS", "qwen3.8-flash-next", 42.9, ram_gb=60),
    "IQ3_S": SetupChoice("qwen", "IQ3_S", "qwen3.8-flash-next", 50.3, ram_gb=62),
    "swift-IQ2_XS": SetupChoice("swift", "IQ2_XS", "swift-1.5", 35.5, ram_gb=48),
    "swift-IQ3_XXS": SetupChoice("swift", "IQ3_XXS", "swift-1.5", 42.9, ram_gb=60),
    "coder-IQ1_M": SetupChoice("coder", "IQ1_M", "qwen3.8-flash-next-coder", 23.4, ram_gb=32),
    "unsloth-UD-IQ4_XS": SetupChoice(
        "unsloth", "UD-IQ4_XS", "qwen3.8-flash-next-unsloth", 59.5, budget=True, ram_gb=48
    ),
    "unsloth-UD-Q4_K_XL": SetupChoice(
        "unsloth", "UD-Q4_K_XL", "qwen3.8-flash-next-unsloth", 77.0, budget=True, ram_gb=48
    ),
    "qwen4-35b-a3b-UD-Q4_K_XL": SetupChoice(
        "qwen4-35b-a3b",
        "UD-Q4_K_XL",
        "qwen4-35b-a3b",
        24.7,
        ram_gb=32,
        shape="q4_lite",
        vram_min_gb=22.0,
        extra_disk_gb=27.0,
    ),
    "qwen4-35b-a3b-UD-IQ4_XS": SetupChoice(
        "qwen4-35b-a3b",
        "UD-IQ4_XS",
        "qwen4-35b-a3b",
        20.5,
        ram_gb=28,
        shape="q4_lite",
        vram_min_gb=20.0,
        extra_disk_gb=23.0,
    ),
    "qwen4-35b-a3b-UD-IQ3_XXS": SetupChoice(
        "qwen4-35b-a3b",
        "UD-IQ3_XXS",
        "qwen4-35b-a3b",
        17.2,
        ram_gb=24,
        shape="q4_lite",
        vram_min_gb=16.0,
        extra_disk_gb=19.5,
    ),
    "qwen4-35b-a3b-UD-Q5_K_XL": SetupChoice(
        "qwen4-35b-a3b",
        "UD-Q5_K_XL",
        "qwen4-35b-a3b",
        27.8,
        ram_gb=36,
        shape="q4_lite",
        vram_min_gb=31.0,
        extra_disk_gb=30.0,
    ),
    "qwen4-35b-a3b-UD-Q6_K_XL": SetupChoice(
        "qwen4-35b-a3b",
        "UD-Q6_K_XL",
        "qwen4-35b-a3b",
        30.5,
        ram_gb=40,
        shape="q4_lite",
        vram_min_gb=48.0,
        extra_disk_gb=32.5,
    ),
    "qwen4-35b-a3b-UD-Q8_K_XL": SetupChoice(
        "qwen4-35b-a3b",
        "UD-Q8_K_XL",
        "qwen4-35b-a3b",
        40.5,
        ram_gb=48,
        shape="q4_lite",
        vram_min_gb=60.0,
        extra_disk_gb=44.5,
    ),
}

#: setup.py `LOW_RAM_HEADROOM_GB`: RAM it keeps beside the experts.
LOW_RAM_HEADROOM_GB = 10
#: setup.py `UNSLOTH_RAM_LEFT_GB`: RAM beside a RAM budget of experts.
UNSLOTH_RAM_LEFT_GB = 24
#: setup.py `--check`: within this much of its `ram_gb` a model is *tight*
#: (the system pages it), not *does not fit*.
TIGHT_GB = 8
#: setup.py: under this much VRAM "Strata will run, but most experts stay on
#: the CPU and it will be slow".
SLOW_VRAM_GB = 11
#: setup.py's own allowance beside the model files (the pack, the MTP helper).
SETUP_DISK_GB = 8
#: Q2_0's experts repacked for an AVX-512 CPU, which setup writes once.
Q2_0_REPACK_GB = 40


def disk_needed(choice: SetupChoice, ram_bytes: int | None) -> int:
    """What setup checks for before it prepares a choice (`main`, its `need`
    with `--gguf-dir`), in bytes as its `free_gb` counts them (1e9)."""
    if choice.extra_disk_gb is not None:
        return int(choice.extra_disk_gb * 1e9)
    gb: float = SETUP_DISK_GB
    if choice.family == "qwen" and choice.model == "Q2_0":
        gb += Q2_0_REPACK_GB
    elif not choice.budget:
        ram_gib = ram_bytes / 2**30 if ram_bytes is not None else 0.0
        if ram_gib < choice.arena_gb + LOW_RAM_HEADROOM_GB:
            gb += choice.arena_gb + 1
    return int(gb * 1e9)


def supported_here(ram_bytes: int | None) -> tuple[SupportedModel, ...]:
    """The list as this node reports it: each preparation's disk by setup's
    rule with this node's RAM (B51)."""
    out = []
    for model in SUPPORTED_MODELS:
        need = disk_needed(SETUP_CHOICES[model.id], ram_bytes)
        assert model.preparation is not None
        preparation = model.preparation.model_copy(update={"diskBytes": need})
        out.append(model.model_copy(update={"preparation": preparation}))
    return tuple(out)


def choice_for_file(path: str) -> tuple[SupportedModel, SetupChoice] | None:
    """The list entry whose first shard is the file at `path` (its name, case
    ignored as the GGUF requirement compares), or None: setup prepares no
    other file."""
    wanted = PureWindowsPath(path).name.lower()
    for model in SUPPORTED_MODELS:
        if model.source.file and PurePosixPath(model.source.file).name.lower() == wanted:
            return model, SETUP_CHOICES[model.id]
    return None


# --- fit: setup's own table, applied to this node (LS6) ---------------------


@dataclass(frozen=True)
class SetupFit:
    """Setup's answer for one choice on one PC, as its `--check` gives it."""

    verdict: FitVerdict
    words: str
    #: The mode it would run in: `ram` (every expert in RAM), `budget` (a RAM
    #: budget of them, the rest from the SSD), `low_ram` (the low-RAM mode) or
    #: `paged` (short of RAM: the system pages them). None when unknown or no.
    mode: str | None = None


def resident_budget_gib(choice: SetupChoice, ram_gib: float) -> int:
    """setup.py `resident_budget_gib`: the GiB of experts a RAM-budget model
    keeps in RAM, the RAM less what it leaves beside them."""
    gib = round(ram_gib) - UNSLOTH_RAM_LEFT_GB
    return max(8, min(gib, int(choice.arena_gb / 1.073741824)))


def low_ram_needed(choice: SetupChoice, ram_gib: float) -> bool:
    """setup.py `low_ram_needed`: the experts do not fit RAM with room beside them."""
    return ram_gib < choice.arena_gb + LOW_RAM_HEADROOM_GB


def low_ram_gpu_gb(choice: SetupChoice, vram_gib: float) -> float:
    """setup.py `low_ram_gpu_gb` at its default 32K context: the experts the
    card's cache holds, its VRAM less ~5 GB for the rest."""
    return max(0.0, min(choice.arena_gb, vram_gib - 5))


def low_ram_fits(choice: SetupChoice, ram_gib: float, vram_gib: float) -> bool:
    """setup.py `low_ram_fits`: the experts the card does not hold fit the RAM
    left beside the rest."""
    return ram_gib - 6 + max(0.0, vram_gib - 5) >= choice.arena_gb


def low_ram_resident(choice: SetupChoice, ram_gib: float, vram_gib: float) -> bool:
    """setup.py `low_ram_resident`: the rest fits RAM with the usual room."""
    rest = choice.arena_gb - low_ram_gpu_gb(choice, vram_gib)
    return ram_gib >= rest + LOW_RAM_HEADROOM_GB


def setup_fit(
    choice: SetupChoice, ram_gib: float, vram_gib: float | list[float | None] | None
) -> SetupFit:
    """Setup's `--check` verdict for one choice (setup.py at the commit the
    adapter pins), mapped onto the fit words: *fits* and the RAM-budget mode
    are `fits`, the low-RAM mode `split`, *tight* `tight`, *does not fit*
    `no`. `ram_gib` is the PC's total RAM in setup's GB (2^30 bytes), as its
    `ram_gb()` reads it; `vram_gib` the card it would use, None when there is
    none it can use: then `unknown`, since setup's rule is about one."""
    if isinstance(vram_gib, list):
        if not vram_gib or any(v is None for v in vram_gib):
            return SetupFit(
                FitVerdict.unknown,
                "selected card memory could not be read; Strata's fit is unknown",
            )
        if len(vram_gib) == 1:
            return setup_fit(choice, ram_gib, vram_gib[0])
        if choice.budget:
            model = next(m for m in SUPPORTED_MODELS if SETUP_CHOICES[m.id] == choice)
            split_need = (model.sizeBytes or 0) / 1e9 + UNSLOTH_RAM_LEFT_GB
            return SetupFit(
                FitVerdict.fits if ram_gib >= split_need else FitVerdict.no,
                "several cards cannot use this model's RAM budget: its files plus 24 GB "
                f"need about {split_need:.0f} GB of RAM; this machine has {ram_gib:.0f} GB",
                "ram" if ram_gib >= split_need else None,
            )
        capacity = sum(max(0, v - 5) for v in vram_gib if v is not None)
        if low_ram_needed(choice, ram_gib) and ram_gib - 6 + capacity >= choice.arena_gb:
            fraction = min(capacity, choice.arena_gb) / choice.arena_gb
            return SetupFit(
                FitVerdict.split,
                f"fits in Strata's low-RAM mode: the selected cards hold about {fraction:.0%} "
                "of its experts after each card's allowance; the rest are read from the SSD "
                "as needed (memory mapping; RAM can fill during long prompts)",
                "low_ram",
            )
        # Preserve the single host arena. Passing a synthetic card through the
        # existing rule gives exactly sum(max(card - 5, 0)), not sum(cards)-5.
        return setup_fit(choice, ram_gib, capacity + 5)
    have = f"this machine has {ram_gib:.0f} GB"
    need = f"about {choice.ram_gb:g} GB of RAM"
    if vram_gib is None:
        return SetupFit(
            FitVerdict.unknown,
            "no graphics card Strata can use was found here, and its setup's rule is about one",
        )
    if choice.shape == "q4_lite" and choice.vram_min_gb > 0:
        if vram_gib >= choice.vram_min_gb:
            return SetupFit(
                FitVerdict.fits,
                f"fits on the card ({vram_gib:.0f} GiB >= {choice.vram_min_gb:g} GiB trunk floor); "
                "the PLE shard stays memory-mapped on the SSD",
                "vram",
            )
        if vram_gib + ram_gib >= choice.arena_gb + LOW_RAM_HEADROOM_GB:
            return SetupFit(
                FitVerdict.split,
                f"runs with overflow experts streamed from RAM ({vram_gib:.0f} GiB VRAM, {have}; "
                f"full GPU fit needs ~{choice.vram_min_gb:g} GiB); the PLE shard stays on the SSD",
                "low_ram",
            )
        return SetupFit(
            FitVerdict.no,
            f"needs about {choice.arena_gb + LOW_RAM_HEADROOM_GB:.0f} GiB across VRAM and RAM "
            f"for the {choice.model} trunk ({vram_gib:.0f} GiB VRAM, {have})",
        )
    slow = (
        "; with under 12 GB of graphics memory most experts stay on the CPU, so it will be slow"
        if vram_gib < SLOW_VRAM_GB
        else ""
    )
    if choice.budget:
        if ram_gib >= choice.ram_gb:
            budget = resident_budget_gib(choice, ram_gib)
            return SetupFit(
                FitVerdict.fits,
                f"Strata keeps {budget} GiB of its {choice.arena_gb:g} GB of experts in RAM "
                f"and reads the rest from the SSD as it answers ({have}){slow}",
                "budget",
            )
        return SetupFit(
            FitVerdict.no,
            f"Strata needs {choice.ram_gb:g} GB of RAM or more for this model, and {have}",
        )
    if low_ram_needed(choice, ram_gib) and low_ram_fits(choice, ram_gib, vram_gib):
        share = low_ram_gpu_gb(choice, vram_gib) / choice.arena_gb
        rest = (
            "the rest stay in RAM"
            if low_ram_resident(choice, ram_gib, vram_gib)
            else "the rest are read from the SSD as needed"
        )
        return SetupFit(
            FitVerdict.split,
            f"fits in Strata's low-RAM mode: the card holds about {share:.0%} of its "
            f"experts and {rest} ({have}){slow}",
            "low_ram",
        )
    if ram_gib >= choice.ram_gb:
        return SetupFit(
            FitVerdict.fits,
            f"Strata keeps its {choice.arena_gb:g} GB of experts in RAM: it needs {need}, "
            f"and {have}{slow}",
            "ram",
        )
    if ram_gib >= choice.ram_gb - TIGHT_GB:
        return SetupFit(
            FitVerdict.tight,
            f"Strata needs {need} and {have}: the system will page part of its experts "
            "from disk, which is much slower, and it may not start",
            "paged",
        )
    return SetupFit(FitVerdict.no, f"Strata needs {need} for this model, and {have}")


def engine_fit_of(choice: SetupChoice, ram_gib: float, vram_gib: float | None) -> EngineFit:
    answer = setup_fit(choice, ram_gib, vram_gib)
    return EngineFit(
        estimated=True,
        verdict=answer.verdict,
        model=FitModelKind.engine_table,
        reason=answer.words,
        ramBytes=int(choice.ram_gb * 2**30),
    )


def fit_table(ram_bytes: int | None, vram_bytes: int | None) -> EngineFitModel:
    """Setup's answer for every model on the list, on this node (LS6): its
    total RAM, and the card it would use (`vram_bytes`; None: none it can
    use). A node whose RAM could not be read has every row *not estimated*."""
    rows: list[EngineTableFit] = []
    vram_gib = vram_bytes / 2**30 if vram_bytes is not None else None
    for model in SUPPORTED_MODELS:
        choice = SETUP_CHOICES[model.id]
        if ram_bytes is None:
            fit = EngineFit(
                estimated=False,
                model=FitModelKind.engine_table,
                reason="this machine's RAM could not be read, and Strata's setup sizes by it",
            )
        else:
            fit = engine_fit_of(choice, ram_bytes / 2**30, vram_gib)
        file = PurePosixPath(model.source.file).name if model.source.file else model.id
        rows.append(EngineTableFit(file=file, supportedModel=model.id, fit=fit))
    return EngineFitModel(kind=FitModelKind.engine_table, table=rows)


def experts_in_ram_bytes(choice: SetupChoice) -> int:
    """What the `ram` mode copies into RAM: the experts, in setup's GB."""
    return math.ceil(choice.arena_gb * 1e9)
