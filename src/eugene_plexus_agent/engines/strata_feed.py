"""Signed-feed package catalog and host selection for Strata v0.2.28+.

Upstream Strata publishes `strata-feed.json` (and `strata-feed-linux-aarch64.json`
for DGX Spark) with verified SHA-256 digests and `manifest_sha256` hashes for:

* `control`: self-contained `strata-control` runtime (bundled Python, CLI,
  `serve/server.py`, `setup.py`, and preparation tools), one per platform.
* `engine`: the base `strata-engine` binary (Qwen3.8-Flash-Next, Qwen3.6, Ornith).
* `shape_engines`: geometry-compiled engines (`q4_lite` for Qwen4-35B-A3B,
  `hy4` for HY-V4-Flash, `inkling2`, `ling32`), stored side-by-side under
  `<components>/shapes/<shape>/engine/` without replacing the base engine.
* `dsv41`: DeepSeek V4.1 engine packages.

The last-verified feed is shipped beside this module (`strata_feed.json`,
refreshed by `scripts/strata-feed.py <tag>`), so host planning works offline
and deterministically while live feed overrides (`EUGENE_PLEXUS_STRATA_FEED`)
work when configured.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .._generated.models import HostAccelerator
from .._http import egress_ssl_context
from .acquisition import ReleaseAsset, Unavailable

SHIPPED_FEED_FILE = Path(__file__).with_name("strata_feed.json")
RELEASE_BASE_URL = "https://github.com/Niko1221/Strata/releases/download/{tag}"

#: Maps Eugene's `(os, arch)` to Strata feed platform keys.
_PLATFORM_MAP: dict[tuple[str, str], str] = {
    ("windows", "x64"): "windows-x86_64",
    ("linux", "x64"): "linux-x86_64",
    ("linux", "arm64"): "linux-aarch64",
    ("macos", "arm64"): "macos-arm64",
}

#: Maps Eugene's `HostAccelerator.accelerator` to Strata feed backend keys.
_BACKEND_MAP: dict[str, str] = {
    "cuda": "cuda",
    "rocm": "hip",
    "metal": "metal",
    "sycl": "sycl",
}


def component_id_for(shape: str | None) -> str:
    """Component identifier for the base engine (`None`) or a shape engine."""
    if not shape:
        return "strata-engine"
    if shape == "dsv41":
        return "strata-dsv41"
    return f"strata-{shape.replace('_', '-')}"


def shape_from_component_id(component_id: str) -> str | None:
    """Inverse of `component_id_for`: `strata-q4-lite` -> `q4_lite`, `strata-engine` -> None."""
    cleaned = component_id.strip().lower()
    if cleaned in ("", "strata-engine"):
        return None
    if cleaned == "strata-dsv41":
        return "dsv41"
    if cleaned.startswith("strata-"):
        return cleaned.removeprefix("strata-").replace("-", "_")
    return None


@dataclass(frozen=True)
class ControlPackage:
    version: str
    platform: str
    format: str
    url: str
    size: int
    sha256: str
    entry: str = "strata.py"

    def asset(self) -> ReleaseAsset:
        name = self.url.rsplit("/", 1)[-1]
        return ReleaseAsset(name=name, url=self.url, size=self.size, digest=f"sha256:{self.sha256}")


@dataclass(frozen=True)
class EnginePackage:
    version: str
    platform: str
    backend: str
    variant: str
    format: str
    url: str
    size: int
    sha256: str
    manifest_sha256: str | None = None
    shape: str | None = None
    archs: tuple[str, ...] = ()

    @property
    def component_id(self) -> str:
        return component_id_for(self.shape)

    @property
    def variant_label(self) -> str:
        if self.variant:
            return f"{self.platform}-{self.backend}-{self.variant}"
        return f"{self.platform}-{self.backend}"

    @property
    def install_dirname(self) -> str:
        if self.variant:
            return f"{self.version}-{self.platform}-{self.backend}-{self.variant}"
        return f"{self.version}-{self.platform}-{self.backend}"

    def asset(self) -> ReleaseAsset:
        name = self.url.rsplit("/", 1)[-1]
        return ReleaseAsset(name=name, url=self.url, size=self.size, digest=f"sha256:{self.sha256}")


@dataclass(frozen=True)
class StrataFeed:
    release: str
    schema_version: int
    control_version: str
    control: tuple[ControlPackage, ...]
    engine: tuple[EnginePackage, ...]
    shape_engines: tuple[EnginePackage, ...]
    dsv41: tuple[EnginePackage, ...]
    sequence: int | None = None

    def packages_for_shape(self, shape: str | None) -> tuple[EnginePackage, ...]:
        if not shape:
            return self.engine
        if shape == "dsv41":
            return self.dsv41
        return tuple(p for p in self.shape_engines if p.shape == shape)


def _resolve_url(url: str, base_url: str | None) -> str:
    if url.startswith(("https://", "http://")) or not base_url:
        return url
    return f"{base_url.rstrip('/')}/{url.lstrip('/')}"


def _parse_control(raw: dict[str, Any], *, version: str, base_url: str | None) -> ControlPackage:
    return ControlPackage(
        version=str(raw.get("version") or version),
        platform=str(raw["platform"]),
        format=str(raw.get("format") or "tar.gz"),
        url=_resolve_url(str(raw["url"]), base_url),
        size=int(raw["size"]),
        sha256=str(raw["sha256"]).lower(),
        entry=str(raw.get("entry") or "strata.py"),
    )


def _parse_engine(
    raw: dict[str, Any], *, forced_shape: str | None = None, base_url: str | None
) -> EnginePackage:
    shape = forced_shape if forced_shape is not None else raw.get("shape")
    archs_raw = raw.get("archs") or ()
    return EnginePackage(
        version=str(raw["version"]),
        platform=str(raw["platform"]),
        backend=str(raw["backend"]).lower(),
        variant=str(raw.get("variant") or "").lower(),
        format=str(raw.get("format") or "tar.gz"),
        url=_resolve_url(str(raw["url"]), base_url),
        size=int(raw["size"]),
        sha256=str(raw["sha256"]).lower(),
        manifest_sha256=(
            str(raw["manifest_sha256"]).lower() if raw.get("manifest_sha256") else None
        ),
        shape=str(shape) if shape else None,
        archs=tuple(str(a) for a in archs_raw if isinstance(a, str)),
    )


def parse_feed(data: dict[str, Any], *, base_url: str | None = None) -> StrataFeed:
    """Parse a Strata feed JSON document into typed packages."""
    release = str(data.get("release") or "v0.2.28")
    schema_version = int(data.get("schema_version") or 1)
    seq = data.get("sequence")
    sequence = int(seq) if isinstance(seq, int) and not isinstance(seq, bool) else None

    raw_ctrl = data.get("control")
    ctrl_section: dict[str, Any] = raw_ctrl if isinstance(raw_ctrl, dict) else {}
    control_version = str(ctrl_section.get("version") or "")
    control_pkgs = tuple(
        _parse_control(p, version=control_version, base_url=base_url)
        for p in ctrl_section.get("packages") or ()
        if isinstance(p, dict)
    )

    def _section_engines(
        name: str, *, forced_shape: str | None = None
    ) -> tuple[EnginePackage, ...]:
        raw_sec = data.get(name)
        sec: dict[str, Any] = raw_sec if isinstance(raw_sec, dict) else {}
        return tuple(
            _parse_engine(p, forced_shape=forced_shape, base_url=base_url)
            for p in sec.get("packages") or ()
            if isinstance(p, dict)
        )

    return StrataFeed(
        release=release,
        schema_version=schema_version,
        control_version=control_version,
        control=control_pkgs,
        engine=_section_engines("engine"),
        shape_engines=_section_engines("shape_engines"),
        dsv41=_section_engines("dsv41", forced_shape="dsv41"),
        sequence=sequence,
    )


def shipped_feed() -> StrataFeed:
    """Read the verified feed snapshot shipped beside this module."""
    data = json.loads(SHIPPED_FEED_FILE.read_text(encoding="utf-8"))
    return parse_feed(data)


def load_feed_file(path: Path) -> StrataFeed:
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_feed(data)


def fetch_feed(url: str | None = None) -> StrataFeed:
    """Fetch a live feed JSON from `url` or `EUGENE_PLEXUS_STRATA_FEED`."""
    target = url or os.environ.get("EUGENE_PLEXUS_STRATA_FEED") or os.environ.get("STRATA_FEED")
    if not target:
        return shipped_feed()
    if not target.endswith(".json"):
        base = target.rstrip("/")
        target = f"{base}/strata-feed.json"
    else:
        base = target.rsplit("/", 1)[0]
    request = urllib.request.Request(target, headers={"User-Agent": "eugene-plexus-agent"})
    with urllib.request.urlopen(request, timeout=15.0, context=egress_ssl_context()) as response:
        raw = json.loads(response.read().decode("utf-8"))
    return parse_feed(raw, base_url=base)


def _enum_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value.value if hasattr(value, "value") else value).lower()


def platform_for(host: HostAccelerator) -> str | None:
    os_val = _enum_str(host.os)
    arch_val = _enum_str(host.arch)
    return _PLATFORM_MAP.get((os_val, arch_val))


def select_control(feed: StrataFeed, host: HostAccelerator) -> ControlPackage | Unavailable:
    platform = platform_for(host)
    if platform is None:
        return Unavailable(
            f"Strata has no control package for {host.os}/{host.arch}. "
            "Supported platforms: Windows x64, Linux x64, Linux ARM64, and macOS Apple Silicon."
        )
    match = next((p for p in feed.control if p.platform == platform), None)
    if match is None:
        return Unavailable(f"Strata feed {feed.release} has no control package for {platform}.")
    return match


def _parse_cuda_major(version: str | None) -> float:
    try:
        return float(version or "0")
    except ValueError:
        return 0.0


def _match_explicit_variant(
    candidates: tuple[EnginePackage, ...], platform: str, requested: str
) -> EnginePackage | None:
    wanted = requested.strip().lower()
    for pkg in candidates:
        if pkg.platform != platform:
            continue
        aliases = {
            pkg.variant_label.lower(),
            f"{pkg.backend}-{pkg.variant}".lower() if pkg.variant else pkg.backend.lower(),
            pkg.variant.lower() if pkg.variant else pkg.backend.lower(),
        }
        if wanted in aliases:
            return pkg
    return None


def select_engine(
    feed: StrataFeed,
    host: HostAccelerator,
    *,
    shape: str | None = None,
    variant: str | None = None,
) -> EnginePackage | Unavailable:
    """Select the exact base or shape engine package for `host` from `feed`."""
    platform = platform_for(host)
    if platform is None:
        return Unavailable(
            f"Strata has no engine package for {host.os}/{host.arch}. "
            "Supported platforms: Windows x64, Linux x64, Linux ARM64, and macOS Apple Silicon."
        )

    pool = feed.packages_for_shape(shape)
    on_platform = tuple(p for p in pool if p.platform == platform)
    label = component_id_for(shape)
    if not on_platform:
        return Unavailable(f"Strata feed {feed.release} has no {label} package for {platform}.")

    if variant is not None:
        matched = _match_explicit_variant(on_platform, platform, variant)
        if matched is None:
            available = ", ".join(sorted(p.variant_label for p in on_platform))
            return Unavailable(
                f"Strata {label} has no variant {variant!r} on {platform}; available: {available}."
            )
        return matched

    accel = _enum_str(host.accelerator)
    backend = _BACKEND_MAP.get(accel)
    if backend is None:
        return Unavailable(
            f"Strata requires a supported GPU accelerator (CUDA, ROCm/HIP, Metal, or SYCL); "
            f"this host reported {accel or 'none'}."
        )

    by_backend = tuple(p for p in on_platform if p.backend == backend)
    if not by_backend:
        available = ", ".join(sorted({p.backend for p in on_platform}))
        return Unavailable(
            f"Strata {label} has no {backend} package on {platform} (available: {available})."
        )

    if backend == "cuda":
        cuda = _parse_cuda_major(host.acceleratorVersion)
        if cuda < 12:
            return Unavailable(
                "Strata requires an NVIDIA driver supporting CUDA 12 or 13 "
                "(driver 575+ for CUDA 12, 580+ for CUDA 13). Update the driver first."
            )
        preferred = ("cuda13", "cuda12") if cuda >= 13 else ("cuda12",)
        for want in preferred:
            found = next((p for p in by_backend if p.variant == want), None)
            if found is not None:
                return found
        return Unavailable(f"Strata {label} has no CUDA {int(cuda)} package on {platform}.")

    if len(by_backend) == 1:
        return by_backend[0]

    # Multiple GPU-architecture packages for the same backend (AMD HIP families).
    # Never guess a GFX target: ask for an explicit variant naming the card family.
    choices = ", ".join(sorted(p.variant_label for p in by_backend))
    return Unavailable(
        f"Strata {label} publishes separate {backend.upper()} builds per GPU family on {platform}; "
        f"select one explicitly via variant ({choices})."
    )
