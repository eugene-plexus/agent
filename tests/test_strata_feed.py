"""Feed-driven multi-shape Strata v0.2.28 tests (Option 3).

Covers:
* `strata_feed`: parsing the shipped v0.2.28 feed across all 4 platforms,
  backends (CUDA 12/13, AMD HIP, Apple Metal, Intel SYCL), and shape engines
  (`q4_lite`, `hy4`, `inkling2`, `ling32`, `dsv41`).
* `strata_install`: feed-driven `StrataInstaller` installing `strata-control`
  + base `strata-engine` into `components/`, plus on-demand
  `ensure_shape_engine` with archive SHA-256 and `manifest_sha256` verification.
* `strata` & `strata_settings`: `"exe": "component:..."` resolution, Qwen4-35B-A3B
  flags (`--native-dense-gguf`, `--kv`, `arch`, `shape_title`), multi-backend
  device selection (CUDA, ROCm, Metal), and `default_env` (`STRATA_COMPONENTS_DIR`).
* `strata_models` & `strata_prepare`: Qwen4-35B-A3B Unsloth GGUF catalog entries
  and on-demand shape acquisition during preparation.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

from eugene_plexus_agent._generated.models import (
    ComputeDevice,
    EngineKind,
    HostAccelerator,
    Origin,
    RuntimeSpec,
)
from eugene_plexus_agent.engines import (
    strata,
    strata_feed,
    strata_install,
    strata_models,
    strata_prepare,
    strata_settings,
)
from eugene_plexus_agent.engines.acquisition import (
    AcquisitionError,
    AcquisitionPlan,
    ManagedStore,
    Unavailable,
    _Progress,
)
from eugene_plexus_agent.engines.base import DiscoveredBinary
from eugene_plexus_agent.preparation import Progress
from eugene_plexus_agent.supervisor import SpawnPlanError

from .strata_fakes import cuda, snap


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_zip(path: Path, files: dict[str, bytes]) -> tuple[bytes, str]:
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    raw = path.read_bytes()
    return raw, _sha256_bytes(raw)


def _control_zip(tmp_path: Path, name: str = "control.zip") -> tuple[Path, int, str]:
    exe_name = "python/python.exe" if os.name == "nt" else "python/bin/python3"
    zpath = tmp_path / name
    # Minimal runnable scripts for smoke checks (--help)
    files = {
        "strata.py": b"import sys\nprint('strata ok')\n",
        "setup.py": b"import sys\nprint('setup ok')\n",
        "serve/server.py": b"import sys\nprint('server ok')\n",
        exe_name: b"stub",
    }
    raw, digest = _make_zip(zpath, files)
    return zpath, len(raw), digest


def _engine_zip(
    tmp_path: Path,
    *,
    component_id: str,
    version: str,
    platform: str,
    backend: str,
    variant: str = "",
    shape: str | None = None,
    extra_programs: tuple[str, ...] = (),
    name: str = "engine.zip",
) -> tuple[Path, int, str, str]:
    ext = ".exe" if os.name == "nt" else ""
    entrypoint = f"strata{ext}"
    manifest_obj: dict[str, object] = {
        "schema_version": 2,
        "id": component_id,
        "name": component_id,
        "version": version,
        "platform": platform,
        "backend": backend,
        "variant": variant,
        "entrypoint": entrypoint,
        "files": [],
    }
    if shape is not None:
        manifest_obj["shape"] = shape
    manifest_bytes = json.dumps(manifest_obj, indent=2).encode("utf-8")
    manifest_sha = _sha256_bytes(manifest_bytes)
    files: dict[str, bytes] = {
        "engine-component.json": manifest_bytes,
        entrypoint: b"native-stub",
        f"strata-vision{ext}": b"vision-stub",
    }
    for prog in extra_programs:
        files[f"{prog}{ext}"] = b"prog-stub"
    zpath = tmp_path / name
    raw, digest = _make_zip(zpath, files)
    return zpath, len(raw), digest, manifest_sha


# --------------------------------------------------------------------------- #
# 1. Feed loading & multi-platform / multi-backend / multi-shape selection
# --------------------------------------------------------------------------- #


def test_shipped_feed_has_all_platforms_backends_and_shapes() -> None:
    feed = strata_feed.shipped_feed()
    assert feed.release == "v0.2.28"
    assert feed.control_version == "0.1.75.2"
    assert {p.platform for p in feed.control} == {
        "windows-x86_64",
        "linux-x86_64",
        "linux-aarch64",
        "macos-arm64",
    }
    assert {p.shape for p in feed.shape_engines} == {"q4_lite", "hy4", "inkling2", "ling32"}
    assert len(feed.dsv41) >= 5
    for pkg in (*feed.control, *feed.engine, *feed.shape_engines, *feed.dsv41):
        assert pkg.url.startswith("https://")
        assert len(pkg.sha256) == 64
        assert pkg.size > 0


@pytest.mark.parametrize(
    ("host", "variant", "expected_variant"),
    [
        (
            HostAccelerator(
                os="windows", arch="x64", accelerator="cuda", acceleratorVersion="13.3"
            ),
            None,
            "windows-x86_64-cuda-cuda13",
        ),
        (
            HostAccelerator(
                os="windows", arch="x64", accelerator="cuda", acceleratorVersion="12.6"
            ),
            None,
            "windows-x86_64-cuda-cuda12",
        ),
        (
            HostAccelerator(os="linux", arch="x64", accelerator="cuda", acceleratorVersion="13.0"),
            None,
            "linux-x86_64-cuda-cuda13",
        ),
        (
            HostAccelerator(
                os="linux", arch="arm64", accelerator="cuda", acceleratorVersion="13.0"
            ),
            None,
            "linux-aarch64-cuda-cuda13",
        ),
        (
            HostAccelerator(os="macos", arch="arm64", accelerator="metal"),
            None,
            "macos-arm64-metal",
        ),
        (
            HostAccelerator(os="linux", arch="x64", accelerator="sycl"),
            None,
            "linux-x86_64-sycl",
        ),
        (
            HostAccelerator(os="windows", arch="x64", accelerator="rocm"),
            "windows-x86_64-hip-rx9070",
            "windows-x86_64-hip-rx9070",
        ),
        (
            HostAccelerator(os="linux", arch="x64", accelerator="rocm"),
            "hip-halo",
            "linux-x86_64-hip-halo",
        ),
    ],
)
def test_plan_selects_feed_packages_across_platforms_and_backends(
    host: HostAccelerator, variant: str | None, expected_variant: str
) -> None:
    selected = strata_install.plan(host, None, variant)
    assert isinstance(selected, AcquisitionPlan), selected
    assert selected.version == strata.VERSION
    assert selected.variant == expected_variant
    assert len(selected.assets) == 2
    assert all(a.sha256 for a in selected.assets)


def test_plan_refuses_unsupported_hosts_and_ambiguous_rocm_with_clear_reason() -> None:
    intel_mac = HostAccelerator(os="macos", arch="x64", accelerator="none")
    assert isinstance(strata_install.plan(intel_mac, None, None), Unavailable)

    old_cuda = HostAccelerator(
        os="windows", arch="x64", accelerator="cuda", acceleratorVersion="11.8"
    )
    res_old = strata_install.plan(old_cuda, None, None)
    assert isinstance(res_old, Unavailable) and "CUDA 12" in res_old.reason

    ambiguous_amd = HostAccelerator(os="windows", arch="x64", accelerator="rocm")
    res_amd = strata_install.plan(ambiguous_amd, None, None)
    assert isinstance(res_amd, Unavailable)
    assert "rdna3" in res_amd.reason and "rx9070" in res_amd.reason


def test_select_shape_engine_for_all_geometries() -> None:
    feed = strata_feed.shipped_feed()
    win_cu13 = HostAccelerator(
        os="windows", arch="x64", accelerator="cuda", acceleratorVersion="13.1"
    )
    for shape in ("q4_lite", "hy4", "inkling2", "ling32"):
        pkg = strata_feed.select_engine(feed, win_cu13, shape=shape)
        assert isinstance(pkg, strata_feed.EnginePackage), (shape, pkg)
        assert pkg.shape == shape
        assert pkg.component_id == f"strata-{shape.replace('_', '-')}"
        assert pkg.manifest_sha256 and len(pkg.manifest_sha256) == 64

    mac = HostAccelerator(os="macos", arch="arm64", accelerator="metal")
    q4_mac = strata_feed.select_engine(feed, mac, shape="q4_lite")
    assert isinstance(q4_mac, strata_feed.EnginePackage)
    assert q4_mac.backend == "metal"

    lin_cu13 = HostAccelerator(
        os="linux", arch="x64", accelerator="cuda", acceleratorVersion="13.0"
    )
    dsv = strata_feed.select_engine(feed, lin_cu13, shape="dsv41")
    assert isinstance(dsv, strata_feed.EnginePackage)
    assert dsv.component_id == "strata-dsv41"


# --------------------------------------------------------------------------- #
# 2. Feed-driven StrataInstaller & on-demand ensure_shape_engine
# --------------------------------------------------------------------------- #


def test_feed_installer_and_on_demand_shape_engine_verify_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl_zip, ctrl_size, ctrl_sha = _control_zip(tmp_path)
    eng_zip, eng_size, eng_sha, eng_msha = _engine_zip(
        tmp_path,
        component_id="strata-engine",
        version="0.1.73",
        platform="windows-x86_64",
        backend="cuda",
        variant="cuda13",
        name="engine.zip",
    )
    q4_zip, q4_size, q4_sha, q4_msha = _engine_zip(
        tmp_path,
        component_id="strata-q4-lite",
        version="0.1.75.1",
        platform="windows-x86_64",
        backend="cuda",
        variant="cuda13",
        shape="q4_lite",
        extra_programs=("strata-q4-lite",),
        name="q4_lite.zip",
    )

    fake_feed = strata_feed.parse_feed(
        {
            "release": "v0.2.28",
            "schema_version": 1,
            "control": {
                "version": "0.1.75.2",
                "packages": [
                    {
                        "platform": "windows-x86_64",
                        "format": "zip",
                        "size": ctrl_size,
                        "sha256": ctrl_sha,
                        "url": "https://example.invalid/strata-control.zip",
                    }
                ],
            },
            "engine": {
                "packages": [
                    {
                        "version": "0.1.73",
                        "platform": "windows-x86_64",
                        "backend": "cuda",
                        "variant": "cuda13",
                        "format": "zip",
                        "size": eng_size,
                        "sha256": eng_sha,
                        "manifest_sha256": eng_msha,
                        "url": "https://example.invalid/strata-engine.zip",
                    }
                ]
            },
            "shape_engines": {
                "packages": [
                    {
                        "shape": "q4_lite",
                        "version": "0.1.75.1",
                        "platform": "windows-x86_64",
                        "backend": "cuda",
                        "variant": "cuda13",
                        "format": "zip",
                        "size": q4_size,
                        "sha256": q4_sha,
                        "manifest_sha256": q4_msha,
                        "url": "https://example.invalid/strata-q4-lite.zip",
                    }
                ]
            },
            "dsv41": {"packages": []},
        }
    )

    files_by_url = {
        "https://example.invalid/strata-control.zip": ctrl_zip,
        "https://example.invalid/strata-engine.zip": eng_zip,
        "https://example.invalid/strata-q4-lite.zip": q4_zip,
    }
    downloads: list[str] = []

    def fake_download(asset, destination: Path, progress) -> None:
        downloads.append(asset.url)
        destination.write_bytes(files_by_url[asset.url].read_bytes())

    monkeypatch.setattr(strata_feed, "shipped_feed", lambda: fake_feed)
    monkeypatch.setattr(strata_install, "_download", fake_download)
    # Smoke checks run with stub executables: intercept _run_command cleanly.
    ran: list[list[str]] = []
    monkeypatch.setattr(
        strata_install, "_run_command", lambda argv, progress, cwd, env=None: ran.append(argv)
    )

    host = HostAccelerator(os="windows", arch="x64", accelerator="cuda", acceleratorVersion="13.2")
    selected = strata_install.plan(host, None, None)
    assert isinstance(selected, AcquisitionPlan)

    store = ManagedStore(tmp_path / "owned", EngineKind.strata)
    installer = strata_install.StrataInstaller(store, EngineKind.strata)
    progress = _Progress(EngineKind.strata)
    installer._install(selected, progress, store.build_dir(".staging-v0.2.28"))
    assert progress.committed is True

    build = store.build_dir("v0.2.28")
    control_root = build / "control"
    assert (control_root / "serve" / "server.py").is_file()
    assert strata_install.tools_installed(control_root)
    assert strata_install.resolve_component_binary(
        control_root, "component:strata-engine"
    ).is_file()

    # On-demand shape acquisition for q4_lite:
    downloads.clear()
    q4_exe = strata_install.ensure_shape_engine(
        control_root, shape="q4_lite", host=host, feed=fake_feed
    )
    assert q4_exe.is_file()
    assert downloads == ["https://example.invalid/strata-q4-lite.zip"]

    # Second call uses already-installed component with zero network downloads.
    downloads.clear()
    q4_again = strata_install.ensure_shape_engine(
        control_root, shape="q4_lite", host=host, feed=fake_feed
    )
    assert q4_again == q4_exe
    assert downloads == []

    # Both programs in strata-q4-lite resolve cleanly.
    standalone = strata_install.resolve_component_binary(
        control_root, "component:strata-q4-lite/strata-q4-lite"
    )
    assert standalone.is_file() and standalone.stem == "strata-q4-lite"


def test_shape_engine_refuses_tampered_manifest_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q4_zip, q4_size, q4_sha, _ = _engine_zip(
        tmp_path,
        component_id="strata-q4-lite",
        version="0.1.75.1",
        platform="windows-x86_64",
        backend="cuda",
        variant="cuda13",
        shape="q4_lite",
        name="bad_q4.zip",
    )
    bad_feed = strata_feed.parse_feed(
        {
            "release": "v0.2.28",
            "schema_version": 1,
            "control": {"version": "0.1.75.2", "packages": []},
            "engine": {"packages": []},
            "shape_engines": {
                "packages": [
                    {
                        "shape": "q4_lite",
                        "version": "0.1.75.1",
                        "platform": "windows-x86_64",
                        "backend": "cuda",
                        "variant": "cuda13",
                        "format": "zip",
                        "size": q4_size,
                        "sha256": q4_sha,
                        "manifest_sha256": "0" * 64,
                        "url": "https://example.invalid/bad-q4.zip",
                    }
                ]
            },
            "dsv41": {"packages": []},
        }
    )
    monkeypatch.setattr(
        strata_install,
        "_download",
        lambda asset, dst, prog: dst.write_bytes(q4_zip.read_bytes()),
    )
    control_root = tmp_path / "build" / "control"
    (control_root / "serve").mkdir(parents=True)
    host = HostAccelerator(os="windows", arch="x64", accelerator="cuda", acceleratorVersion="13.2")
    with pytest.raises(AcquisitionError, match="manifest"):
        strata_install.ensure_shape_engine(control_root, shape="q4_lite", host=host, feed=bad_feed)
    assert not (tmp_path / "build" / "components" / "shapes" / "q4_lite").exists()


# --------------------------------------------------------------------------- #
# 3. Component resolution, Qwen4-35B-A3B config launch, multi-backend devices
# --------------------------------------------------------------------------- #


def _make_v0228_control(tmp_path: Path) -> tuple[Path, Path]:
    build = tmp_path / "v0.2.28"
    root = build / "control"
    server = root / "serve" / "server.py"
    py = root / ("python/python.exe" if os.name == "nt" else "python/bin/python3")
    for p in (server, py):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    ext = ".exe" if os.name == "nt" else ""
    q4_dir = (
        build
        / "components"
        / "shapes"
        / "q4_lite"
        / "engine"
        / "0.1.75.1-windows-x86_64-cuda-cuda13"
    )
    q4_dir.mkdir(parents=True)
    (q4_dir / "engine-component.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "id": "strata-q4-lite",
                "shape": "q4_lite",
                "version": "0.1.75.1",
                "entrypoint": f"strata{ext}",
            }
        ),
        encoding="utf-8",
    )
    (q4_dir / f"strata{ext}").touch()
    return root, server


def test_qwen4_component_config_launches_and_missing_shape_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, server = _make_v0228_control(tmp_path)
    monkeypatch.setattr(strata, "detect_devices", lambda: snap(cuda(32, index=0)))
    models = tmp_path / "models"
    (models / "pack").mkdir(parents=True)
    (models / "trunk40.gguf").touch()
    (models / "ple-shard2.gguf").touch()
    tok = models / "tokenizer"
    tok.mkdir()
    for name in ("vocab.json", "merges.txt", "token_type.json"):
        (tok / name).touch()

    cfg = {
        "exe": "component:strata-q4-lite",
        "arch": "qwen4exp_q4_lite",
        "shape_title": "Qwen4-35B-A3B",
        "backend": "cuda",
        "cuda": 12,
        "args": [
            "--pack",
            "pack",
            "--native",
            "trunk40.gguf",
            "--native-dense-gguf",
            "trunk40.gguf",
            "--ple-gguf",
            "ple-shard2.gguf",
            "--kv",
            "int8",
            "--max-context",
            "32768",
        ],
        "tokenizer": "tokenizer",
    }
    cfg_path = models / "strata-qwen4.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    prov = models / "qwen4.eugene-prepared.json"
    prov.write_text(json.dumps({"engine": "strata", "entry": cfg_path.name}), encoding="utf-8")

    adapter = strata.StrataAdapter()
    spec = RuntimeSpec(name="q4", engine="strata", modelPath=str(prov))
    binary = DiscoveredBinary(server, Origin.managed)
    prepared = adapter.prepare_config(spec, binary)
    assert "shapes" in str(prepared["exe"]) and "q4_lite" in str(prepared["exe"])
    assert prepared["arch"] == "qwen4exp_q4_lite"
    assert "--native-dense-gguf" in prepared["args"]

    env = adapter.default_env(spec, binary)
    assert env["STRATA_COMPONENTS_DIR"] == str(root.parent / "components")
    assert env["PYTHONNOUSERSITE"] == "1"

    # Missing shape component is refused cleanly — never downloaded on launch.
    cfg["exe"] = "component:strata-hy4"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SpawnPlanError, match="strata-hy4"):
        adapter.prepare_config(spec, binary)


def test_strata_settings_accepts_metal_unified_and_rocm_cards() -> None:
    metal = ComputeDevice(
        kind="metal",
        index=0,
        memoryTotalBytes=64 * 2**30,
        memoryFreeBytes=48 * 2**30,
        sharedMemory=True,
    )
    rocm = ComputeDevice(
        kind="rocm",
        index=0,
        memoryTotalBytes=24 * 2**30,
        memoryFreeBytes=22 * 2**30,
        sharedMemory=False,
    )
    assert strata_settings.selected_cards(snap(metal), None) == [metal]
    assert strata_settings.selected_cards(snap(metal), [0]) == [metal]
    assert strata_settings.selected_cards(snap(rocm), [0]) == [rocm]
    assert strata.strata_card(snap(metal)) == metal


# --------------------------------------------------------------------------- #
# 4. Qwen4-35B-A3B catalog entries & preparation on-demand shape acquisition
# --------------------------------------------------------------------------- #


def test_qwen4_unsloth_ggufs_are_in_supported_models_and_prepare_fetches_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q4_ids = [m.id for m in strata_models.SUPPORTED_MODELS if m.id.startswith("qwen4-35b-a3b-")]
    assert "qwen4-35b-a3b-UD-Q4_K_XL" in q4_ids
    assert "qwen4-35b-a3b-UD-IQ4_XS" in q4_ids
    assert "qwen4-35b-a3b-UD-IQ3_XXS" in q4_ids
    assert strata_models.SETUP_CHOICES["qwen4-35b-a3b-UD-Q4_K_XL"].shape == "q4_lite"

    root, _server = _make_v0228_control(tmp_path)
    monkeypatch.setattr(strata_prepare, "detect_devices", lambda: snap(cuda(32, index=0)))
    monkeypatch.setattr(strata_prepare, "venv_python", lambda _root: Path(sys.executable))

    ensured: list[str] = []

    def fake_ensure(control_root: Path, *, shape: str, host=None, feed=None, progress=None) -> Path:
        ensured.append(shape)
        return strata_install.resolve_component_binary(
            control_root, f"component:strata-{shape.replace('_', '-')}"
        )

    monkeypatch.setattr(strata_prepare, "ensure_shape_engine", fake_ensure)

    # Minimal fake setup.py that outputs a v0.2.28 Qwen4 component config
    fake_setup = r"""
import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
for f in ("--family", "--model", "--gguf-dir", "--data-dir", "--context", "--gpu", "--gpus",
          "--layer-split", "--vision", "--experimental-speed-projection"):
    ap.add_argument(f)
for f in ("--no-browser", "--no-start", "--yes"):
    ap.add_argument(f, action="store_true")
a = ap.parse_args()
data, gguf = Path(a.data_dir), Path(a.gguf_dir)
tag = f"{a.family}-{a.model}".lower()
pack = data / "packs" / tag
(pack / "tokenizer").mkdir(parents=True, exist_ok=True)
for name in ("vocab.json", "merges.txt", "token_type.json"):
    (pack / "tokenizer" / name).write_text("{}")
trunk = data / "packs" / tag / "trunk40.gguf"
trunk.write_bytes(b"GGUF")
shards = sorted(gguf.glob("*-of-*.gguf"))
cfg = {
    "exe": "component:strata-q4-lite",
    "arch": "qwen4exp_q4_lite",
    "shape_title": "Qwen4-35B-A3B",
    "args": [
        "--pack", str(pack),
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(shards[-1]),
        "--max-context", str(a.context or 32768),
        "--kv", "int8",
    ],
    "tokenizer": str(pack / "tokenizer"),
    "gpu": int(a.gpu or 0),
}
(ROOT / f"strata-{tag}.json").write_text(json.dumps(cfg))
"""
    (root / "setup.py").write_text(fake_setup, encoding="utf-8")

    folder = tmp_path / "models"
    repo = folder / "unsloth" / "Qwen4-35B-A3B-GGUF" / "UD-Q4_K_XL"
    repo.mkdir(parents=True)
    first = repo / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    second = repo / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    first.write_bytes(b"GGUF shard 1")
    second.write_bytes(b"GGUF shard 2")

    work = tmp_path / "work"
    recipe = strata_prepare.plan(
        root=root,
        gguf=first,
        folder=folder,
        work=work,
        source_path="/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/" + first.name,
        context=32768,
        ram_bytes=64 * 2**30,
    )
    result = recipe.run(Progress())
    assert ensured == ["q4_lite"]
    adopted = json.loads(result.entry.read_text(encoding="utf-8"))
    assert adopted["exe"] == "component:strata-q4-lite"
    assert adopted["arch"] == "qwen4exp_q4_lite"
    assert "--native-dense-gguf" in adopted["args"]
