"""Row 67a-2: the recipes a stable-diffusion.cpp build declares, read live.

The recipes are upstream's (`examples/server/recipes/*.json`), read from the
installed build's source at its tag and kept by tag; Eugene ships no copy.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from eugene_plexus_agent.engines import sd_cpp_recipes
from eugene_plexus_agent.engines.base import DiscoveredBinary, Origin
from eugene_plexus_agent.engines.sd_cpp import SdCppAdapter

TAG = "master-1206-baf0da0"

#: Upstream's flux1-dev.json at master-1206-baf0da0, trimmed: the shape the
#: parser reads, as a test fixture (Eugene reads the real ones from GitHub).
FLUX = {
    "schema_version": 1,
    "id": "flux1-dev",
    "name": "FLUX.1 dev",
    "description": "Select the transformer with matching CLIP-L, T5XXL and FLUX.1 VAE.",
    "model_url": "https://huggingface.co/black-forest-labs/FLUX.1-dev",
    "slots": [
        {"id": "diffusion_model", "required": True},
        {"id": "clip_l", "required": True},
        {"id": "t5xxl", "required": True},
        {"id": "vae", "required": False},
        {"id": "tae", "required": False, "label": "TAEF1"},
    ],
    "required_any": [["vae", "tae"]],
    "defaults": {"steps": 20, "cfg_scale": 1},
    "features": ["clip_skip"],
}
VIDEO = {
    "id": "hunyuan-video-15-t2v",
    "name": "HunyuanVideo 1.5 T2V",
    "size_multiple": 16,
    "model_url": "https://example.com/not-a-hub",
    "slots": [{"id": "diffusion_model", "required": True}, {"id": "llm", "label": "Qwen"}],
    "video_constraints": {"frame_step": 4},
}


@pytest.mark.parametrize(
    ("version", "tag"),
    [(TAG, TAG), (" master-7-abc123 ", "master-7-abc123"), ("b123", None), (None, None)],
)
def test_a_build_is_named_by_its_release_tag(version: str | None, tag: str | None) -> None:
    assert sd_cpp_recipes.build_tag(version) == tag


def test_a_recipe_is_read_as_upstream_wrote_it() -> None:
    recipe = sd_cpp_recipes.parse(FLUX, build=TAG)
    assert recipe is not None
    assert recipe.id == "flux1-dev" and recipe.name == "FLUX.1 dev"
    assert recipe.repoId == "black-forest-labs/FLUX.1-dev"
    assert [(s.id, s.required, s.label) for s in recipe.slots] == [
        ("diffusion_model", True, None),
        ("clip_l", True, None),
        ("t5xxl", True, None),
        ("vae", False, None),
        ("tae", False, "TAEF1"),
    ]
    assert recipe.requiredAny == [["vae", "tae"]]
    assert recipe.defaults == {"steps": 20, "cfg_scale": 1}
    assert recipe.build == TAG
    video = sd_cpp_recipes.parse(VIDEO)
    assert video is not None and video.repoId is None and video.sizeMultiple == 16
    assert sd_cpp_recipes.parse({"id": "x"}) is None
    assert sd_cpp_recipes.parse(["not", "a", "recipe"]) is None


def test_the_folder_is_listed_once_and_each_recipe_read_at_the_tag() -> None:
    asked: list[str] = []
    listing = [
        {"name": "flux1-dev.json", "type": "file"},
        {"name": "README.md", "type": "file"},
        {"name": "../evil.json", "type": "file"},
        {"name": "sub", "type": "dir"},
    ]

    def get(url: str) -> bytes:
        asked.append(url)
        if "api.github.com" in url:
            return json.dumps(listing).encode()
        return json.dumps(FLUX).encode()

    raws = sd_cpp_recipes.fetch_recipes(TAG, get=get)
    assert raws == [FLUX]
    assert asked == [
        f"https://api.github.com/repos/leejet/stable-diffusion.cpp/contents/"
        f"examples/server/recipes?ref={TAG}",
        f"https://raw.githubusercontent.com/leejet/stable-diffusion.cpp/{TAG}/"
        "examples/server/recipes/flux1-dev.json",
    ]


def test_a_builds_recipes_are_read_once_and_kept(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(tag: str) -> list[dict[str, object]]:
        calls.append(tag)
        return [FLUX, VIDEO]

    kept = sd_cpp_recipes.InstalledRecipes(tmp_path, fetch=fetch, background=False)
    first = kept.get(TAG)
    assert first is not None and [r.id for r in first] == ["flux1-dev", "hunyuan-video-15-t2v"]
    again = sd_cpp_recipes.InstalledRecipes(tmp_path, fetch=fetch, background=False)
    assert again.get(TAG) == first
    assert calls == [TAG]


def test_a_failed_read_keeps_nothing_and_is_not_retried_at_once(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(tag: str) -> list[dict[str, object]]:
        calls.append(tag)
        raise OSError("offline")

    kept = sd_cpp_recipes.InstalledRecipes(tmp_path, fetch=fetch, background=False)
    assert kept.get(TAG) is None
    assert kept.get(TAG) is None
    assert calls == [TAG]
    assert not kept.path(TAG).exists()


def test_get_never_waits_on_the_network(tmp_path: Path) -> None:
    def slow(tag: str) -> list[dict[str, object]]:
        time.sleep(0.5)
        return [FLUX]

    kept = sd_cpp_recipes.InstalledRecipes(tmp_path, fetch=slow)
    started = time.perf_counter()
    assert kept.get(TAG) is None
    assert time.perf_counter() - started < 0.2


def _found(version: str | None) -> DiscoveredBinary:
    return DiscoveredBinary(path=Path("sd-server"), origin=Origin.managed, version=version)


def test_no_build_and_a_build_with_no_tag_have_no_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path))
    adapter = SdCppAdapter()
    assert adapter.recipes_for(None) == []
    assert adapter.recipes_for(_found("local-build")) == []


def test_the_engine_list_carries_the_installed_builds_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wiring: `/v1/engines` asks the adapter about the build it found."""
    from eugene_plexus_agent.runtimes import describe_engines

    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    build = tmp_path / "sd_cpp" / TAG
    build.mkdir(parents=True)
    (build / "sd-server").write_bytes(b"")
    (build / "install.json").write_text(
        json.dumps({"version": TAG, "variant": "cpu", "binary": "sd-server"})
    )
    kept = tmp_path / "sd_cpp" / "recipes"
    kept.mkdir()
    (kept / f"{TAG}.json").write_text(json.dumps({"tag": TAG, "recipes": [FLUX]}))
    (sd,) = [e for e in describe_engines() if e.engine.value == "sd_cpp"]
    assert sd.available and sd.version == TAG
    assert [(r.id, r.repoId, r.build) for r in sd.recipes or []] == [
        ("flux1-dev", "black-forest-labs/FLUX.1-dev", TAG)
    ]
    wire = sd.model_dump(mode="json", exclude_none=True)
    assert wire["recipes"][0]["requiredAny"] == [["vae", "tae"]]
