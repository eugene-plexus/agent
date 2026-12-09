"""The model recipes a stable-diffusion.cpp build declares (row 67a-2).

sd-server ships one JSON recipe a model family in its own source
(`examples/server/recipes/*.json`): the slots the family loads (`vae`,
`llm`, `t5xxl`, ...), which are required, the engine's words for each, and
the publisher's model page (`model_url`). The Library uses them to name an
image model's missing parts before a download, and links a hub repo to one
by the repo's `base_model`.

They are upstream data, read live: from the installed build's source at its
tag on GitHub, the first time `/v1/engines` sees the build, in the
background, and kept beside the engine's builds by tag, as llama.cpp's
architecture list is (`llama_architectures`). Eugene ships no copy: with no
build installed, or until its recipes are read, there are none, and the
Library's other ways to find a part still work.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .._generated.models import EngineRecipe, EngineRecipeSlot
from .._http import egress_ssl_context
from .acquisition import github_api_headers

log = logging.getLogger(__name__)

SD_CPP_REPO = "leejet/stable-diffusion.cpp"
RECIPES_DIR = "examples/server/recipes"
LIST_URL = "https://api.github.com/repos/{repo}/contents/{path}?ref={tag}"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{tag}/{path}"
FETCH_TIMEOUT_SECONDS = 15.0
#: After a failed read, how long before the same tag is tried again.
RETRY_SECONDS = 3600.0
FETCH_WORKERS = 8
#: A build tag as sd.cpp names its releases and prints with `--version`.
TAG_RE = re.compile(r"^master-\d+-[0-9a-f]+$")
_HUB_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+\.json$")


def build_tag(version: str | None) -> str | None:
    """`master-1206-baf0da0` as `--version` prints it and the release is
    tagged; None for anything else (a local build, an unknown version)."""
    value = (version or "").strip()
    return value if TAG_RE.match(value) else None


def repo_id(model_url: Any) -> str | None:
    """The hub repo a recipe's `model_url` names, when it names one."""
    if not isinstance(model_url, str):
        return None
    parsed = urlparse(model_url.strip())
    if parsed.hostname not in _HUB_HOSTS:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2 or parts[0] in ("datasets", "spaces"):
        return None
    return f"{parts[0]}/{parts[1]}"


def parse(raw: Any, *, build: str | None = None) -> EngineRecipe | None:
    """One recipe file as `EngineRecipe`, or None when it is not one (no id,
    no slots). Unknown fields are left out, never guessed at."""
    if not isinstance(raw, dict):
        return None
    recipe_id = raw.get("id")
    slots_raw = raw.get("slots")
    if not isinstance(recipe_id, str) or not recipe_id or not isinstance(slots_raw, list):
        return None
    slots = [
        EngineRecipeSlot(
            id=entry["id"],
            required=bool(entry.get("required", False)),
            label=entry["label"] if isinstance(entry.get("label"), str) else None,
        )
        for entry in slots_raw
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
    ]
    if not slots:
        return None
    groups = raw.get("required_any")
    required_any = (
        [[s for s in g if isinstance(s, str)] for g in groups if isinstance(g, list)]
        if isinstance(groups, list)
        else None
    )
    features = raw.get("features")
    size = raw.get("size_multiple")
    defaults = raw.get("defaults")
    name = raw.get("name")
    description = raw.get("description")
    model_url = raw.get("model_url")
    return EngineRecipe(
        id=recipe_id,
        name=name if isinstance(name, str) and name else recipe_id,
        description=description if isinstance(description, str) else None,
        modelUrl=model_url if isinstance(model_url, str) else None,
        repoId=repo_id(model_url),
        slots=slots,
        requiredAny=required_any or None,
        features=[f for f in features if isinstance(f, str)]
        if isinstance(features, list)
        else None,
        sizeMultiple=size if isinstance(size, int) and size >= 1 else None,
        defaults=defaults if isinstance(defaults, dict) else None,
        build=build,
    )


def _get(url: str) -> bytes:
    # Egress: upstream's own source on GitHub, with the user's proxy and the
    # shared SSL context, as the release list is read.
    request = urllib.request.Request(url, headers=github_api_headers(url))
    with urllib.request.urlopen(
        request, timeout=FETCH_TIMEOUT_SECONDS, context=egress_ssl_context()
    ) as response:
        return bytes(response.read())


def fetch_recipes(tag: str, *, get: Callable[[str], bytes] = _get) -> list[dict[str, Any]]:
    """Every recipe file in the build's source at `tag`, as parsed JSON:
    one listing of the folder, then each `.json` file from GitHub's raw
    host. A file that is not JSON fails the whole read, so a half-read set
    is never kept."""
    listing = json.loads(get(LIST_URL.format(repo=SD_CPP_REPO, path=RECIPES_DIR, tag=tag)))
    if not isinstance(listing, list):
        raise ValueError(f"{RECIPES_DIR} at {tag} is not a folder")
    names = sorted(
        str(entry["name"])
        for entry in listing
        if isinstance(entry, dict)
        and entry.get("type") == "file"
        and isinstance(entry.get("name"), str)
        and _SAFE_NAME.match(entry["name"])
    )

    def one(name: str) -> dict[str, Any]:
        url = RAW_URL.format(repo=SD_CPP_REPO, tag=tag, path=f"{RECIPES_DIR}/{name}")
        data = json.loads(get(url))
        if not isinstance(data, dict):
            raise ValueError(f"{name} at {tag} is not a recipe")
        return data

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        return list(pool.map(one, names))


class InstalledRecipes:
    """Each build's recipes, by tag, kept on disk under `directory`.

    `get` never waits on the network: recipes not kept yet are read in a
    background thread, one tag at a time, and `get` answers None until they
    land, so `/v1/engines` stays as fast as it was.
    """

    def __init__(
        self,
        directory: Path,
        *,
        fetch: Callable[[str], list[dict[str, Any]]] | None = None,
        background: bool = True,
    ) -> None:
        self._dir = directory
        # Looked up when called, so a test can stand in for GitHub.
        self._fetch = fetch or (lambda tag: fetch_recipes(tag))
        self._background = background
        self._lock = threading.Lock()
        self._busy: set[str] = set()
        self._failed: dict[str, float] = {}

    def path(self, tag: str) -> Path:
        return self._dir / f"{tag}.json"

    def get(self, tag: str) -> list[EngineRecipe] | None:
        kept = self._read(tag)
        if kept is not None:
            return kept
        with self._lock:
            failed = self._failed.get(tag)
            if tag in self._busy or (
                failed is not None and time.perf_counter() - failed < RETRY_SECONDS
            ):
                return None
            self._busy.add(tag)
        if self._background:
            threading.Thread(target=self._learn, args=(tag,), daemon=True).start()
            return None
        self._learn(tag)
        return self._read(tag)

    def _read(self, tag: str) -> list[EngineRecipe] | None:
        try:
            data = json.loads(self.path(tag).read_text(encoding="utf-8"))
            raws = data["recipes"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not isinstance(raws, list):
            return None
        out = [r for r in (parse(raw, build=tag) for raw in raws) if r is not None]
        return out or None

    def _learn(self, tag: str) -> None:
        try:
            raws = self._fetch(tag)
            if not any(parse(raw) is not None for raw in raws):
                raise ValueError(f"no recipe in {RECIPES_DIR} at {tag}")
            self._dir.mkdir(parents=True, exist_ok=True)
            partial = self.path(tag).with_suffix(".partial")
            partial.write_text(
                json.dumps({"tag": tag, "recipes": raws}, indent=1),
                encoding="utf-8",
                newline="\n",
            )
            partial.replace(self.path(tag))
            log.info("stable-diffusion.cpp %s declares %d recipes", tag, len(raws))
        except (OSError, ValueError, urllib.error.URLError) as exc:
            log.warning("could not read stable-diffusion.cpp %s's recipes: %s", tag, exc)
            with self._lock:
                self._failed[tag] = time.perf_counter()
        finally:
            with self._lock:
                self._busy.discard(tag)
