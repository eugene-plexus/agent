"""Refresh the Strata release feed snapshot the agent ships.

    python scripts/strata-feed.py v0.2.28

Reads upstream's `strata-feed.json` and `strata-feed-linux-aarch64.json`
from that GitHub release, resolves relative package URLs against the
release's download base, merges the package lists across all supported
platforms, and writes `src/eugene_plexus_agent/engines/strata_feed.json`.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from eugene_plexus_agent._http import egress_ssl_context

RELEASE_BASE = "https://github.com/Niko1221/Strata/releases/download/{tag}"
SHIPPED_FILE = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "eugene_plexus_agent"
    / "engines"
    / "strata_feed.json"
)


def _fetch_json(url: str) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": "eugene-plexus-agent"})
    with urllib.request.urlopen(request, timeout=30.0, context=egress_ssl_context()) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"expected JSON object from {url}")
    return data


def _resolve_url(url: str, base: str) -> str:
    if url.startswith(("https://", "http://")):
        return url
    return f"{base}/{url.lstrip('/')}"


def _normalize_packages(packages: object, base: str) -> list[dict[str, object]]:
    if not isinstance(packages, list):
        return []
    out: list[dict[str, object]] = []
    for raw in packages:
        if not isinstance(raw, dict):
            continue
        pkg = dict(raw)
        url = pkg.get("url")
        if isinstance(url, str) and url:
            pkg["url"] = _resolve_url(url, base)
        out.append(pkg)
    return out


def _merge_packages(
    primary: list[dict[str, object]], extra: list[dict[str, object]]
) -> list[dict[str, object]]:
    seen: set[tuple[object, ...]] = set()
    merged: list[dict[str, object]] = []
    for pkg in (*primary, *extra):
        key = (
            pkg.get("shape"),
            pkg.get("platform"),
            pkg.get("backend"),
            pkg.get("variant"),
            pkg.get("version"),
            pkg.get("url"),
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(pkg)
    return merged


def main(tag: str) -> None:
    if not tag.startswith("v"):
        raise SystemExit(f"expected a Strata release tag like 'v0.2.28', got {tag!r}")
    base = RELEASE_BASE.format(tag=tag)
    main_feed = _fetch_json(f"{base}/strata-feed.json")
    aarch64_feed = _fetch_json(f"{base}/strata-feed-linux-aarch64.json")

    def section(feed: dict[str, object], name: str) -> list[dict[str, object]]:
        obj = feed.get(name)
        return _normalize_packages(obj.get("packages") if isinstance(obj, dict) else [], base)

    control_obj = main_feed.get("control")
    control_version = control_obj.get("version") if isinstance(control_obj, dict) else None
    snapshot = {
        "release": tag,
        "schema_version": main_feed.get("schema_version", 1),
        "sequence": main_feed.get("sequence"),
        "generated_at": main_feed.get("generated_at"),
        "channel": main_feed.get("channel", "stable"),
        "control": {
            "version": control_version,
            "packages": _merge_packages(
                section(main_feed, "control"), section(aarch64_feed, "control")
            ),
        },
        "engine": {
            "packages": _merge_packages(
                section(main_feed, "engine"), section(aarch64_feed, "engine")
            ),
        },
        "shape_engines": {
            "packages": _merge_packages(
                section(main_feed, "shape_engines"), section(aarch64_feed, "shape_engines")
            ),
        },
        "dsv41": {
            "packages": _merge_packages(
                section(main_feed, "dsv41"), section(aarch64_feed, "dsv41")
            ),
        },
    }
    SHIPPED_FILE.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{tag}: control={len(snapshot['control']['packages'])} "
        f"engine={len(snapshot['engine']['packages'])} "
        f"shape_engines={len(snapshot['shape_engines']['packages'])} "
        f"dsv41={len(snapshot['dsv41']['packages'])} -> {SHIPPED_FILE}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
