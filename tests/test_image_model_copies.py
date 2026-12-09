"""Row 67a-2: a node's copy of an image model carries its parts and LoRAs.

An image model's parts (VAE, text encoders) and its LoRAs are declared as
files beside the model (`RuntimeSpec.slots`, `loras`). A part downloaded on
its own often sits in another folder of the Library (a VAE kept once for
every model of its family). The copy keeps each at its own name in its
Library folder, which is where the launch opens it, so a node with a copy
reads none of the model over the network.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eugene_plexus_agent import model_copies as mc
from eugene_plexus_agent._generated.models import EngineKind, LoraStackEntry, RuntimeSpec
from eugene_plexus_agent.engines.sd_cpp import SdCppAdapter
from eugene_plexus_agent.model_paths import PathRule

MODEL = "/models/image/q/Z-GGUF/z-Q4_0.gguf"
#: In another Library folder: a VAE kept once for every model of its family.
VAE = "/parts/vae/ae.safetensors"
ENCODER = "/models/image/q/Z-GGUF/Qwen3-4B-Q4_K_M.gguf"
LORA = "/models/loras/style.safetensors"


def _library(tmp_path: Path) -> list[PathRule]:
    """Two Library folders, `/models` and `/parts`, each mounted here."""
    rules = []
    for folder in ("models", "parts"):
        mount = tmp_path / "mount" / folder
        mount.mkdir(parents=True)
        rules.append(PathRule(source=f"/{folder}", target=str(mount)))
    for declared, size in ((MODEL, 4096), (VAE, 1024), (ENCODER, 2048), (LORA, 512)):
        folder, _, rest = declared[1:].partition("/")
        local = tmp_path / "mount" / folder / rest
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(bytes([len(rest) % 251]) * size)
    return rules


def _spec() -> RuntimeSpec:
    return RuntimeSpec(
        name="z",
        engine=EngineKind.sd_cpp,
        modelPath=MODEL,
        slots={"vae": VAE, "llm": ENCODER},
        loras=[LoraStackEntry(path=LORA, weight=0.8)],
    )


def test_the_copy_carries_the_parts_and_loras_at_their_library_names(tmp_path: Path) -> None:
    rules = _library(tmp_path)
    settings = mc.CopySettings(True, str(tmp_path / "copies"), 0)
    companions = SdCppAdapter().companion_files(_spec())
    assert set(companions) == {VAE, ENCODER, LORA}

    plan = mc.plan_for(MODEL, rules, settings, companions=companions)
    assert plan is not None, "a part in another Library folder must not cancel the copy"
    copies = tmp_path / "copies"
    assert {Path(m.destination) for m in plan.files} == {
        copies / "image" / "q" / "Z-GGUF" / "z-Q4_0.gguf",
        copies / "vae" / "ae.safetensors",
        copies / "image" / "q" / "Z-GGUF" / "Qwen3-4B-Q4_K_M.gguf",
        copies / "loras" / "style.safetensors",
    }

    mc.copy_file(plan, settings, mc.CopyState(plan.destination, mc.total_size(plan)))
    assert mc.copy_is_current(plan)
    # The launch opens each part through its own resolution: the copy.
    for declared in (MODEL, VAE, ENCODER, LORA):
        local = mc.resolve_local_path(declared, rules, settings)
        assert local.source == "copy", (declared, local)
        assert Path(local.path).is_relative_to(copies)


def test_a_part_with_no_name_in_the_copy_is_opened_where_it_is(tmp_path: Path) -> None:
    """A part outside every Library folder is left out, and the model's own
    copy still goes ahead."""
    rules = _library(tmp_path)
    settings = mc.CopySettings(True, str(tmp_path / "copies"), 0)
    # It is there (`/models` is mounted two folders below), but its name
    # climbs out of the copy folder.
    (tmp_path / "escape.safetensors").write_bytes(b"v" * 64)
    escaping = "/models/../../escape.safetensors"
    plan = mc.plan_for(MODEL, rules, settings, companions=[VAE, escaping])
    assert plan is not None
    destinations = [Path(m.destination) for m in plan.files]
    assert all(d.is_relative_to(tmp_path / "copies") for d in destinations)
    assert len(destinations) == 2  # the model and the VAE


def test_two_runtimes_of_one_model_keep_every_part(tmp_path: Path) -> None:
    rules = _library(tmp_path)
    settings = mc.CopySettings(True, str(tmp_path / "copies"), 0)
    both = mc.wanted([MODEL, (MODEL, (VAE, LORA))], rules, settings)
    assert [len(p.files) for p in both.values()] == [3]


@pytest.mark.parametrize("missing", [VAE, LORA])
def test_a_part_not_there_is_left_out(tmp_path: Path, missing: str) -> None:
    rules = _library(tmp_path)
    folder, _, rest = missing[1:].partition("/")
    (tmp_path / "mount" / folder / rest).unlink()
    settings = mc.CopySettings(True, str(tmp_path / "copies"), 0)
    plan = mc.plan_for(MODEL, rules, settings, companions=[VAE, LORA])
    assert plan is not None
    assert len(plan.files) == 2
