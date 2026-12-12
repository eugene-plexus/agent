"""Admission: refuse with the arithmetic, never queue, never on `unknown`.

Pure function tests over a shaped device snapshot. The library is a
fake here; the route-level wiring (detector injection, the 422, `force`)
is in test_runtimes.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import eugene_plexus_agent.admission as admission_module
from eugene_plexus_agent._generated.models import (
    AdmissionBasis,
    AdmissionDecision,
    AdmissionFit,
    EngineKind,
    RuntimeSpec,
    RuntimeStatus,
)
from eugene_plexus_agent.admission import (
    DRAFT_CONTEXT_BYTES,
    REPEATED_TEXT_BYTES,
    LibraryFit,
    RunningRuntime,
    check_admission,
    decide,
    local_verdict,
    pinned_indices,
    target_devices,
    wants_full_offload,
)

from .conftest import fake_devices

GIB = 1024**3


def _spec(path: str, **overrides: object) -> RuntimeSpec:
    body: dict[str, object] = {"name": "m", "engine": "llama_cpp", "modelPath": path}
    body.update(overrides)
    return RuntimeSpec.model_validate(body)


_SIZES: dict[str, int] = {}


@pytest.fixture(autouse=True)
def _fake_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Describe a 200 GiB file without creating one — Windows zero-fills
    a truncate, and the first run of this suite took four minutes."""
    monkeypatch.setattr(admission_module, "model_size_bytes", lambda p: _SIZES.get(p))
    # And that it is there at all (M11): a described file exists.
    monkeypatch.setattr(admission_module, "path_exists", lambda p: True)


def _model(tmp_path: Path, size: int) -> str:
    path = str(tmp_path / f"model-{size}.gguf")
    _SIZES[path] = size
    return path


class _FakeLibrary:
    def __init__(self, answer: LibraryFit | None) -> None:
        self.answer = answer
        self.calls: list[dict[str, object]] = []

    async def fit(self, model_path: str, **kwargs: object) -> LibraryFit | None:
        self.calls.append({"model_path": model_path, **kwargs})
        return self.answer


# --- pure helpers -----------------------------------------------------------


def test_pinned_indices_parse_the_integer_form_only() -> None:
    assert pinned_indices({"CUDA_VISIBLE_DEVICES": "1"}) == {1}
    assert pinned_indices({"CUDA_VISIBLE_DEVICES": "0,1"}) == {0, 1}
    assert pinned_indices({"HIP_VISIBLE_DEVICES": "2"}) == {2}
    # A UUID selector is legitimate for the engine and opaque to us.
    assert pinned_indices({"CUDA_VISIBLE_DEVICES": "GPU-0a949cc5"}) is None
    assert pinned_indices({}) is None
    assert pinned_indices(None) is None


def test_target_devices_follow_the_pin_and_fall_back_to_all() -> None:
    snapshot = fake_devices(count=2)
    assert [d.index for d in target_devices(_spec("/m"), snapshot)] == [0, 1]
    pinned = target_devices(_spec("/m", env={"CUDA_VISIBLE_DEVICES": "1"}), snapshot)
    assert [d.index for d in pinned] == [1]
    # A pin to a card this host lacks measures against everything.
    missing = target_devices(_spec("/m", env={"CUDA_VISIBLE_DEVICES": "7"}), snapshot)
    assert [d.index for d in missing] == [0, 1]


def test_a_host_with_no_accelerator_targets_the_cpu() -> None:
    snapshot = fake_devices(count=0)
    [cpu] = target_devices(_spec("/m"), snapshot)
    assert cpu.kind.value == "cpu"


def test_full_offload_is_the_default_and_partial_is_a_choice() -> None:
    assert wants_full_offload(_spec("/m")) is True
    assert wants_full_offload(_spec("/m", flags={"gpuLayers": 999})) is True
    # llama.cpp's idiom for everything, and what every profile writes.
    assert wants_full_offload(_spec("/m", flags={"gpuLayers": 99})) is True
    assert wants_full_offload(_spec("/m", flags={"gpuLayers": -1})) is True
    assert wants_full_offload(_spec("/m", flags={"gpuLayers": 98})) is False
    assert wants_full_offload(_spec("/m", flags={"gpuLayers": 20})) is False
    # vLLM has no partial offload.
    assert wants_full_offload(_spec("/m", engine="vllm", flags={"gpuLayers": 20})) is True


def test_local_verdict_covers_the_four_words() -> None:
    assert local_verdict(10, free=20, total=30, ram_available=100) is AdmissionFit.fits
    assert local_verdict(25, free=20, total=30, ram_available=100) is AdmissionFit.tight
    assert local_verdict(50, free=20, total=30, ram_available=100) is AdmissionFit.split
    assert local_verdict(500, free=20, total=30, ram_available=100) is AdmissionFit.no
    assert local_verdict(10, free=None, total=30, ram_available=100) is AdmissionFit.unknown


def test_the_decision_table() -> None:
    admit, refuse = AdmissionDecision.admit, AdmissionDecision.refuse
    assert decide(AdmissionFit.fits, full_offload=True) is admit
    assert decide(AdmissionFit.fits, full_offload=False) is admit
    assert decide(AdmissionFit.tight, full_offload=True) is refuse
    assert decide(AdmissionFit.tight, full_offload=False) is admit
    assert decide(AdmissionFit.split, full_offload=True) is refuse
    assert decide(AdmissionFit.split, full_offload=False) is admit
    assert decide(AdmissionFit.no, full_offload=True) is refuse
    assert decide(AdmissionFit.no, full_offload=False) is refuse
    assert decide(AdmissionFit.unknown, full_offload=True) is admit


# --- the decision, end to end ------------------------------------------------


@pytest.mark.anyio
async def test_a_small_model_is_admitted_by_file_size(tmp_path: Path) -> None:
    result = await check_admission(
        _spec(_model(tmp_path, 2 * GIB)),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    assert result.decision is AdmissionDecision.admit
    assert result.fit is AdmissionFit.fits
    assert result.basis is AdmissionBasis.file_size
    # Weights, an estimated KV cache at the context the fallback assumes
    # when the spec names none, and the overhead allowance. It was a flat
    # `size * 1.1` until 2026-09-19, which made the number the same at 4k
    # and at 128k (R3.2, review §6.2 #19) -- this assertion was one of
    # the two locking that in. Plus what reusing repeated text holds, which
    # every llama.cpp launch does unless its profile turns it off (SD1, S3).
    assert result.requiredBytes == int(2 * GIB * 1.15) + GIB + REPEATED_TEXT_BYTES
    assert result.freeBytes == 24 * GIB
    assert result.device is not None and result.device.index == 0
    assert result.reason.startswith("admit:")


@pytest.mark.anyio
async def test_a_model_larger_than_free_memory_is_refused_with_the_numbers(
    tmp_path: Path,
) -> None:
    result = await check_admission(
        _spec(_model(tmp_path, 30 * GIB)),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    assert result.decision is AdmissionDecision.refuse
    assert result.fit is AdmissionFit.split
    # 30 GiB of weights, its estimated cache at the assumed context, and
    # the overhead allowance. Was "33.0 GiB" while the allowance was a
    # flat tenth whatever context was asked for. Then 35.5 GiB, before
    # reusing repeated text was counted (SD1).
    assert "35.8 GiB" in result.reason
    assert "24.0 GiB free of 32.0 GiB" in result.reason
    assert "?force=true" in result.reason


@pytest.mark.anyio
async def test_partial_offload_turns_split_into_an_admit(tmp_path: Path) -> None:
    result = await check_admission(
        _spec(_model(tmp_path, 30 * GIB), flags={"gpuLayers": 20}),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    assert result.decision is AdmissionDecision.admit
    assert result.fit is AdmissionFit.split
    assert "partial offload" in result.reason


@pytest.mark.anyio
async def test_no_is_refused_even_with_partial_offload(tmp_path: Path) -> None:
    result = await check_admission(
        _spec(_model(tmp_path, 200 * GIB), flags={"gpuLayers": 1}),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    assert result.decision is AdmissionDecision.refuse
    assert result.fit is AdmissionFit.no


@pytest.mark.anyio
async def test_the_library_answer_wins_and_is_labelled_metadata(tmp_path: Path) -> None:
    library = _FakeLibrary(
        LibraryFit(required_bytes=27 * GIB, verdict="split", context_length=131072)
    )
    result = await check_admission(
        _spec(_model(tmp_path, 2 * GIB), flags={"contextSize": 131072}),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    assert result.basis is AdmissionBasis.metadata
    assert result.requiredBytes == 27 * GIB + REPEATED_TEXT_BYTES
    assert result.contextLength == 131072
    assert result.decision is AdmissionDecision.refuse
    # The budget the agent measured is what the library scored against,
    # less what reusing repeated text holds beside the model (SD1).
    assert library.calls[0]["vram_bytes"] == 24 * GIB - REPEATED_TEXT_BYTES
    assert library.calls[0]["context_length"] == 131072


@pytest.mark.anyio
async def test_a_library_that_does_not_know_the_model_falls_back_to_file_size(
    tmp_path: Path,
) -> None:
    result = await check_admission(
        _spec(_model(tmp_path, 2 * GIB)),
        snapshot=fake_devices(),
        library=_FakeLibrary(None),
        running=[],
    )
    assert result.basis is AdmissionBasis.file_size
    assert result.decision is AdmissionDecision.admit


@pytest.mark.anyio
async def test_an_unsizable_model_is_admitted_on_faith_with_a_warning() -> None:
    result = await check_admission(
        _spec("/nowhere/model.gguf"),
        snapshot=fake_devices(),
        library=None,
        running=[],
    )
    assert result.decision is AdmissionDecision.admit
    assert result.fit is AdmissionFit.unknown
    assert result.warning is not None and "could not be sized" in result.warning
    assert result.reason.startswith("admit on faith")


@pytest.mark.anyio
async def test_no_device_at_all_never_refuses() -> None:
    snapshot = fake_devices(count=0)
    empty = snapshot.__class__(
        devices=(),
        warnings=("no vendor tool found",),
        ram_total_bytes=None,
        ram_available_bytes=None,
        detected_at=snapshot.detected_at,
    )
    result = await check_admission(_spec("/m"), snapshot=empty, library=None, running=[])
    assert result.decision is AdmissionDecision.admit
    assert result.fit is AdmissionFit.unknown
    assert result.warning is not None


@pytest.mark.anyio
async def test_blockers_name_what_holds_the_device_evictable_first(tmp_path: Path) -> None:
    others = [
        RunningRuntime(spec=_spec("/a", name="resident"), status=RuntimeStatus.ready),
        RunningRuntime(
            spec=_spec("/b", name="sleepy", idleUnloadSeconds=600), status=RuntimeStatus.ready
        ),
        RunningRuntime(spec=_spec("/c", name="stopped"), status=RuntimeStatus.stopped),
        RunningRuntime(
            spec=_spec("/d", name="other-card", env={"CUDA_VISIBLE_DEVICES": "1"}),
            status=RuntimeStatus.ready,
        ),
    ]
    result = await check_admission(
        _spec(_model(tmp_path, 30 * GIB), env={"CUDA_VISIBLE_DEVICES": "0"}),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB, count=2),
        library=None,
        running=others,
    )
    names = [b.name for b in result.blockers]
    # Evictable first, then the rest; the stopped one and the other card
    # do not hold this device.
    assert names == ["sleepy", "resident"]
    assert result.blockers[0].evictable is True
    assert result.blockers[0].idleUnloadSeconds == 600
    assert result.blockers[1].evictable is False
    assert "sleepy (ready, evictable)" in result.reason
    assert "Stop one of them" in result.reason


def _uneven_pair() -> object:
    snapshot = fake_devices(free=8 * GIB, total=32 * GIB, count=2)
    # Card 1 has more free memory than card 0.
    devices = list(snapshot.devices)
    devices[1] = devices[1].model_copy(update={"memoryFreeBytes": 20 * GIB})
    return snapshot.__class__(
        devices=tuple(devices),
        warnings=(),
        ram_total_bytes=snapshot.ram_total_bytes,
        ram_available_bytes=snapshot.ram_available_bytes,
        detected_at=snapshot.detected_at,
    )


@pytest.mark.anyio
async def test_a_launch_on_one_card_is_measured_against_the_one_with_room(
    tmp_path: Path,
) -> None:
    """**Amended 2026-09-27, not added to.** This test was
    `test_the_largest_free_card_is_the_one_measured` and drove a default
    llama.cpp launch on two cards. That launch spreads across BOTH, so
    "the largest card" was the wrong model of it, and the test is how that
    model came to read as intended. The rule it asserted still holds where
    one card is what the engine uses: `splitMode: none`."""
    result = await check_admission(
        _spec(_model(tmp_path, 10 * GIB), flags={"splitMode": "none"}),
        snapshot=_uneven_pair(),  # type: ignore[arg-type]
        library=None,
        running=[],
    )
    assert result.device is not None and result.device.index == 1
    assert result.devices is None
    assert result.decision is AdmissionDecision.admit


@pytest.mark.anyio
async def test_a_default_launch_on_two_cards_is_measured_against_both(tmp_path: Path) -> None:
    result = await check_admission(
        _spec(_model(tmp_path, 10 * GIB)),
        snapshot=_uneven_pair(),  # type: ignore[arg-type]
        library=None,
        running=[],
    )
    assert [d.index for d in result.devices or []] == [0, 1]
    assert result.freeBytes == 28 * GIB
    assert result.decision is AdmissionDecision.admit


@pytest.mark.anyio
async def test_vllm_is_always_full_offload(tmp_path: Path) -> None:
    result = await check_admission(
        _spec(_model(tmp_path, 30 * GIB), engine=EngineKind.vllm, flags={}),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    assert result.decision is AdmissionDecision.refuse


@pytest.mark.anyio
async def test_a_refusal_hands_back_the_context_that_would_fit(tmp_path: Path) -> None:
    """Found 2026-09-15 on the live install: Discover said `fits` at its
    8,192 guidance context, a default profile left contextSize to the
    engine, and admission refused the same file at the model's 262,144
    with "lower contextSize" and no number. The library computes the
    largest context that fits; the answer carries it and the reason
    names it."""
    library = _FakeLibrary(
        LibraryFit(
            required_bytes=41 * GIB,
            verdict="split",
            context_length=262144,
            max_context_length=90112,
        )
    )
    result = await check_admission(
        _spec(_model(tmp_path, 24 * GIB)),
        snapshot=fake_devices(free=30 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    assert result.decision is AdmissionDecision.refuse
    assert result.maxContextLength == 90112
    assert "fits up to 90112 context on this device" in result.reason
    assert "contextSize to 90112 or below" in result.reason
    assert "lower contextSize" not in result.reason


@pytest.mark.anyio
async def test_a_refusal_without_the_number_still_says_lower(tmp_path: Path) -> None:
    library = _FakeLibrary(LibraryFit(required_bytes=41 * GIB, verdict="no", context_length=262144))
    result = await check_admission(
        _spec(_model(tmp_path, 24 * GIB)),
        snapshot=fake_devices(free=30 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    assert result.maxContextLength is None
    assert "fits up to" not in result.reason
    assert "Lower contextSize" in result.reason


@pytest.mark.anyio
async def test_the_library_client_reads_max_context_off_the_fit_response() -> None:
    """`maxContextLength` sits beside `fit` on the library's answer, not
    inside it; a client reading only `fit` would report None forever."""
    import httpx

    from eugene_plexus_agent.admission import LibraryFitClient

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "id": "m1",
                            "path": "/models/q.gguf",
                            "sizeBytes": 24 * GIB,
                            "contextLength": 262144,
                            "fileCount": 1,
                        }
                    ]
                },
            )
        assert request.url.path == "/v1/models/m1/fit"
        assert request.url.params["contextLength"] == "262144"
        return httpx.Response(
            200,
            json={
                "fit": {"verdict": "split", "requiredBytes": 41 * GIB, "contextLength": 262144},
                "maxContextLength": 90112,
                "modelContextLength": 262144,
            },
        )

    client = LibraryFitClient("http://library", None, transport=httpx.MockTransport(handler))
    answer = await client.fit(
        "/models/q.gguf", context_length=None, vram_bytes=30 * GIB, ram_bytes=None
    )
    assert answer is not None
    assert answer.max_context_length == 90112
    assert answer.context_length == 262144


@pytest.mark.asyncio
async def test_run_work_sends_its_own_headers_beside_the_credential():
    """LS10: a preparation's file chunk names its type; the credential is
    still sent, and cannot be replaced by a caller's header."""
    import httpx

    from eugene_plexus_agent.admission import LibraryFitClient

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"receivedBytes": 3})

    client = LibraryFitClient("http://library", "tok", transport=httpx.MockTransport(handler))
    answer = await client.operation_request(
        "PUT",
        "/v1/run-operations/op/files",
        content=b"abc",
        headers={"content-type": "application/octet-stream", "Authorization": "Bearer other"},
    )
    assert answer == {"receivedBytes": 3}
    assert seen[0].headers["content-type"] == "application/octet-stream"
    assert seen[0].headers["authorization"] == "Bearer tok"
    assert seen[0].content == b"abc"


@pytest.mark.anyio
async def test_drafting_is_counted_as_measured(tmp_path: Path) -> None:
    """SD1, S4: the model's own head adds its draft context; a companion adds
    its weights too; neither is counted when speculation is set by hand."""
    model = _model(tmp_path, 2 * GIB)
    companion = str(tmp_path / "mtp-model.gguf")
    _SIZES[companion] = 3 * GIB // 2

    async def required(**spec: object) -> int:
        result = await check_admission(
            _spec(model, **spec),
            snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
            library=None,
            running=[],
        )
        return result.requiredBytes or 0

    base = await required(flags={"reuseRepeatedText": False})
    assert await required() == base + REPEATED_TEXT_BYTES
    assert await required(flags={"draftWith": "mtpHead"}) == (
        base + REPEATED_TEXT_BYTES + DRAFT_CONTEXT_BYTES
    )
    assert (
        await required(
            flags={
                "draftWith": "companion",
                "draftModelPath": companion,
                "reuseRepeatedText": False,
            }
        )
        == base + DRAFT_CONTEXT_BYTES + 3 * GIB // 2
    )
    assert (
        await required(flags={"draftWith": "mtpHead"}, extraArgs=["--spec-type", "ngram-simple"])
        == base
    )


@pytest.mark.anyio
async def test_a_profiles_adapters_add_their_file_size(tmp_path: Path) -> None:
    """Row 61 follow-up: llama.cpp loads every `--lora` in full, so a profile with
    two adapters needs their combined size more than the same profile with none,
    and the reason names them, so the person sees why the number moved."""
    model = _model(tmp_path, 2 * GIB)
    shakespeare = str(tmp_path / "shakespeare.gguf")
    pirate = str(tmp_path / "pirate.gguf")
    _SIZES[shakespeare] = GIB
    _SIZES[pirate] = GIB // 2

    async def ask(**spec: object):  # type: ignore[no-untyped-def]
        return await check_admission(
            _spec(model, flags={"reuseRepeatedText": False}, **spec),
            snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
            library=None,
            running=[],
        )

    without = await ask()
    with_two = await ask(
        adapters=[
            {"name": "shakespeare", "path": shakespeare},
            {"name": "pirate", "path": pirate},
        ]
    )
    assert (with_two.requiredBytes or 0) - (without.requiredBytes or 0) == GIB + GIB // 2
    assert "shakespeare" in with_two.reason and "pirate" in with_two.reason
    assert "1.5 GiB" in with_two.reason
    assert "Adapters add" not in without.reason


@pytest.mark.anyio
async def test_adapters_are_added_to_the_librarys_answer_and_taken_off_its_budget(
    tmp_path: Path,
) -> None:
    """The library's fit covers the model alone, as it does for drafting: the
    adapters come off the budget it is asked about and onto what is required."""
    model = _model(tmp_path, 2 * GIB)
    adapter = str(tmp_path / "style.gguf")
    _SIZES[adapter] = 3 * GIB
    library = _FakeLibrary(LibraryFit(required_bytes=10 * GIB, verdict="fits", context_length=4096))
    result = await check_admission(
        _spec(
            model,
            flags={"reuseRepeatedText": False},
            adapters=[{"name": "style", "path": adapter}],
        ),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    assert result.requiredBytes == 13 * GIB
    assert library.calls[0]["vram_bytes"] == 21 * GIB
    assert "style" in result.reason


@pytest.mark.anyio
async def test_a_vllm_share_that_the_adapters_overflow_is_refused(tmp_path: Path) -> None:
    """vLLM holds adapter slots inside its share of each card, so adapters the share
    cannot hold beside the model and its cache are `no`, as the weights would be."""
    model = _model(tmp_path, 2 * GIB)
    big = str(tmp_path / "big.safetensors")
    _SIZES[big] = 4 * GIB
    flags = {"gpuMemoryUtilization": 0.5}  # half of 32 GiB: 16 GiB
    library = _FakeLibrary(LibraryFit(required_bytes=10 * GIB, verdict="fits", context_length=4096))
    alone = await check_admission(
        _spec(model, engine=EngineKind.vllm, flags=flags),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    assert alone.fit is AdmissionFit.fits
    with_adapters = await check_admission(
        _spec(
            model,
            engine=EngineKind.vllm,
            flags=flags,
            adapters=[{"name": "a", "path": big}, {"name": "b", "path": big}],
        ),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    assert with_adapters.requiredBytes == 18 * GIB
    assert with_adapters.fit is AdmissionFit.no
    assert with_adapters.decision is AdmissionDecision.refuse
    assert "a" in with_adapters.reason and "8.0 GiB" in with_adapters.reason


# --- prompt caches count against system memory (row 9, PC7) -------------------


def _cache_holder(
    name: str, cache_gib: float, *, status: RuntimeStatus = RuntimeStatus.ready
) -> RunningRuntime:
    return RunningRuntime(
        spec=_spec(f"/models/{name}.gguf", name=name),
        status=status,
        prompt_cache_bytes=int(cache_gib * GIB),
    )


@pytest.mark.anyio
async def test_running_prompt_caches_are_counted_against_system_memory(tmp_path: Path) -> None:
    """On a host with no card the model lives in system memory, and so do the
    prompt caches of what already runs. 30 GiB of model beside 40 GiB free is
    admitted alone and refused beside a 16 GiB cache: llama.cpp's cache fills as
    conversations arrive, so the whole limit is promised to it, not what it holds today."""
    model = _model(tmp_path, 25 * GIB)  # 25 GiB of weights, cache and allowance: 30.0 GiB
    alone = await check_admission(
        _spec(model, name="new"), snapshot=fake_devices(count=0), library=None, running=[]
    )
    assert alone.decision is AdmissionDecision.admit
    assert alone.requiredBytes == 30 * GIB

    beside = await check_admission(
        _spec(model, name="new"),
        snapshot=fake_devices(count=0),
        library=None,
        running=[_cache_holder("qwen3-8b", 16)],
    )
    assert beside.decision is AdmissionDecision.refuse
    # It names whose cache holds the memory, and the way out.
    assert "qwen3-8b" in beside.reason
    assert "16.0 GiB" in beside.reason
    assert "prompt cache" in beside.reason.lower()
    assert "?force=true" in beside.reason
    assert [b.name for b in beside.blockers] == ["qwen3-8b"]


@pytest.mark.anyio
async def test_only_a_runtime_that_holds_memory_counts_its_cache(tmp_path: Path) -> None:
    model = _model(tmp_path, 25 * GIB)
    for status in (RuntimeStatus.stopped, RuntimeStatus.crashed, RuntimeStatus.exited):
        result = await check_admission(
            _spec(model, name="new"),
            snapshot=fake_devices(count=0),
            library=None,
            running=[_cache_holder("gone", 16, status=status)],
        )
        assert result.decision is AdmissionDecision.admit, status
    # One that is still copying its file or loading it has been promised its cache too.
    for status in (RuntimeStatus.copying, RuntimeStatus.starting, RuntimeStatus.loading):
        result = await check_admission(
            _spec(model, name="new"),
            snapshot=fake_devices(count=0),
            library=None,
            running=[_cache_holder("coming-up", 16, status=status)],
        )
        assert result.decision is AdmissionDecision.refuse, status


@pytest.mark.anyio
async def test_a_runtimes_own_cache_is_not_counted_against_its_restart(tmp_path: Path) -> None:
    """A restart re-measures a runtime that is already running: its old cache is gone."""
    model = _model(tmp_path, 25 * GIB)
    result = await check_admission(
        _spec(model, name="same"),
        snapshot=fake_devices(count=0),
        library=None,
        running=[_cache_holder("same", 16)],
    )
    assert result.decision is AdmissionDecision.admit


@pytest.mark.anyio
async def test_a_model_that_fits_on_the_card_is_not_refused_for_caches(tmp_path: Path) -> None:
    """The card holds the model; system memory is not what it needs. A cache is
    only counted where the launch takes system memory."""
    result = await check_admission(
        _spec(_model(tmp_path, 2 * GIB), name="new"),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[_cache_holder("a", 20), _cache_holder("b", 20)],
    )
    assert result.decision is AdmissionDecision.admit


@pytest.mark.anyio
async def test_a_spill_into_system_memory_is_measured_after_the_caches(tmp_path: Path) -> None:
    """30 GiB of model on a 24 GiB card spills about 4 GiB into system memory: there
    is room for that beside 40 GiB free, and none beside two 20 GiB caches."""
    spill = _spec(_model(tmp_path, 30 * GIB), name="new", flags={"gpuLayers": 20})
    free = await check_admission(
        spill, snapshot=fake_devices(free=24 * GIB, total=32 * GIB), library=None, running=[]
    )
    assert free.decision is AdmissionDecision.admit
    held = await check_admission(
        spill,
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[_cache_holder("alpha", 20), _cache_holder("beta", 20)],
    )
    assert held.decision is AdmissionDecision.refuse
    assert "alpha" in held.reason and "beta" in held.reason
    assert "40.0 GiB" in held.reason


@pytest.mark.anyio
async def test_an_admission_reports_the_cache_the_launch_would_keep(tmp_path: Path) -> None:
    model = _model(tmp_path, 2 * GIB)

    async def cache(**spec: object) -> int | None:
        result = await check_admission(
            _spec(model, **spec), snapshot=fake_devices(), library=None, running=[]
        )
        return result.promptCacheBytes

    # The default the profile shows, which the command line carries.
    assert await cache() == 8 * GIB
    assert await cache(flags={"cacheRam": 24}) == 24 * GIB
    assert await cache(flags={"cacheRam": 0}) == 0
    # A typed `--cache-ram` wins, as it does on the command line (MiB).
    assert await cache(flags={"cacheRam": 24}, extraArgs=["--cache-ram", "2048"]) == 2 * GIB
    # A search model keeps none, and neither does an engine without one.
    assert await cache(mode="embedding") is None
    assert await cache(engine="mlx") is None


# --- library#28: an image model's LoRA stack ----------------------------------

IMAGE_WEIGHTS = 2 * GIB
LORA_FILES = (GIB // 2, GIB // 4)


def _image_spec(model: str, loras: list[str], **flags: object) -> RuntimeSpec:
    return RuntimeSpec.model_validate(
        {
            "name": "sd",
            "engine": "sd_cpp",
            "modelPath": model,
            "loras": [{"path": path, "weight": 1.0} for path in loras],
            "flags": flags,
        }
    )


async def _image_required(model: str, loras: list[str], **flags: object) -> int:
    result = await check_admission(
        _image_spec(model, loras, **flags),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    return result.requiredBytes or 0


def _stack(tmp_path: Path, model_suffix: str = ".safetensors") -> tuple[str, list[str]]:
    model = str(tmp_path / f"sd15{model_suffix}")
    _SIZES[model] = IMAGE_WEIGHTS
    loras = []
    for index, size in enumerate(LORA_FILES):
        path = str(tmp_path / f"lora{index}.safetensors")
        _SIZES[path] = size
        loras.append(path)
    return model, loras


@pytest.mark.anyio
async def test_an_image_stack_counts_its_files_unless_merged(tmp_path: Path) -> None:
    """Unset is `at_runtime`, which is what Eugene starts sd-server with: the files.
    Merged adds the model's weights as well; `auto` merges safetensors."""
    model, loras = _stack(tmp_path)
    files = sum(LORA_FILES)
    none = await _image_required(model, [])
    assert await _image_required(model, loras) == none + files
    assert await _image_required(model, loras, loraApplyMode="at_runtime") == none + files
    assert await _image_required(model, loras, loraApplyMode="immediately") == (
        none + files + IMAGE_WEIGHTS
    )
    assert await _image_required(model, loras, loraApplyMode="auto") == (
        none + files + IMAGE_WEIGHTS
    )


@pytest.mark.anyio
async def test_an_image_stack_in_a_gguf_model_is_auto_at_runtime(tmp_path: Path) -> None:
    model, loras = _stack(tmp_path, ".gguf")
    none = await _image_required(model, [])
    assert await _image_required(model, loras, loraApplyMode="auto") == none + sum(LORA_FILES)


@pytest.mark.anyio
async def test_the_librarys_image_fit_is_asked_with_the_stack(tmp_path: Path) -> None:
    """The library scores the model by the image arithmetic, never llama.cpp's, and
    adds the stack's term itself: admission must not add it a second time."""
    model, loras = _stack(tmp_path)
    library = _FakeLibrary(LibraryFit(required_bytes=6 * GIB, verdict="fits", context_length=None))
    result = await check_admission(
        _image_spec(model, loras, loraApplyMode="immediately"),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    [call] = library.calls
    assert call["fit_model"] == "image"
    assert call["lora_bytes"] == sum(LORA_FILES)
    assert call["lora_apply_mode"] == "immediately"
    assert result.requiredBytes == 6 * GIB

    library.calls.clear()
    await check_admission(
        _image_spec(model, loras),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=library,
        running=[],
    )
    assert library.calls[0]["lora_apply_mode"] == "at_runtime"


@pytest.mark.anyio
async def test_the_reason_names_the_stack_and_how_it_is_counted(tmp_path: Path) -> None:
    model, loras = _stack(tmp_path)
    result = await check_admission(
        _image_spec(model, loras, loraApplyMode="immediately"),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    assert "LoRA" in result.reason and "merged" in result.reason
    assert "lora0.safetensors" in result.reason
    plain = await check_admission(
        _image_spec(model, []),
        snapshot=fake_devices(free=24 * GIB, total=32 * GIB),
        library=None,
        running=[],
    )
    assert "LoRA" not in plain.reason
