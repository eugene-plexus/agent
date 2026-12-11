"""Engine-runtime endpoints: /v1/engines and /v1/runtimes.

Mirrors the shape of the components routes — declaration from
`AgentState`, live state from the supervisor at request time — but
against a separate collection, because an engine binary shares none of a
component's declarative shape. See the agent spec's
components-vs-runtimes table.

M6 adds three things here and they are the whole of lifecycle policy as
the agent sees it: a declared runtime brings its **companion driver**
with it (`companions.py`), a launch is **measured before it spawns**
(`admission.py`), and the gateway — the one component that sees demand
— may **stop and start** a runtime with its own service token, saying
why, so the agent can report `stopReason`.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from .. import (
    container_runtime,
    disk_prompt_cache,
    engine_rollout,
    install_proxy,
    library_folders,
    model_copies,
    runtime_drain,
    tokens,
)
from .._generated.common_models import Problem, RestartResult
from .._generated.models import (
    Admission,
    AdmissionDecision,
    ComponentKind,
    EngineInstall,
    EngineInstallRequest,
    EngineKind,
    EngineList,
    EngineRollout,
    EngineRolloutAnswer,
    EngineRolloutRequest,
    ModelCopyClearResult,
    ModelCopySkipped,
    PreparedInspectRequest,
    PreparedProvenance,
    PromptCacheOnDisk,
    PromptCacheOnDiskCleared,
    PromptCacheOnDiskRuntime,
    Runtime,
    RuntimeAutoStart,
    RuntimeDrain,
    RuntimeDrainReport,
    RuntimeDrainRequest,
    RuntimeList,
    RuntimeSpec,
    RuntimeStatus,
    StopReason,
    StopRequest,
)
from ..admission import (
    PENDING_STATUSES,
    LibraryFitClient,
    RunningRuntime,
    admission_split,
    check_admission,
    reservation_bytes,
)
from ..card_launch import refit_on_cards_left, select_cards
from ..companions import (
    CompanionConflict,
    companion_name,
    ensure_companion,
    is_companion,
    remove_companion,
)
from ..dependencies import (
    require_gateway,
    require_operator_or_control,
    require_operator_or_gateway,
    require_operator_or_service,
    require_operator_session,
)
from ..engines import run_mode
from ..engines.acquisition import AcquisitionError, Unavailable, engine_root
from ..engines.base import EngineUnavailableError
from ..engines.container_images import ImageInstaller, ImagePlan, ImageStore, remove_images
from ..engines.devices import detect_devices
from ..engines.llama_cpp import LlamaCppAdapter, places_by_itself
from ..engines.strata import StrataAdapter
from ..engines.vllm_managed import CONFIG_COMPILER, VllmInstaller, VllmPlan
from ..install_proxy import lookup_authorization
from ..model_paths import PathRule, resolve_model_path, rules_from_config
from ..node_work import runtime_launch
from ..operations import (
    MACHINES,
    MODELS,
    note_target,
    only_the_owner,
    operation,
    operations_claims,
    preserve_scrubbed_owner_fields,
    refuse_owner_fields,
    scrub_for_operations,
)
from ..preparation import PreparationJobs
from ..reservations import ReservationLedger
from ..runtime_context import RuntimeContext
from ..runtimes import (
    CONTAINER_VARIANT,
    RuntimeSupervisor,
    _configured_binary,
    describe_engines,
    installer_for,
    plan_for,
    record_vllm_compiler,
    running_vllm_versions,
    validate_spec,
    vllm_installers,
)
from ..state import AgentState
from ..supervisor import SpawnPlanError
from .proxy import install_topology

log = logging.getLogger(__name__)

#: Row 73: the managed vLLM install's variant.
VLLM_MANAGED = "managed"

router = APIRouter()

# Same split as components: reads accept operator OR service tokens so the
# gateway can resolve what is running with its service token; mutations
# stay operator-only, because a leaked service token must not be able to
# start or stop a process holding a GPU.
#
# Except stop and start, from M6: those accept the operator OR the
# gateway's own audience, checked exactly. The gateway is the component
# that sees demand, so it is the one that unloads an idle runtime and
# wakes one on request. A leaked driver or library token still cannot.
# Row 39: a person with an operations power passes the routes the table in
# `operations.py` names; every other bearer meets the gate each had before.
# One callable, so a route that also takes the claims (row 13's gateway
# reader) gets them from this gate, once, and an operations token passes.
_read_gate = operation(None, require_operator_or_service)
_read_auth = [Depends(_read_gate)]
_write_auth = [Depends(require_operator_session)]
_lifecycle_auth = [Depends(operation(MODELS, require_operator_or_gateway))]
_models_auth = [Depends(operation(MODELS, require_operator_session))]
_machines_auth = [Depends(operation(MACHINES, require_operator_session))]
# And declaring one, from M7: the operator OR the control root, because
# the control root forwards declarations to the node that will run them
# and the trust root's token is what every other credential reduces to.
_declare_auth = [Depends(operation(MODELS, require_operator_or_control))]


def _problem(*, code: int, slug: str, title: str, detail: str) -> HTTPException:
    return HTTPException(
        status_code=code,
        detail=Problem(
            type=f"https://github.com/eugene-plexus/agent#{slug}",
            title=title,
            status=code,
            detail=detail,
            component="agent",
        ).model_dump(exclude_none=True),
    )


def _not_found(name: str) -> HTTPException:
    return _problem(
        code=status.HTTP_404_NOT_FOUND,
        slug="runtime-not-found",
        title="Runtime not found",
        detail=f"No runtime named {name!r} is declared.",
    )


def _refused(admission: Admission) -> HTTPException:
    return _problem(
        code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        slug="admission-refused",
        title="Admission refused",
        detail=admission.reason,
    )


def _supervisor(request: RuntimeContext) -> RuntimeSupervisor | None:
    return getattr(request.app.state, "runtime_supervisor", None)


def _component_supervisor(request: RuntimeContext):  # type: ignore[no-untyped-def]
    return getattr(request.app.state, "supervisor", None)


def _compose(spec: RuntimeSpec, supervisor: RuntimeSupervisor | None) -> Runtime:
    if supervisor is None:
        # No supervisor wired (some tests): report the declaration with a
        # spec-valid `stopped`, which is honest — nothing is running it.
        return RuntimeSupervisor().compose(spec)
    return _with_pause(supervisor.compose(spec), supervisor)


def _with_pause(runtime: Runtime, supervisor: RuntimeSupervisor) -> Runtime:
    """`stopReason` as the pause has it (row 35), so it never says otherwise.

    The supervisor records `paused` when Pause stops a runtime, and at boot
    calls a runtime the pause holds `operator` (its stop memory is all it
    reads). A stopped runtime the pause holds reads `paused`; one that reads
    `paused` with no pause holding it -- Resume could not start it -- is a
    person's stop, and the pause remembered it so.
    """
    if runtime.status is not RuntimeStatus.stopped:
        return runtime
    # `RuntimeSupervisor` keeps its stop memory private; the agent wires
    # `AgentState` there (`app.py`), which holds the pause.
    memory = getattr(supervisor, "_stop_memory", None)
    if not isinstance(memory, AgentState):
        return runtime
    held = memory.pause_record()
    if held is not None and runtime.name in held["runtimes"]:
        return runtime.model_copy(update={"stopReason": StopReason.paused})
    if runtime.stopReason is StopReason.paused:
        return runtime.model_copy(update={"stopReason": StopReason.operator})
    return runtime


# --------------------------------------------------------------------------- #
# Admission
# --------------------------------------------------------------------------- #


async def library_client_for(request: RuntimeContext) -> LibraryFitClient | None:
    """The library this agent can ask, if any.

    The one in this agent's own topology when there is one. Otherwise --
    an enrolled worker declares none, by M9's rule -- the install's,
    found through the control root the way the console hop finds a
    component (`install_proxy`: address nodes, not components) and
    reached through the owning node's agent proxy, with a
    `service:agent` token this node mints. That is what makes admission
    on a worker `metadata`-based at all (M11); before it, every launch
    on the GPU node of the first two-machine install was measured by
    file size and nothing said so.

    Nothing here is fatal. With no library reachable, admission falls
    back to file size exactly as it did before, and logs why.

    Tests may inject `app.state.library_fit_client` (anything with an
    async `fit`, or None to force the file-size path), a
    `library_transport` for the client to speak through, and a
    `control_transport` for the lookup.
    """
    if hasattr(request.app.state, "library_fit_client"):
        return request.app.state.library_fit_client  # type: ignore[no-any-return]
    state: AgentState = request.app.state.agent_state
    auth = getattr(request.app.state, "auth_state", None)
    trust = auth.trust if auth is not None else None
    transport = getattr(request.app.state, "library_transport", None)

    entry = next(
        (e for e in state.list_topology_entries() if e.kind is ComponentKind.library), None
    )
    if entry is not None:
        local = trust.agent_token(trust.recipient) if trust is not None else None
        return LibraryFitClient(str(entry.url), local, transport=transport)

    identity = getattr(request.app.state, "node_identity", None)
    record = identity.record if identity is not None else None
    if record is None or not record.enrolled or not record.control_url:
        request.state.library_unavailable = (
            "This machine runs no Library and has not joined an install that has one."
        )
        return None
    try:
        remote = await install_topology(request).owner_of(
            "library",
            control_url=str(record.control_url),
            authorization=lookup_authorization(request),
            transport=getattr(request.app.state, "control_transport", None),
        )
    except install_proxy.InstallLookupError as exc:
        # Kept for the Folders page and the refusal: this is the whole
        # reason no folder's mount applies on this machine (2026-09-27).
        request.state.library_unavailable = f"The install's Library could not be found: {exc}"
        log.warning(
            "no library on this node, and the install's could not be found (%s); "
            "admission measures by file size",
            exc,
        )
        return None
    if record.name and remote.name == record.name:
        # The registry says the library is here and this topology has
        # none. A disagreement the console hop reports; here it means
        # there is nothing to ask.
        request.state.library_unavailable = (
            f"The install's registry says the Library runs on this machine "
            f"({record.name}), and this machine runs none."
        )
        return None
    # An `agent` token addressed to the library's machine: the owner's
    # proxy forwards it to its local library unchanged, and it is good
    # nowhere else (2026-09-25).
    token = trust.agent_token(f"node:{remote.name}") if trust is not None else None
    return LibraryFitClient(
        f"{remote.agent_url.rstrip('/')}/api/proxy/library", token, transport=transport
    )


def folder_cache_for(request: RuntimeContext) -> library_folders.LibraryFolderCache | None:
    """This node's copy of the Library's folders, when the app has one."""
    cache = getattr(request.app.state, "library_folders", None)
    return cache if isinstance(cache, library_folders.LibraryFolderCache) else None


def effective_rules_for(request: RuntimeContext) -> list[PathRule]:
    """This node's `pathMappings` overrides, then the Library folders'
    mounts for this host -- the rules a spawn uses (2026-09-14)."""
    state: AgentState = request.app.state.agent_state
    cache = folder_cache_for(request)
    return library_folders.effective_rules(
        rules_from_config(state.get_config),
        cache.inherited_rules() if cache is not None else (),
    )


async def refresh_library_folders(request: RuntimeContext) -> bool:
    """Read the library's folders into this node's copy, once per request.

    Once per request rather than in a background loop, which is why it
    is cheap: the library is asked only when something here is about to
    use its answer. True when the library answered on this request.
    """
    done = getattr(request.state, "library_folders_refreshed", None)
    if done is not None:
        return bool(done)
    cache = folder_cache_for(request)
    answered = False
    if cache is not None:
        library = await library_client_for(request)
        answered = await library_folders.refresh(
            cache, library, unavailable=getattr(request.state, "library_unavailable", None)
        )
    request.state.library_folders_refreshed = answered
    return answered


def require_library_folder(request: RuntimeContext, model_path: str) -> None:
    """A node runs only what the Library catalogues (2026-09-14).

    400 when `model_path` lies under none of the Library's folders. When
    the folder list has never been read from this node, the check is
    skipped with a warning rather than refusing every launch -- a worker
    in its first minute, a single box whose library has not started.
    """
    cache = folder_cache_for(request)
    if cache is None or not cache.known:
        log.warning(
            "%s was not checked against the Library's folders: this node has never read "
            "them (no library reachable). It launches on M11's terms; "
            "POST /v1/library/folders/check says when the list arrives.",
            model_path,
        )
        return
    if cache.folder_for(model_path) is None:
        raise _problem(
            code=status.HTTP_400_BAD_REQUEST,
            slug="model-not-in-library",
            title="Not a Library model",
            detail=library_folders.not_in_library_detail(model_path),
        )


def launch_view(request: RuntimeContext, spec: RuntimeSpec) -> RuntimeSpec:
    """The spec as the engine will really be started (MR3), for admission to measure.

    A search model with no `contextSize` is not started with the model's own
    context: the agent gives it 4,096 shared by four requests, and a launch is
    measured and reserved at what it will take. Left as declared, an embedder
    would be sized at the model's full context (32,768 for Qwen3-Embedding, 3.5
    GiB of cache) and, on a build whose fit is on, would have the whole card
    promised to it while it loads. Every other spec comes back as it was.
    """
    if spec.engine is not EngineKind.llama_cpp:
        return spec
    if not run_mode.resolve(spec.mode, _opened_path(request, spec)).search:
        return spec
    return spec.model_copy(
        update={"flags": run_mode.with_search_defaults(spec.flags, spec.env, spec.extraArgs)}
    )


def _opened_path(request: RuntimeContext, spec: RuntimeSpec) -> str:
    """The file this host would open for `spec`: the Library folder's mounts, then this
    node's own copy, exactly as the launch resolves it."""
    supervisor = _supervisor(request)
    settings = (
        supervisor.copy_settings()
        if supervisor is not None
        else model_copies.CopySettings(enabled=False, directory=None, min_free_bytes=0)
    )
    return str(
        model_copies.resolve_local_path(spec.modelPath, effective_rules_for(request), settings).path
    )


def started_as(request: RuntimeContext, spec: RuntimeSpec) -> tuple[bool, bool] | None:
    """`(embeddings, reranking)` this declaration would start its engine as (MR3).

    What a companion driver has to be asked about again when it changes: the
    driver learns whether its engine embeds by trying it, and keeps the answer,
    so a runtime started again as something else would be listed as what it was.
    None for an engine that has no such notion.
    """
    if spec.engine is not EngineKind.llama_cpp:
        return None
    launch = run_mode.resolve(spec.mode, _opened_path(request, spec))
    return run_mode.started_as([*launch.argv(), *(spec.extraArgs or [])], spec.env)


def _ledger(request: RuntimeContext) -> ReservationLedger:
    """This node's record of memory promised to launches in flight.

    On `app.state` rather than inside the supervisor because the routes
    are what can tell a dry run from a launch, and a supervisor that
    reserved on `add_and_start` would have no bytes to reserve -- the
    arithmetic lives one layer up.
    """
    ledger = getattr(request.app.state, "reservations", None)
    if ledger is None:
        ledger = ReservationLedger()
        request.app.state.reservations = ledger
    return ledger


def _reserve(
    request: RuntimeContext,
    spec: RuntimeSpec,
    admission: Admission | None,
    *,
    engine_places: bool = False,
) -> None:
    """Promise the memory a launch we just scheduled is about to take.

    Called at the point of committing to a start and nowhere else, so a
    declaration that 409s or a spec that is only being previewed leaves
    nothing behind. `requiredBytes` is absent when nothing could be
    measured -- an `unknown` fit, a file that could not be sized -- and
    a promise of an unknown quantity is not a promise.

    **The promise is what the engine will take, which is not always what
    admission measured** (`reservation_bytes`): a llama.cpp launch that
    leaves its context to the engine fills the card to its margin.
    `engine_places` is the answer `_measure_launch` already read off the
    build, carried here rather than asked again so nothing is awaited
    between the start being scheduled and the promise being recorded.
    """
    supervisor = _supervisor(request)
    budget = supervisor.set_launch_budget if isinstance(supervisor, RuntimeSupervisor) else None
    if admission is None or not admission.requiredBytes:
        if budget is not None:
            budget(spec.name, None)
        return
    # What admission measured, which for a search model is what it will take.
    spec = launch_view(request, spec)
    launch = getattr(request.state, "card_launch", None)
    if launch is not None:
        spec = launch.spec
    size = reservation_bytes(spec, admission, engine_places=engine_places)
    _ledger(request).reserve(
        spec.name,
        device_index=admission.device.index if admission.device is not None else None,
        device_kind=admission.device.kind.value if admission.device is not None else None,
        size_bytes=size,
        shares=admission_split(spec, admission, _ledger(request).entries(), size=size),
    )
    if budget is not None:
        # Row 67a: the plan hands it to the engine (`--max-vram` for sd.cpp).
        budget(spec.name, size)


def engine_places(spec: RuntimeSpec, get_config) -> bool:  # type: ignore[no-untyped-def]
    """Whether this spec's llama-server places a model by itself (`--fit`).

    The seam admission calls, so tests pin it to the machine they
    describe rather than the one they run on; the reading itself is
    `places_by_itself`.
    """
    if spec.engine is not EngineKind.llama_cpp:
        return False
    adapter = LlamaCppAdapter()
    return places_by_itself(adapter, spec, _configured_binary(adapter, get_config))


async def _admission_for(request: RuntimeContext, spec: RuntimeSpec) -> Admission:
    """Measure `spec` here, now. The dry run's question, and every caller
    that does not go on to reserve."""
    admission, _ = await _measure_launch(request, spec)
    return admission


async def _measure_launch(request: RuntimeContext, spec: RuntimeSpec) -> tuple[Admission, bool]:
    """`_admission_for`, plus whether this spec's llama-server places the
    model by itself -- which `_reserve` needs, and which is read once."""
    state: AgentState = request.app.state.agent_state
    supervisor = _supervisor(request)
    consulted = await refresh_library_folders(request)
    cache = folder_cache_for(request)
    folders_unread = None if consulted or cache is None else cache.failure
    detector = getattr(request.app.state, "device_detector", None) or detect_devices
    snapshot = await asyncio.to_thread(detector)
    # Measured at what the engine will be started with (MR3): a search model's
    # flags, not the model's own context.
    declared = spec
    spec = await asyncio.to_thread(launch_view, request, spec)
    # `launch_view` hands back another spec for exactly the models that start as search
    # models, which keep no prompt cache.
    searching = spec is not declared
    views = [(other, _compose(other, supervisor)) for other in state.list_runtime_specs()]
    observed = [(other, view.status) for other, view in views]
    running = [
        # Evictable only if it can be unloaded: a running search model reports no
        # idle timeout, so the gateway never stops it to make room.
        RunningRuntime(
            spec=other.model_copy(update={"idleUnloadSeconds": view.idleUnloadSeconds}),
            status=view.status,
            # The prompt cache it was started with (row 9): promised to it, whole, for as
            # long as it holds memory. A search model reports none.
            prompt_cache_bytes=(view.promptCache.bytes or 0) if view.promptCache else 0,
        )
        for other, view in views
        if other.name != spec.name
    ]
    # Read is where the ledger is reconciled: a reservation stands only
    # while its runtime is still on its way up. Past that it either holds
    # the memory for real -- and the snapshot below counts it, so
    # counting both would refuse a third launch that fits -- or holds
    # none. Reconciling here rather than on a loop means the sweep runs
    # exactly when its answer is about to be used.
    ledger = _ledger(request)
    ledger.reconcile(other.name for other, status in observed if status in PENDING_STATUSES)
    identity = getattr(request.app.state, "node_identity", None)
    node_name = identity.record.name if identity is not None and identity.record.enrolled else None
    places = await asyncio.to_thread(engine_places, spec, state.get_config)

    async def measure(candidate: RuntimeSpec) -> Admission:
        return await check_admission(
            candidate,
            snapshot=snapshot,
            library=await library_client_for(request),
            running=running,
            reservations=ledger.entries(),
            size_of=getattr(request.app.state, "model_size_of", None),
            mappings=effective_rules_for(request),
            node_name=node_name,
            folders_unread=folders_unread,
            exists=getattr(request.app.state, "model_exists", None),
            # So admission asks about the file a launch would actually open,
            # including this node's own copy when it holds one.
            copy_settings=supervisor.copy_settings() if supervisor is not None else None,
            engine_places=places,
        )

    try:
        launch = select_cards(
            spec,
            snapshot,
            expected=supervisor.device_memory.expected(declared)
            if isinstance(supervisor, RuntimeSupervisor)
            else None,
        )
        launch, admission = await refit_on_cards_left(launch, measure)
    except ValueError as exc:
        raise _problem(
            code=422, slug="cards-missing", title="Cannot start on the cards left", detail=str(exc)
        ) from exc
    request.state.card_launch = launch
    if searching and admission.promptCacheBytes is not None:
        admission = admission.model_copy(update={"promptCacheBytes": None})
    if spec.engine is EngineKind.strata and admission.decision is AdmissionDecision.admit:
        rules = effective_rules_for(request)

        def preflight() -> None:
            adapter = StrataAdapter()
            binary = adapter.resolve_binary(
                spec, configured=_configured_binary(adapter, state.get_config)
            )
            # The file the launch would open: this node's copy when it holds
            # a current one (LS7), as admission and the spawn resolve it.
            local = (
                model_copies.resolve_local_path(spec.modelPath, rules, supervisor.copy_settings())
                if supervisor is not None
                else resolve_model_path(spec.modelPath, rules)
            )
            path = local.path if isinstance(local, model_copies.LocalPath) else local.local_path
            adapter.prepare_config(spec.model_copy(update={"modelPath": path}), binary)

        try:
            await asyncio.to_thread(preflight)
        except (EngineUnavailableError, SpawnPlanError) as exc:
            admission = admission.model_copy(
                update={"decision": AdmissionDecision.refuse, "reason": str(exc)}
            )
    return admission, places


# --------------------------------------------------------------------------- #
# Engines
# --------------------------------------------------------------------------- #


@router.get("/v1/engines", response_model=EngineList, tags=["engines"], dependencies=_read_auth)
async def list_engines(request: Request) -> EngineList:
    """What this agent can start, and what it found on disk.

    **In a thread, because none of it is I/O the loop can await**
    (review §6.1 #5). One call resolves the host with vendor-tool
    subprocesses at a 5 s cap each, walks the managed store on disk, and
    may reach `api.github.com` with a blocking `urlopen`. Home polls this
    every 15 s and the Issues badge every 30 s per node, so on a box
    whose driver stack is unhappy the agent — which is also the process
    serving the browser its own UI and proxying every other component —
    was stalled for seconds at a time. The codebase already does this at
    five comparable sites; `asyncio.to_thread` here is the same move.
    """
    # The agent's own config is where an install-wide engine path
    # (`vllmBinary`) lives, so discovery reads through it. `get_config`
    # takes a `threading.Lock`, so it is safe to call from the worker.
    state: AgentState = request.app.state.agent_state
    engines = await asyncio.to_thread(describe_engines, get_config=state.get_config)
    # Row 13: each engine's current or last rollout, so the Engines panel and
    # the Issues list read it with the poll they already make.
    rollouts = engine_rollout.manager(request.app)
    for descriptor in engines:
        descriptor.rollout = rollouts.get(descriptor.engine)
    # Row 42: Docker or Podman here, read with the engines (cached 10 minutes).
    found = await asyncio.to_thread(container_runtime.current)
    return EngineList(engines=engines, containerRuntime=found.view())


def _refuse_during_rollout(request: Request, kind: EngineKind) -> None:
    """Row 13 review: an install while an update runs could prune the build it
    moves to, and an uninstall would remove it. 409, naming the update."""
    rollouts = engine_rollout.manager(request.app)
    if not rollouts.running(kind):
        return
    rollout = rollouts.get(kind)
    words = f" to {rollout.version}" if rollout is not None else ""
    raise _problem(
        code=status.HTTP_409_CONFLICT,
        slug="engine-update-running",
        title="An engine update is running",
        detail=(
            f"An update of {ENGINE_WORDS.get(kind.value, kind.value)}{words} is running on "
            "this node. Wait for it to end, or stop it, first."
        ),
    )


ENGINE_WORDS = {"llama_cpp": "llama.cpp", "vllm": "vLLM", "mlx": "MLX"}


def _engine_kind(engine: str) -> EngineKind:
    try:
        return EngineKind(engine)
    except ValueError:
        raise _problem(
            code=status.HTTP_404_NOT_FOUND,
            slug="unknown-engine",
            title="Unknown engine",
            detail=(
                f"{engine!r} is not an engine this agent implements. "
                f"GET /v1/engines lists what it does."
            ),
        ) from None


@router.post(
    "/v1/engines/{engine}/install",
    response_model=EngineInstall,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["engines"],
    dependencies=_machines_auth,
)
async def install_engine(
    request: Request, engine: str, body: EngineInstallRequest | None = None
) -> EngineInstall:
    """Fetch, verify and unpack an engine build.

    Returns immediately. The download is hundreds of megabytes — on
    Windows with CUDA it is two assets totalling about half a gigabyte —
    and holding a request open for it buys nothing while losing the
    progress the operator actually wants to watch.
    """
    kind = _engine_kind(engine)
    installer = installer_for(kind)
    if installer is None:
        raise _problem(
            code=status.HTTP_404_NOT_FOUND,
            slug="unknown-engine",
            title="Unknown engine",
            detail=f"No adapter for engine {engine!r} in this build.",
        )
    _refuse_during_rollout(request, kind)
    if installer.running or (kind is EngineKind.vllm and any(i.running for i in vllm_installers())):
        raise _problem(
            code=status.HTTP_409_CONFLICT,
            slug="install-in-flight",
            title="Install already running",
            detail=(
                f"An install is already in flight for {engine!r}. Wait for it, or "
                f"DELETE this path to cancel it."
            ),
        )

    # Same thread treatment as the listing above, for the same reason:
    # this resolves the host and may reach upstream, and the operator
    # who pressed Install is not the only person using this agent.
    state: AgentState = request.app.state.agent_state
    compiler = body.cCompiler.strip() if body and body.cCompiler else None
    if compiler and compiler != state.get_config(CONFIG_COMPILER) and operations_claims(request):
        # Row 73: the compiler is a program every vLLM start runs; the owner's.
        raise only_the_owner()
    plan = await asyncio.to_thread(
        plan_for,
        kind,
        version=body.version if body else None,
        variant=body.variant if body else None,
        get_config=state.get_config,
        compiler=compiler,
    )
    if isinstance(plan, Unavailable):
        # 422, not 404 or 500: the request was well-formed and the engine
        # exists — this host simply has nothing installable, which on
        # Linux with an NVIDIA GPU is a permanent and legitimate answer
        # rather than a transient failure worth retrying.
        raise _problem(
            code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            slug="nothing-installable",
            title="Nothing installable for this host",
            detail=plan.reason,
        )

    if kind is EngineKind.vllm:
        # Row 73: vLLM has two installs, the image and the private environment.
        installer = installer_for(
            kind,
            state.get_config,
            variant=CONTAINER_VARIANT if isinstance(plan, ImagePlan) else VLLM_MANAGED,
        )
        assert installer is not None
    if isinstance(plan, VllmPlan) is not isinstance(installer, VllmInstaller) or (
        isinstance(plan, ImagePlan) is not isinstance(installer, ImageInstaller)
    ):
        # Row 42: vLLM's installs are its own, and only vLLM has them.
        raise _problem(
            code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            slug="nothing-installable",
            title="Nothing installable for this host",
            detail=f"{engine} has no install of that kind.",
        )
    if isinstance(plan, VllmPlan) and isinstance(installer, VllmInstaller):
        # Recorded before the install starts, so the setting reads back as the
        # compiler in effect, and every vLLM start gets it as CC (call 73-C1).
        record_vllm_compiler(state, plan)
        app = request.app
        installer.running_versions = lambda: running_vllm_versions(app)
    try:
        return installer.start(plan)  # type: ignore[arg-type]
    except AcquisitionError as e:
        raise _problem(
            code=status.HTTP_409_CONFLICT,
            slug="install-in-flight",
            title="Install already running",
            detail=str(e),
        ) from e


@router.get(
    "/v1/engines/{engine}/install",
    response_model=EngineInstall,
    tags=["engines"],
    dependencies=_read_auth,
)
async def get_engine_install(engine: str) -> EngineInstall:
    """Progress of the current or most recent install."""
    kind = _engine_kind(engine)
    installer = installer_for(kind)
    snapshot = installer.snapshot() if installer else None
    if snapshot is None:
        raise _problem(
            code=status.HTTP_404_NOT_FOUND,
            slug="no-install",
            title="No install",
            detail=f"No install has been started for {engine!r} in this process.",
        )
    return snapshot


@router.delete(
    "/v1/engines/{engine}/install",
    response_model=EngineInstall,
    tags=["engines"],
    dependencies=_machines_auth,
)
async def cancel_engine_install(engine: str) -> EngineInstall:
    """Cancel an install in flight.

    Cancels an *install*; it does not uninstall an engine. A build that
    already finished is untouched.
    """
    kind = _engine_kind(engine)
    installer = installer_for(kind)
    if installer is None or not installer.running:
        raise _problem(
            code=status.HTTP_409_CONFLICT,
            slug="nothing-to-cancel",
            title="Nothing in flight",
            detail=f"No install is running for {engine!r}.",
        )
    snapshot = await installer.cancel()
    assert snapshot is not None  # running implies a snapshot exists
    return snapshot


# --------------------------------------------------------------------------- #
# Engine rollouts (row 13)
# --------------------------------------------------------------------------- #


def _rollout_problem(exc: engine_rollout.RolloutError) -> HTTPException:
    return _problem(code=exc.status, slug="engine-rollout", title="Engine update", detail=str(exc))


@router.post(
    "/v1/engines/{engine}/rollout",
    response_model=EngineRollout,
    response_model_exclude_none=True,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["engines"],
    dependencies=_write_auth,
)
async def start_engine_rollout(
    request: Request, engine: str, body: EngineRolloutRequest | None = None
) -> EngineRollout:
    """Move this node's runtimes to another build, checked, one at a time
    (`engine_rollout`). Operator only."""
    kind = _engine_kind(engine)
    try:
        return await engine_rollout.manager(request.app).start(kind, body)
    except engine_rollout.RolloutError as exc:
        raise _rollout_problem(exc) from exc


@router.get(
    "/v1/engines/{engine}/rollout",
    response_model=EngineRollout,
    response_model_exclude_none=True,
    tags=["engines"],
    dependencies=_read_auth,
)
async def get_engine_rollout(request: Request, engine: str) -> EngineRollout:
    kind = _engine_kind(engine)
    rollout = engine_rollout.manager(request.app).get(kind)
    if rollout is None:
        raise _problem(
            code=status.HTTP_404_NOT_FOUND,
            slug="no-rollout",
            title="No update",
            detail=f"No update of {engine} has run on this node.",
        )
    return rollout


@router.delete(
    "/v1/engines/{engine}/rollout",
    response_model=EngineRollout,
    response_model_exclude_none=True,
    tags=["engines"],
    dependencies=_write_auth,
)
async def cancel_engine_rollout(request: Request, engine: str) -> EngineRollout:
    kind = _engine_kind(engine)
    try:
        return await engine_rollout.manager(request.app).cancel(kind)
    except engine_rollout.RolloutError as exc:
        raise _rollout_problem(exc) from exc


@router.post(
    "/v1/engines/{engine}/rollout/answer",
    response_model=EngineRollout,
    response_model_exclude_none=True,
    tags=["engines"],
    dependencies=_write_auth,
)
async def answer_engine_rollout(
    request: Request, engine: str, body: EngineRolloutAnswer
) -> EngineRollout:
    kind = _engine_kind(engine)
    try:
        return engine_rollout.manager(request.app).answer(kind, body.choice)
    except engine_rollout.RolloutError as exc:
        raise _rollout_problem(exc) from exc


@router.post(
    "/v1/engines/{engine}/prepared/inspect",
    response_model=PreparedProvenance,
    response_model_exclude_none=True,
    tags=["engines"],
    dependencies=_write_auth,
)
async def inspect_prepared_model(
    request: Request, engine: str, body: PreparedInspectRequest
) -> PreparedProvenance:
    """What a model this engine prepared is, read off its own files (LS7,
    B22 replaced and B26): a draft of its provenance file for *Add a
    prepared model*. Only a file in a Library folder, as a launch is."""
    from ..engines import adapter_for
    from ..engines.base import PreparedInspectError
    from ..prepared_facts import draft

    kind = _engine_kind(engine)
    adapter = adapter_for(kind)
    assert adapter is not None
    await refresh_library_folders(request)
    require_library_folder(request, body.entry)
    local = Path(resolve_model_path(body.entry, effective_rules_for(request)).local_path)
    try:
        facts = await asyncio.to_thread(adapter.inspect_prepared, local)
        answer = await asyncio.to_thread(
            draft, facts, engine=kind.value, entry_local=local, entry_declared=body.entry
        )
    except PreparedInspectError as exc:
        raise _problem(
            code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            slug="prepared-unreadable",
            title="Not a model this engine prepared",
            detail=str(exc),
        ) from exc
    return PreparedProvenance.model_validate(answer)


# --------------------------------------------------------------------------- #
# Runtimes
# --------------------------------------------------------------------------- #


@router.post(
    "/v1/engines/{engine}/uninstall", status_code=204, tags=["engines"], dependencies=_machines_auth
)
async def uninstall_engine(request: Request, engine: str) -> Response:
    from ..engines import adapter_for

    kind = _engine_kind(engine)
    installer = installer_for(kind)
    _refuse_during_rollout(request, kind)
    state: AgentState = request.app.state.agent_state
    supervisor = _supervisor(request)
    active = [
        s.name
        for s in state.list_runtime_specs()
        if s.engine is kind and supervisor is not None and supervisor.is_running(s.name)
    ]
    busy = (installer is not None and installer.running) or (
        kind is EngineKind.vllm and any(i.running for i in vllm_installers())
    )
    if busy or active:
        raise _problem(
            code=409,
            slug="engine-in-use",
            title="Engine is in use",
            detail="Finish or cancel installation and stop its runtimes first. "
            + ", ".join(active),
        )
    preparations = getattr(request.app.state, "preparations", None)
    if isinstance(preparations, PreparationJobs) and preparations.busy_for(kind.value):
        # Its own tools are preparing a model (LS5, B52).
        raise _problem(
            code=409,
            slug="engine-in-use",
            title="Engine is in use",
            detail="It is preparing a model. Let the preparation finish, or cancel its run "
            "operation, first.",
        )
    adapter = adapter_for(kind)
    assert adapter is not None
    try:
        # Synchronous intentionally: no start/install request can interleave
        # between the in-use check and removal on this agent's event loop.
        adapter.managed_store().remove_builds()
        # Row 42: the container images this agent pulled, and only those: the
        # record goes now, the images below, off the event loop.
        dropped = ImageStore(engine_root()).forget_all() if kind is EngineKind.vllm else []
        # Its preparations' folders on this node go with it (LS10, B107):
        # what they made is in the Library folders.
        shutil.rmtree(engine_root() / "preparing" / kind.value, ignore_errors=True)
    except (AcquisitionError, OSError) as exc:
        raise _problem(
            code=409, slug="engine-removal-failed", title="Engine removal failed", detail=str(exc)
        ) from exc
    if dropped:
        found = await asyncio.to_thread(container_runtime.current)
        failed = await asyncio.to_thread(
            remove_images, found.cli if found.usable else None, dropped
        )
        if failed:
            # Kept on the record, so the next uninstall tries them again.
            ImageStore(engine_root()).keep([record for record, _ in failed])
            raise _problem(
                code=409,
                slug="engine-images-kept",
                title="Container images not removed",
                detail="vLLM is removed, but not these container images: "
                + "; ".join(f"{record.image} ({why})" for record, why in failed)
                + ". They stay recorded; remove vLLM again to retry.",
            )
    return Response(status_code=204)


def _saw_gateway(request: Request, claims: tokens.Claims) -> None:
    """Row 13: a gateway read this agent's runtimes, so an open drain waits on
    its report. Keyed by the token's issuer: one gateway per machine."""
    if claims.is_service and claims.sub == tokens.SUB_GATEWAY:
        runtime_drain.of(request.app).saw_reader(claims.iss)


@router.get("/v1/runtimes", response_model=RuntimeList, tags=["runtimes"], dependencies=_read_auth)
async def list_runtimes(
    request: Request,
    claims: Annotated[tokens.Claims, Depends(_read_gate)],
) -> RuntimeList:
    state: AgentState = request.app.state.agent_state
    supervisor = _supervisor(request)
    _saw_gateway(request, claims)
    return RuntimeList(
        runtimes=[
            scrub_for_operations(request, _compose(s, supervisor))
            for s in state.list_runtime_specs()
        ],
    )


@router.post(
    "/v1/runtimes/admission",
    response_model=Admission,
    tags=["runtimes"],
    dependencies=_read_auth,
)
async def check_runtime_admission(request: Request, body: RuntimeSpec) -> Admission:
    """Would this runtime fit on the device it targets, right now?

    The dry run behind create and start. Declares nothing, spawns
    nothing; readable with a service token so the gateway can ask it
    before waking a runtime.
    """
    if (reason := validate_spec(body, request.app.state.agent_state.get_config)) is not None:
        raise _problem(
            code=status.HTTP_400_BAD_REQUEST,
            slug="invalid-runtime-spec",
            title="Invalid runtime spec",
            detail=reason,
        )
    return await _admission_for(request, body)


@router.post(
    "/v1/runtimes",
    response_model=Runtime,
    status_code=201,
    tags=["runtimes"],
    dependencies=[*_declare_auth, Depends(runtime_launch)],
)
async def create_runtime(
    request: Request,
    body: RuntimeSpec,
    force: bool = Query(default=False),
) -> Runtime:
    note_target(request, body.name)
    return await declare_runtime(request, body, force=force)


async def declare_runtime(
    request: RuntimeContext, body: RuntimeSpec, *, force: bool = False
) -> Runtime:
    state: AgentState = request.app.state.agent_state
    supervisor = _supervisor(request)
    # Row 39 review B1: with an operations token, what reaches past running
    # a model is the owner's -- said first, naming the field.
    await refresh_library_folders(request)
    refuse_owner_fields(request, body, folders=folder_cache_for(request))

    # Validate before persisting: a declaration that can only fail at
    # spawn is worse than a 400, because the failure surfaces minutes
    # later in a log rather than in the form the operator is looking at.
    if (reason := validate_spec(body, state.get_config)) is not None:
        raise _problem(
            code=status.HTTP_400_BAD_REQUEST,
            slug="invalid-runtime-spec",
            title="Invalid runtime spec",
            detail=reason,
        )

    # A node runs only what the Library catalogues. Checked before the
    # companion is declared, or a refused runtime would leave a driver
    # behind -- the same ordering the companion-name check keeps.
    await refresh_library_folders(request)
    require_library_folder(request, body.modelPath)

    # The companion's name has to be free before anything is written, or
    # a refused companion would leave a runtime declared with no driver
    # and the operator believing it has one.
    if body.autoDriver is not False:
        held = state.get_topology_entry(companion_name(body.name))
        if held is not None and not is_companion(held, state):
            raise _problem(
                code=status.HTTP_409_CONFLICT,
                slug="companion-name-conflict",
                title="Companion driver name already in use",
                detail=(
                    f"Runtime {body.name!r} would declare a companion driver named "
                    f"{companion_name(body.name)!r}, but a component of that name already "
                    f"exists and is not a companion. Rename the runtime, or set "
                    f"autoDriver: false and front it with that driver by hand."
                ),
            )

    # A launch that will not fit is refused before it spawns. Measured
    # whenever it *is* a launch -- `autoStart: false` is measured when it
    # starts instead -- and `force` is the operator saying they know
    # better, which overrides the refusal and not the arithmetic: a
    # forced launch still spends the memory, so it is still measured and
    # still reserved. Before that, a forced launch was invisible to the
    # next admission.
    admission: Admission | None = None
    places = False
    if body.autoStart is not False:
        admission, places = await _measure_launch(request, body)
        if admission.decision is AdmissionDecision.refuse and not force:
            raise _refused(admission)

    try:
        spec = state.add_runtime(body)
    except KeyError as e:
        raise _problem(
            code=status.HTTP_409_CONFLICT,
            slug="runtime-name-conflict",
            title="Name already in use",
            detail=f"Runtime {body.name!r} already exists.",
        ) from e
    except ValueError as e:
        raise _problem(
            code=status.HTTP_400_BAD_REQUEST,
            slug="invalid-runtime-spec",
            title="Invalid runtime spec",
            detail=str(e),
        ) from e

    # Runtime first, companion second: the runtime's port is assigned at
    # write time, so when the driver resolves `runtimeName` the answer
    # already exists whatever the engine's state.
    if spec.autoDriver is not False:
        try:
            await ensure_companion(state, _component_supervisor(request), spec)
        except CompanionConflict as e:  # pragma: no cover - checked above
            log.error("companion for %s: %s", spec.name, e)

    if supervisor is not None:
        if isinstance(supervisor, RuntimeSupervisor):
            if force:
                supervisor.force_launches.add(spec.name)
            else:
                supervisor.force_launches.discard(spec.name)
        supervisor.add_and_start(spec)
        # Last, and only once the start is actually scheduled: a
        # declaration that 409'd or 400'd above never promised anything,
        # so there is no failure path here that needs a release.
        _reserve(request, spec, admission, engine_places=places)
    return scrub_for_operations(request, _compose(spec, supervisor))


@router.get(
    "/v1/runtimes/{name}", response_model=Runtime, tags=["runtimes"], dependencies=_read_auth
)
async def get_runtime(
    request: Request,
    name: str,
    claims: Annotated[tokens.Claims, Depends(_read_gate)],
) -> Runtime:
    state: AgentState = request.app.state.agent_state
    spec = state.get_runtime_spec(name)
    if spec is None:
        raise _not_found(name)
    _saw_gateway(request, claims)
    return scrub_for_operations(request, _compose(spec, _supervisor(request)))


@router.patch(
    "/v1/runtimes/{name}",
    response_model=Runtime,
    tags=["runtimes"],
    dependencies=[*_models_auth, Depends(runtime_launch)],
)
async def update_runtime(request: Request, name: str, body: RuntimeSpec) -> Runtime:
    state: AgentState = request.app.state.agent_state
    supervisor = _supervisor(request)
    components = _component_supervisor(request)
    # Row 39 review B1, agent#57: preserve scrubbed owner env/extraArgs when
    # omitted or empty on an operations PATCH, then enforce owner checks.
    previous = state.get_runtime_spec(name)
    body = preserve_scrubbed_owner_fields(request, body, previous)
    await refresh_library_folders(request)
    refuse_owner_fields(request, body, previous, folders=folder_cache_for(request))

    if (reason := validate_spec(body, state.get_config)) is not None:
        raise _problem(
            code=status.HTTP_400_BAD_REQUEST,
            slug="invalid-runtime-spec",
            title="Invalid runtime spec",
            detail=reason,
        )
    await refresh_library_folders(request)
    require_library_folder(request, body.modelPath)
    previous = state.get_runtime_spec(name)
    if previous is None:
        raise _not_found(name)
    # Read before the change is written, from the same file, so the two are
    # comparable: what the engine was being started as, and what it will be.
    was = await asyncio.to_thread(started_as, request, previous)
    try:
        updated = state.update_runtime(name, body)
    except KeyError as e:
        raise _problem(
            code=status.HTTP_409_CONFLICT,
            slug="runtime-name-conflict",
            title="Name already in use",
            detail=f"Runtime {body.name!r} already exists.",
        ) from e
    except ValueError as e:
        raise _problem(
            code=status.HTTP_400_BAD_REQUEST,
            slug="invalid-runtime-spec",
            title="Invalid runtime spec",
            detail=str(e),
        ) from e
    if updated is None:
        raise _not_found(name)

    # The companion follows the declaration: gone with a rename or an
    # opt-out, re-targeted when the alias moved, created when opted in.
    if previous.autoDriver is not False and (
        updated.name != previous.name or updated.autoDriver is False
    ):
        await remove_companion(state, components, previous.name)
    if updated.autoDriver is not False:
        driver_before = state.get_topology_entry(companion_name(updated.name))
        try:
            await ensure_companion(state, components, updated)
        except CompanionConflict as e:
            raise _problem(
                code=status.HTTP_409_CONFLICT,
                slug="companion-name-conflict",
                title="Companion driver name already in use",
                detail=str(e),
            ) from e
        # A runtime that will start as something else gets a driver that asks
        # again: the one it has learned, by trying, what the engine was
        # (`started_as`) and would go on saying it.
        if (
            driver_before is not None
            and components is not None
            and was != await asyncio.to_thread(started_as, request, updated)
        ):
            log.info(
                "runtime %s will start as something else; restarting its driver to ask again",
                updated.name,
            )
            await components.restart(companion_name(updated.name))

    # Every field on a RuntimeSpec is baked into the argv at spawn time —
    # there is no way to re-flag a live llama-server — so any change
    # restarts the engine. The response reports the post-restart state,
    # normally `starting` or `loading` rather than `ready`.
    if supervisor is not None:
        # The reservation is deliberately NOT released here. A PATCH
        # restarts the engine, so the runtime is about to take memory
        # again; the standing promise is stale in size and right in
        # kind, and dropping it would reopen the defect for exactly as
        # long as the restart takes.
        # Row 15: an edit keeps the conversations the engine holds; the next launch reads
        # them back when nothing that shapes them changed.
        await supervisor.remove_and_stop(name, keep_conversations=True)
        supervisor.add_and_start(updated)
    return scrub_for_operations(request, _compose(updated, supervisor))


@router.delete("/v1/runtimes/{name}", status_code=204, tags=["runtimes"], dependencies=_models_auth)
async def delete_runtime(request: Request, name: str) -> Response:
    state: AgentState = request.app.state.agent_state
    supervisor = _supervisor(request)
    if state.get_runtime_spec(name) is None:
        raise _not_found(name)
    if supervisor is not None:
        await supervisor.remove_and_stop(name)
    # The companion goes with its runtime; the model file is never
    # touched. Removing a runtime un-declares a way of serving a model;
    # it does not delete anything the user owns.
    await remove_companion(state, _component_supervisor(request), name)
    state.remove_runtime(name)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/v1/runtimes/{name}/restart",
    response_model=RestartResult,
    status_code=202,
    tags=["runtimes"],
    dependencies=[*_models_auth, Depends(runtime_launch)],
)
async def restart_runtime(request: Request, name: str) -> RestartResult:
    state: AgentState = request.app.state.agent_state
    spec = state.get_runtime_spec(name)
    if spec is None:
        raise _not_found(name)
    # A restart is a launch: it opens the model through the Library's
    # folders as they are now, which is usually why someone pressed it.
    await refresh_library_folders(request)
    supervisor = _supervisor(request)
    if supervisor is not None and not await supervisor.restart(name):
        # Nothing was supervised under that name — it is stopped or was
        # given up on. Start it: a Restart button that no-ops on a stopped
        # engine is a worse answer than just bringing it back.
        supervisor.add_and_start(spec)
    return RestartResult(
        scheduled=True,
        delayMs=0,
        message=(
            f"Sent terminate to engine runtime {name!r}; it will respawn shortly. "
            f"The model load is paid again, so expect `loading` before `ready`."
        ),
    )


@router.post(
    "/v1/runtimes/{name}/stop",
    response_model=RestartResult,
    status_code=202,
    tags=["runtimes"],
    dependencies=_lifecycle_auth,
)
async def stop_runtime(
    request: Request, name: str, body: StopRequest | None = None
) -> RestartResult:
    state: AgentState = request.app.state.agent_state
    if state.get_runtime_spec(name) is None:
        raise _not_found(name)
    reason = body.reason if body is not None and body.reason is not None else StopReason.operator
    if reason is StopReason.paused:
        # Pause's alone (row 35): a stop that names it is a person's stop.
        reason = StopReason.operator
    supervisor = _supervisor(request)
    if supervisor is not None:
        await supervisor.stop_one(name, reason=reason)
    return RestartResult(
        scheduled=True,
        delayMs=0,
        message=(
            f"Engine runtime {name!r} stopped ({reason.value}) and left declared; its GPU "
            f"memory is released. POST .../start to bring it back."
        ),
    )


# --------------------------------------------------------------------------- #
# Drains (row 13)
# --------------------------------------------------------------------------- #


def _drain_problem(exc: runtime_drain.DrainError) -> HTTPException:
    return _problem(code=exc.status, slug="runtime-drain", title="Runtime drain", detail=str(exc))


@router.post(
    "/v1/runtimes/{name}/drain",
    response_model=RuntimeDrain,
    response_model_exclude_none=True,
    status_code=202,
    tags=["runtimes"],
    dependencies=_lifecycle_auth,
)
async def drain_runtime(
    request: Request, name: str, body: RuntimeDrainRequest | None = None
) -> RuntimeDrain:
    """Take a running engine out of routing and let its answers finish. The
    agent holds the drain; every gateway obeys it (`runtime_drain`)."""
    state: AgentState = request.app.state.agent_state
    if state.get_runtime_spec(name) is None:
        raise _not_found(name)
    try:
        return runtime_drain.of(request.app).start(name, body)
    except runtime_drain.DrainError as exc:
        raise _drain_problem(exc) from exc


@router.delete(
    "/v1/runtimes/{name}/drain",
    response_model=RuntimeDrain,
    response_model_exclude_none=True,
    tags=["runtimes"],
    dependencies=_lifecycle_auth,
)
async def cancel_runtime_drain(request: Request, name: str) -> RuntimeDrain:
    state: AgentState = request.app.state.agent_state
    if state.get_runtime_spec(name) is None:
        raise _not_found(name)
    try:
        return await runtime_drain.of(request.app).cancel(name)
    except runtime_drain.DrainError as exc:
        raise _drain_problem(exc) from exc


@router.post(
    "/v1/runtimes/{name}/drain/report",
    response_model=RuntimeDrain,
    response_model_exclude_none=True,
    tags=["runtimes"],
)
async def report_runtime_drain(
    request: Request,
    name: str,
    body: RuntimeDrainReport,
    claims: Annotated[tokens.Claims, Depends(require_gateway)],
) -> RuntimeDrain:
    """A gateway's own count for a runtime with an open drain. The reporter is
    the token's issuer: a `gateway` token this machine minted, or one from a
    machine the trust bundle grants `gateway` (`require_gateway`)."""
    state: AgentState = request.app.state.agent_state
    if state.get_runtime_spec(name) is None:
        raise _not_found(name)
    try:
        return runtime_drain.of(request.app).report(name, claims.iss, body)
    except runtime_drain.DrainError as exc:
        raise _drain_problem(exc) from exc


@router.post(
    "/v1/runtimes/{name}/start",
    response_model=RestartResult,
    status_code=202,
    tags=["runtimes"],
    dependencies=[*_lifecycle_auth, Depends(runtime_launch)],
)
async def start_runtime(
    request: Request,
    name: str,
    force: bool = Query(default=False),
) -> RestartResult:
    return await start_declared_runtime(request, name, force=force)


async def start_declared_runtime(
    request: RuntimeContext, name: str, *, force: bool = False
) -> RestartResult:
    state: AgentState = request.app.state.agent_state
    spec = state.get_runtime_spec(name)
    if spec is None:
        raise _not_found(name)
    supervisor = _supervisor(request)
    already = supervisor is not None and supervisor.is_running(name)
    admission: Admission | None = None
    places = False
    if not already:
        # Where a runtime declared with `autoStart: false` meets
        # admission — it was not measured at declaration because it was
        # not being launched then. Measured under `force` too, because
        # the reservation comes off this number.
        admission, places = await _measure_launch(request, spec)
        if admission.decision is AdmissionDecision.refuse and not force:
            raise _refused(admission)
    if supervisor is not None and not already:
        if isinstance(supervisor, RuntimeSupervisor):
            if force:
                supervisor.force_launches.add(name)
            else:
                supervisor.force_launches.discard(name)
        # `autoStart: false` means "don't start at boot", not "never
        # start" — an explicit start overrides it for this session.
        supervisor.add_and_start(spec.model_copy(update={"autoStart": True}))
        _reserve(request, spec, admission, engine_places=places)
    return RestartResult(
        # `scheduled` reports whether this call caused a start, so an
        # idempotent second press is distinguishable from the first.
        scheduled=not already,
        delayMs=0,
        message=(
            f"Engine runtime {name!r} was already running; nothing to do."
            if already
            else f"Start scheduled for engine runtime {name!r}."
        ),
    )


@router.put(
    "/v1/runtimes/{name}/auto-start",
    response_model=Runtime,
    tags=["runtimes"],
    dependencies=_models_auth,
)
async def set_runtime_auto_start(request: Request, name: str, body: RuntimeAutoStart) -> Runtime:
    """`autoStart` alone, and no restart (agent#11).

    `PATCH` replaces the whole declaration and restarts the engine,
    because every other field is on its command line. This one is read
    only at boot, so a running engine keeps running and a stopped one
    stays stopped.
    """
    state: AgentState = request.app.state.agent_state
    updated = state.set_runtime_auto_start(name, body.autoStart)
    if updated is None:
        raise _not_found(name)
    return scrub_for_operations(request, _compose(updated, _supervisor(request)))


@router.post(
    "/v1/model-copies/clear",
    response_model=ModelCopyClearResult,
    tags=["runtimes"],
    dependencies=_write_auth,
)
async def clear_model_copies(request: Request) -> ModelCopyClearResult:
    """Delete this node's local copies of its models.

    Operator-only: it deletes files on this host. Deleting nothing is a
    success -- a node with copying switched off answers with two empty
    lists rather than an error, because "there was nothing to clear" is
    the honest answer to "clear this".

    It stops nothing and switches nothing off. A copy a runtime is using
    is reported in `skipped`, and the copies come back the next time
    those runtimes start, which is what the operator asked for by
    leaving the toggle on.
    """
    supervisor = _supervisor(request)
    if supervisor is None:
        return ModelCopyClearResult(deleted=[], bytesFreed=0, skipped=[])
    result = await asyncio.to_thread(supervisor.clear_copies)
    return ModelCopyClearResult(
        deleted=result.deleted,
        bytesFreed=result.bytes_freed,
        skipped=[
            ModelCopySkipped(path=s.path, runtime=s.runtime, reason=s.reason)
            for s in result.skipped
        ],
    )


@router.get(
    "/v1/prompt-cache",
    response_model=PromptCacheOnDisk,
    tags=["runtimes"],
    dependencies=_write_auth,
)
async def get_prompt_cache_on_disk(request: Request) -> PromptCacheOnDisk:
    """Row 15: what this machine keeps of its engines' prompt caches on disk.

    Counts, sizes and dates only: the files are copies of people's chats, and no route
    reads them. Operator-only, like the folder it names."""
    supervisor = _supervisor(request)
    root = supervisor.prompt_cache_root if supervisor is not None else None
    state: AgentState = request.app.state.agent_state
    settings = disk_prompt_cache.settings_from_config(state.get_config)
    names = [spec.name for spec in state.list_runtime_specs()]
    found = await asyncio.to_thread(disk_prompt_cache.usage, root, names)
    return PromptCacheOnDisk(
        enabled=settings.enabled,
        days=settings.days,
        capBytes=settings.cap_bytes,
        bytes=found.bytes,
        conversations=found.conversations,
        oldest=found.oldest,
        newest=found.newest,
        folder=str(root) if root is not None else None,
        runtimes=[
            PromptCacheOnDiskRuntime(runtime=name, conversations=count, bytes=size)
            for name, (count, size) in sorted(found.by_runtime.items())
        ],
    )


@router.delete(
    "/v1/prompt-cache",
    response_model=PromptCacheOnDiskCleared,
    tags=["runtimes"],
    dependencies=_write_auth,
)
async def clear_prompt_cache_on_disk(request: Request) -> PromptCacheOnDiskCleared:
    """Row 15: delete every saved conversation. Stops nothing and switches nothing off."""
    supervisor = _supervisor(request)
    root = supervisor.prompt_cache_root if supervisor is not None else None
    cleared = await asyncio.to_thread(disk_prompt_cache.clear, root)
    return PromptCacheOnDiskCleared(
        conversations=cleared.conversations,
        bytesFreed=cleared.bytes_freed,
        notDeleted=cleared.not_deleted,
        reason=cleared.reason,
    )
