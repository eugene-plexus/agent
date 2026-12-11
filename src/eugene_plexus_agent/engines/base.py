"""What an engine adapter has to know.

Two kinds of engine knowledge exist in Eugene Plexus and they live in
different components. How to **start** an engine — argv, working
directory, readiness semantics, which flags are worth exposing — is here,
in the supervisor. How to **talk to** one — the wire protocol — lives in
the inference-driver. Nobody imports anybody; the split is the reason
there is no shared engine library.

An adapter is deliberately the *only* way an engine becomes supported.
`RuntimeSpec` carries intent (this engine, this model, these flags) and
never a command line, so without an adapter there is nothing that knows
how to launch a thing or when it has finished loading.

M4 added a second engine and, with it, the discovery that the readiness
outcomes below had been written in the first engine's mechanism rather
than by what they mean. They are defined by meaning now — see
`NotAnswering`, `Loading` and `interpret_readiness`.
"""

from __future__ import annotations

import abc
import itertools
import logging
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from .. import disk_prompt_cache
from .._generated.models import (
    ConfigSchema,
    EngineFitModel,
    EngineKind,
    EngineRecipe,
    HostAccelerator,
    ManualInstall,
    ModelFormat,
    ModelRequirement,
    Origin,
    Policy,
    PreparationVisionMode,
    PythonEngine,
    RuntimeCapabilities,
    RuntimeMode,
    RuntimePromptCache,
    RuntimeSpec,
    RuntimeSpeculation,
    SupportedModel,
)
from .._http import shared_internal_client
from ..preparation import PreparationError, Recipe
from .acquisition import (
    AcquisitionPlan,
    GitHubReleases,
    ManagedStore,
    Release,
    Unavailable,
    engine_root,
)
from .devices import DevicesReader

if TYPE_CHECKING:
    from ..exec_trust import Verdict

log = logging.getLogger(__name__)

# How many builds back `plan_latest` looks for one that carries this host's
# assets: about a day of upstream's cadence, so an upload still in progress
# (under an hour) and a CI job failing one variant for a day both still find
# the last build that has it. A host that finds nothing in a day is told the
# newest build's own reason. **Measured 2026-10-03 on llama.cpp: 20.9 builds
# a day** (the newest hundred spanned 114.9 hours). It was 8 when upstream
# published "several a day", which is about nine hours now. stable-diffusion.cpp
# publishes one to three a day (2026-12-08), so the same depth is about a week
# there. Re-measure if a cadence changes again.
FALLBACK_BUILDS = 24


def probe_client() -> httpx.AsyncClient:
    """The one HTTP client every engine readiness probe shares.

    **The readiness loop is the hottest path in this process**: every
    2 s, per ready runtime, each adapter probes `/health` and then reads
    capabilities back. Those used to be two fresh `httpx.AsyncClient()`
    objects, and constructing one parses certifi's PEM bundle -- 104 ms
    of *synchronous* CPU, measured on the Python both installers
    provision -- on the event loop that also serves the UI and the
    browser proxy. Four resident runtimes spent ~0.84 s of every 2 s
    blocking, which is why the console felt slow with models loaded.

    One client, no `base_url` (the probes pass absolute URLs), no proxy
    (an engine is always on this machine, and the Windows logon task
    inherits the user's `HTTP_PROXY`). Each probe passes its own
    `timeout=`. Closed by the app lifespan through `aclose_shared()`.
    """
    return shared_internal_client("engine-probe")


@dataclass(frozen=True)
class DiscoveredBinary:
    """Where an engine's executable came from, and what it says it is."""

    path: Path
    origin: Origin
    version: str | None = None
    #: For a Python-package engine, the environment the console script
    #: belongs to. None for a self-contained binary such as llama-server.
    python: PythonEngine | None = None


@dataclass(frozen=True)
class PreparedFacts:
    """What an engine's adapter reads off its own entry file (LS7, B22
    replaced and B26): the facts a provenance file records, with paths as
    this node reaches them. Each is None when the file does not say."""

    #: The source model's first file, as this node reaches it.
    source_file: Path | None = None
    #: Where the source model came from on a hub, when it is on the engine's list.
    repo_id: str | None = None
    hub_file: str | None = None
    title: str | None = None
    architecture: str | None = None
    quantization: str | None = None
    context_length: int | None = None
    mode: str | None = None
    #: Every file the model is made of beside its source model and the
    #: provenance file, the entry first: (path, shared with the engine's
    #: other models in that folder).
    files: tuple[tuple[Path, bool], ...] = ()


class PreparedInspectError(ValueError):
    """An entry file the adapter cannot read as one its engine prepared, and why."""


def version_tuple(version: str | None) -> tuple[int, ...] | None:
    """`v0.1.38` as (0, 1, 38); None when it has no numbers to compare."""
    if not version:
        return None
    parts = []
    for piece in version.strip().lstrip("vV").split("."):
        digits = "".join(itertools.takewhile(str.isdigit, piece))
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or None


def with_engine_version(
    models: Sequence[SupportedModel], installed: str | None
) -> list[SupportedModel]:
    """Each model whose preparation needs a newer engine than the one
    installed says so (`engineTooOld`, LS7 B30): the node that reports the
    list judges its own install, so two nodes on different versions answer
    differently, and the console names the node to update."""
    have = version_tuple(installed)
    out = []
    for model in models:
        prep = model.preparation
        need = version_tuple(prep.minEngineVersion) if prep is not None else None
        if prep is not None and have is not None and need is not None and have < need:
            prep = prep.model_copy(update={"engineTooOld": installed})
            model = model.model_copy(update={"preparation": prep})
        out.append(model)
    return out


class EngineUnavailableError(Exception):
    """No usable binary for this engine on this host.

    Raised by `resolve_binary` and `discover`, and turned into a
    `SpawnPlanError` by the planner — a declared runtime whose engine is
    missing is a crash, not a silently-skipped entry.
    """


class UntrustedBinaryError(EngineUnavailableError):
    """A program Eugene's own account will not run (row 8, `exec_trust`).
    `path` is the path as it was named, so a runtime can say which of its
    settings to change; `verdict` is the check's, which says whether an
    owner can approve it (part 8c)."""

    def __init__(self, message: str, path: str, verdict: Verdict | None = None) -> None:
        super().__init__(message)
        self.path = path
        self.verdict = verdict


@dataclass(frozen=True)
class NotAnswering:
    """We have no readiness information about the engine.

    Defined by what it means, not by how any one engine reports it: *the
    process is not yet serving, and nothing tells us why.* For an engine
    that answers HTTP while it loads (llama-server) this is only the
    moments before its socket is up. For one that does not (vLLM binds
    its port and answers nothing until the model is resident) a bare
    connection failure is turned into `Loading` by the supervisor, which
    holds the process handle and so knows the child is alive — see
    `interpret_readiness`. This outcome therefore survives only where
    genuinely nothing is known.

    `reached` separates "the port refused or timed out" (False) from
    "something answered, just not with a readiness we can vouch for"
    (True). Only the first can be a silent load. A 503 from a listening
    server is information, and must not be read as silence.
    """

    detail: str | None = None
    reached: bool = False


@dataclass(frozen=True)
class Loading:
    """The engine is alive and working, and is not servable yet.

    Its own outcome rather than folded into `NotAnswering` because the
    two need different operator responses: a large model can sit here
    for minutes and that is fine, whereas an endpoint that never answers
    at all is usually wrong argv or a claimed port.

    How this is *observed* is per-engine, and that is most of why
    readiness is per-adapter. llama-server says so itself, answering
    `/health` with 503 and a loading status. vLLM says nothing — for it,
    "the process is alive and nothing answers" *is* this state, because
    there is nothing else it could be, and only the supervisor can say
    so because only the supervisor has the pid.

    `past_budget` is set when a silent load has outrun the adapter's
    `startup_budget_seconds`. The state stays `loading` — a live, silent
    process is still loading as far as anyone can tell — but the
    operator gets the elapsed time and a pointer at the captured output,
    which is how "working on it" stays separable from "wedged" for an
    engine that will not narrate the difference.
    """

    detail: str | None = None
    past_budget: bool = False


@dataclass(frozen=True)
class Ready:
    """Model loaded and serving. The only state the gateway routes to."""

    capabilities: RuntimeCapabilities | None = None
    version: str | None = None
    chat_template: str | None = None


# A sum type, not a hierarchy: there are exactly three answers to "is it
# serving yet", callers match on them, and nothing is shared between them
# worth inheriting.
Readiness = NotAnswering | Loading | Ready


class EngineAdapter(abc.ABC):
    """One engine's start-and-observe knowledge."""

    #: Which `EngineKind` this adapter implements.
    kind: EngineKind

    #: Executable name looked for on PATH when no explicit binary is set.
    binary_name: str

    #: On-disk model formats this engine can load. A property of the
    #: engine, not of this host — it does not change with availability.
    #:
    #: The engine half of a join the UI performs: the library reports
    #: what format each model *is*, this reports what each engine can
    #: *load*, and between them the UI can grey out a launch button and
    #: name the missing engine instead of offering one that fails.
    #:
    #: It lives here because engine knowledge lives here. Putting format
    #: support on the library would give the library a copy of it, and
    #: the copy would be the one that went stale.
    model_formats: tuple[ModelFormat, ...]

    #: What this engine loads, as data the library judges
    #: (`POST /v1/eligibility`; library-sources-and-engines.md, LS1).
    #: Finer than `model_formats`, a summary of the formats this engine loads
    #: as they are (Home reads it); judging uses `accepts`. It is the formats
    #: of the requirements that need no preparation (a test holds the two
    #: together).
    accepts: tuple[ModelRequirement, ...] = ()

    #: The models this adapter publishes as supported (LS4, design §4.4):
    #: named files on a hub at a pinned revision, read off the engine's own
    #: setup. Empty for an engine that loads whatever its requirements
    #: accept. Discover lists them as a source of their own.
    supported_models: tuple[SupportedModel, ...] = ()

    #: How this engine uses memory (LS6, Troy's L11: `EngineDescriptor.fit`),
    #: declared beside `accepts`. None: the engine has no fit model, so its
    #: fit is *not estimated* and admission admits on faith.
    fit_model: EngineFitModel | None = None

    def prepared_files(self, provenance: Path) -> list[Path] | None:
        """Every file a model this engine prepared is made of, as this node
        reaches them: the provenance file, the engine's own entry file and
        every file that names (LS7, agent#12), so a node's copy carries the
        whole set. None: the engine prepares nothing, or the set cannot be
        read, and the model runs from where it is."""
        return None

    def inspect_prepared(self, entry: Path) -> PreparedFacts:
        """What a model this engine prepared is, read off its entry file as
        this node reaches it (LS7): the source model it names, the context
        it was prepared for, how the engine runs it and every file it is
        made of. Raises `PreparedInspectError` naming why it cannot."""
        raise PreparedInspectError(f"{self.kind.value} prepares no models of its own")

    def fit_model_here(self, devices: DevicesReader) -> EngineFitModel | None:
        """`fit_model` as this node reports it: an engine whose fit is its
        own table fills it in for this node's memory (Strata, LS6).
        `devices` reads this node's devices, once, only if asked."""
        return self.fit_model

    def accepts_for(self, found: DiscoveredBinary | None) -> tuple[ModelRequirement, ...]:
        """What this engine loads as `found` (None: not installed) reports it.

        `accepts` for every engine whose rules are not its build's; llama.cpp's
        architectures are (LS2)."""
        return self.accepts

    def recipes_for(self, found: DiscoveredBinary | None) -> list[EngineRecipe]:
        """The model recipes the installed build `found` declares (row
        67a-2): stable-diffusion.cpp's, read from its source at its tag.
        None for every other engine."""
        return []

    def supported_models_here(self) -> tuple[SupportedModel, ...]:
        """`supported_models` as this node reports them: an engine whose
        preparation depends on the node fills that in (Strata's disk, by
        this node's RAM; LS5)."""
        return self.supported_models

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
        """Plan preparing `model`, in the Library folder `folder` (both as
        this node reaches them), with the engine's own tools (LS5); or say,
        in a `PreparationError`, why it cannot start. The recipe writes only
        into `work`, this node's folder standing for `folder` (LS10): the
        library writes the result into the Library folder. `source_path` is
        the model as the library spells it. An engine that prepares nothing
        says so."""
        raise PreparationError(f"{self.kind.value} prepares no models")

    #: Whether the engine answers HTTP while its model loads.
    #:
    #: llama-server does: 503 plus a loading status from the moment its
    #: socket is up. vLLM does not: it binds its port before loading, on
    #: purpose, and does not `listen()` until the model is resident, so
    #: for minutes it is indistinguishable over the network from a dead
    #: process. For an adapter that sets this False, the supervisor
    #: reads "process alive, connection refused" as `Loading` — see
    #: `interpret_readiness`.
    answers_while_loading: bool = True

    #: How long a silent load may run before the supervisor flags it,
    #: in seconds. None means never. Only meaningful when
    #: `answers_while_loading` is False; an engine that narrates its own
    #: load does not need us to guess at its budget. The flagged state is
    #: still `loading` — see `Loading.past_budget`.
    startup_budget_seconds: float | None = None

    #: Row 67a-4: whether the engine's model reaches memory only at its first
    #: piece of work. Such an engine answers its readiness route at once, so
    #: the supervisor runs `warm_up` once per process after that answer and
    #: reports `loading` until it succeeds; a failure is a failed start.
    warms_up: bool = False
    #: What `loading` says while the warm-up runs.
    warm_up_detail: str = "the engine is doing its first piece of work"

    #: Whether we install this engine (`managed`: fetch, verify, retain
    #: builds) or only discover what the operator installed (`manual`).
    #: A property of the engine, not of this host: llama.cpp ships
    #: verifiable release assets; vLLM's unit of installation is a Python
    #: environment, which is not something we can fetch and hash.
    install_policy: Policy = Policy.managed

    #: Agent config key holding an install-wide path to this engine's
    #: executable (`vllmBinary`), or None. Exists for engines we never
    #: manage: without it an operator with a perfectly good venv reads
    #: as `available: false` unless they put it on PATH or repeat the
    #: path on every runtime. The *caller* reads the key — config lives
    #: in `AgentState` and an adapter is a stateless singleton — and
    #: passes the value in as `configured`.
    configured_binary_key: str | None = None

    #: Limited integration/support, independent of hardware test status.
    #: A successful hardware test does not automatically clear this badge.
    experimental: bool = False

    # --- discovery --------------------------------------------------------

    def resolve_binary(
        self, spec: RuntimeSpec, *, configured: str | None = None
    ) -> DiscoveredBinary:
        """Find the executable to launch for this runtime.

        Precedence is deliberate: an explicit `binary` on the runtime
        wins over anything discovered, because an operator who built
        llama.cpp themselves for one model should not have that choice
        silently overridden. Below that, `configured` is the install-wide
        path from the agent's own config, then a managed build, then
        PATH — see `discover`.
        """
        if spec.binary:
            path = Path(spec.binary)
            if not path.is_file():
                raise EngineUnavailableError(
                    f"binary {spec.binary!r} set on runtime {spec.name!r} does not exist"
                )
            return self.describe(path, Origin.configured)

        found = self.discover(configured=configured)
        if found is None:
            raise EngineUnavailableError(self._nothing_found_message())
        if found.origin is Origin.managed:
            # Row 13: the build this runtime starts from, which is the build in
            # use unless it is held on another (R13-CHECK-2) or a rollout moved
            # it ahead.
            own = self.managed_store().current(runtime=spec.name)
            if own is not None and own.version != found.version:
                return DiscoveredBinary(
                    path=self.trusted(own.binary), origin=Origin.managed, version=own.version
                )
        return found

    def _nothing_found_message(self) -> str:
        if self.install_policy is Policy.manual:
            return (
                f"no {self.binary_name!r} found for engine {self.kind.value!r} — set "
                f"`{self.configured_binary_key}` in the agent config to the console "
                f"script inside the environment where you installed it, set `binary` "
                f"on the runtime, or put it on PATH. GET /v1/engines carries the "
                f"install command for this host under `acquisition.manualInstall`"
            )
        return (
            f"no {self.binary_name!r} found for engine {self.kind.value!r} — install "
            f"one with POST /v1/engines/{self.kind.value}/install, set `binary` on "
            f"the runtime, or put it on PATH"
        )

    def managed_store(self) -> ManagedStore:
        """Where builds this install fetched for itself live."""
        return ManagedStore(engine_root(), self.kind)

    def discover(self, *, configured: str | None = None) -> DiscoveredBinary | None:
        """Look for a usable binary without a specific runtime in hand.

        Backs `GET /v1/engines`, which the UI reads to decide whether to
        offer the "add a runtime" form at all.

        Precedence: `configured` (the install-wide path from the agent's
        config), then a managed build, then PATH. A configured path that
        does not exist is an error rather than a fallback, for the same
        reason a runtime's missing `binary` is: the operator said where
        the engine is, and quietly using a different one would run
        something they did not choose.

        A managed build beats one on PATH. The operator asked us to
        manage this engine, so a stray `llama-server` that happens to be
        on PATH — an old system package, something another tool
        installed — must not quietly win over the build we fetched and
        verified. An explicit `binary` on a runtime still beats all of
        these; see `resolve_binary`.

        The managed build is the one **in use** (row 13), not the newest
        on disk: an install stages its build until a rollout moves to it.
        """
        if configured:
            path = Path(configured).expanduser()
            if not path.is_file():
                raise EngineUnavailableError(
                    f"`{self.configured_binary_key or 'configured binary'}` points at "
                    f"{configured}, which does not exist"
                )
            return self.describe(path, Origin.configured)

        managed = self.managed_store().current()
        if managed is not None:
            binary = self.trusted(managed.binary)
            return DiscoveredBinary(
                path=binary,
                origin=Origin.managed,
                # The recorded build number, not a re-probe: it came off
                # the release we installed, and spawning the binary on
                # every /v1/engines call to re-learn it would be silly.
                version=managed.version,
            )

        which = shutil.which(self.binary_name)
        if which is None:
            return None
        return self.describe(Path(which), Origin.path)

    def describe(self, path: Path, origin: Origin) -> DiscoveredBinary:
        """Turn a path we decided to use into a `DiscoveredBinary`.

        The one place a found executable gets inspected, so an adapter
        that learns more than a version from it (a Python engine reads
        its whole environment) overrides this rather than every caller.
        Every override starts with `path = self.trusted(path)`.
        """
        path = self.trusted(path)
        return DiscoveredBinary(path=path, origin=origin, version=self.probe_version(path))

    def trusted(self, path: Path) -> Path:
        """In Eugene's own account, the path to execute: resolved, every
        folder on the way and the interpreter of a script checked, so a
        program anyone else can change is never run, not even for its
        version, and nothing but the checked file runs (row 8,
        `exec_trust`). Outside it, PATH as given."""
        from .. import exec_trust

        try:
            return exec_trust.trusted_program(path)
        except exec_trust.Untrusted as e:
            raise UntrustedBinaryError(str(e), str(path), e.verdict) from e

    def probe_version(self, binary: Path) -> str | None:
        """Ask the binary what it is. None when it won't say.

        Worth having even though nothing depends on it: "which build am I
        actually running" is the first question when a flag that used to
        work stops working after an upgrade.
        """
        return None

    def manual_install(self, host: HostAccelerator) -> ManualInstall | None:
        """How the operator installs this engine themselves, for this host.

        Only a `manual` engine answers. The point is that "we do not
        install this one" stays an answer the operator can act on: a
        refusal that names the exact command is a different product from
        one that says no.
        """
        return None

    # --- acquisition from upstream's releases ------------------------------
    #
    # Row 67a: the hook that replaced `runtimes.py`'s hand dispatch on the
    # llama.cpp adapter. An engine Eugene installs from release assets sets
    # `releases` and answers `builds` and `plan_acquisition`; everything else
    # here (the newest build that carries this host's asset, a pinned build,
    # the expert's menu) is the same for every such engine.

    #: Where this engine's builds are published, or None for an engine this
    #: build does not install from release assets.
    releases: GitHubReleases | None = None

    def builds(self, *, force: bool = False) -> list[Release]:
        """Upstream's builds that carry any asset, newest first."""
        return []

    def latest_release(self, *, force: bool = False) -> Release | None:
        """The newest build that carries any asset: what `latestVersion`
        reports. Not necessarily the one an install fetches: that is the
        newest build that carries **this host's** assets, `plan_latest`."""
        builds = self.builds(force=force)
        return builds[0] if builds else None

    def no_release_list_reason(self) -> str:
        """Why there is no build to offer, when the list itself came back
        empty: GitHub never answered (and what happened instead), or it
        answered and no build it listed carries a download."""
        name = self.binary_name
        fallback = f"Or set `binary` on the runtime to a {name} you already have."
        failure = self.releases.last_failure if self.releases is not None else None
        if failure is not None:
            return (
                f"could not get the list of {name} builds from GitHub: "
                f"{failure.sentence()} {fallback}"
            )
        return (
            f"GitHub's list of {name} builds has no build with downloads in it "
            f"right now. Try again in an hour. {fallback}"
        )

    def plan_acquisition(
        self, host: HostAccelerator, release: Release, *, variant: str | None = None
    ) -> AcquisitionPlan | Unavailable:
        """Which assets to fetch for this host from ONE release, or why not.

        A refusal derived from this release's assets is `release_bound`, so
        `plan_latest` looks at the build before it; one about the host is not.
        """
        return Unavailable(
            reason=f"engine {self.kind.value!r} has no managed-install support in this build"
        )

    def alternatives(self, host: HostAccelerator, release: Release) -> list[str]:
        """Every build `release` publishes for this OS and CPU: the expert's
        menu (`EngineInstallRequest.variant`), read off the release."""
        return []

    def plan_latest(
        self, host: HostAccelerator, *, force: bool = False, variant: str | None = None
    ) -> AcquisitionPlan | Unavailable:
        """The newest build this host can actually be given.

        Plans against the newest build first and, when the only obstacle is
        an asset that build does not (yet) carry, steps back to the next
        older one, at most `FALLBACK_BUILDS` deep. Found live on llama.cpp
        2026-09-15: a release mid-upload carried five of thirty-three assets,
        and "the newest build with assets" refused every host for as long as
        the upload took. A refusal about the **host** is returned from the
        newest build at once: no older build changes what the host is.
        """
        builds = self.builds(force=force)
        if not builds:
            return Unavailable(reason=self.no_release_list_reason())
        first: Unavailable | None = None
        for release in builds[:FALLBACK_BUILDS]:
            plan = self.plan_acquisition(host, release, variant=variant)
            if isinstance(plan, AcquisitionPlan):
                if release is not builds[0]:
                    log.info(
                        "%s: release %s has no %r asset yet (%d asset(s) up; upstream's CI "
                        "may still be uploading); using %s, the newest build that has one",
                        self.kind.value,
                        builds[0].version,
                        plan.variant,
                        len(builds[0].assets),
                        release.version,
                    )
                return plan
            if not plan.release_bound:
                return plan
            first = first or plan
        assert first is not None
        looked = min(len(builds), FALLBACK_BUILDS)
        return Unavailable(
            reason=(
                f"{first.reason} None of the {looked - 1} build(s) before it has one either."
                if looked > 1
                else first.reason
            ),
            release_bound=True,
        )

    def plan_build(
        self, host: HostAccelerator, version: str, *, variant: str | None = None
    ) -> AcquisitionPlan | Unavailable:
        """The assets of the build the expert pinned, or why not."""
        if self.releases is None:
            return self.plan_acquisition(host, Release(version, None, ()), variant=variant)
        listed = self.releases.list_releases()
        if not listed:
            # Not "that build is not recent": nothing is listed at all, and
            # the reason is the one the empty list carries.
            return Unavailable(reason=self.no_release_list_reason())
        release = next((r for r in listed if r.version == version), None)
        if release is None:
            return Unavailable(
                reason=(
                    f"build {version!r} is not among the recent releases of "
                    f"{self.binary_name}; only recent builds can be installed"
                )
            )
        return self.plan_acquisition(host, release, variant=variant)

    def acquisition_note(self, host: HostAccelerator, plan: AcquisitionPlan) -> str | None:
        """What the engine panel should say about the build chosen for this
        host, beside offering it: stable-diffusion.cpp on Linux with NVIDIA
        gets Vulkan, because upstream publishes no CUDA build there."""
        return None

    # --- launching --------------------------------------------------------

    def with_memory_budget(self, spec: RuntimeSpec, reserved_bytes: int | None) -> RuntimeSpec:
        """The spec this launch starts with, given what admission reserved for
        it (`reserved_bytes`, None when nothing was reserved). Row 67a:
        stable-diffusion.cpp is told the reservation as `--max-vram` so it
        offloads instead of failing; every other engine ignores it."""
        return spec

    @abc.abstractmethod
    def build_argv(self, spec: RuntimeSpec, binary: DiscoveredBinary, port: int) -> list[str]:
        """Turn declared intent into a command line.

        `port` is passed in already resolved rather than read off the
        spec, because the agent assigns one when the operator didn't
        pick it — with N runtimes nobody should be handing out port
        numbers by hand.

        The resolved model alias is always passed to the engine
        explicitly, never left to the engine's own default. vLLM's
        default served name is the `--model` argument verbatim, and we
        launch by absolute path — so leaving it unset would publish the
        operator's directory layout as an OpenAI model id.
        """

    def working_directory(self, spec: RuntimeSpec, binary: DiscoveredBinary) -> str | None:
        """Where to run the engine.

        Defaults to the binary's own directory: prebuilt llama.cpp
        releases ship their shared libraries alongside the executable and
        will not start from an unrelated cwd.
        """
        if spec.workingDirectory:
            return spec.workingDirectory
        return str(binary.path.parent)

    def default_env(self, spec: RuntimeSpec, binary: DiscoveredBinary) -> dict[str, str]:
        """Environment this adapter supplies as a *default* for its engine.

        Applied with `setdefault` semantics against the ambient
        environment and then overridden by `RuntimeSpec.env`, so an
        operator beats us at two levels: exporting the variable in the
        shell that starts the agent, or setting it on the runtime through
        the API or the UI. Whatever is injected is logged, because an
        environment variable nobody typed is exactly the kind of thing
        that makes a later bug report unreadable.

        This is for values an engine **cannot start without on the
        detected host**, not for tuning. A default that merely performs
        better is a decision belonging to the operator or to
        `ModelProfile`; a default that is the difference between running
        and not running is ours to supply, because the alternative is a
        working install that refuses to work for a reason only someone
        who reads upstream's source would find. See vLLM's for the two
        that qualify, and `docs/acceptance/m4-vllm-run.md` for the
        tracebacks they replace.
        """
        return {}

    def companion_overrides(self, spec: RuntimeSpec) -> dict[str, object]:
        """Managed companion-config keys this engine needs beyond the
        defaults — a different `provider`, a concurrency ceiling.

        Kev is why this exists: its companion speaks the System One
        protocol (`provider: systemone_custom`) and must advertise
        `decisionMaxConcurrent: 1`, because the pinned server holds one
        request at a time. Keys returned here must be members of
        `companions.MANAGED_KEYS`, or the merge would leave strays in an
        operator's file.
        """
        return {}

    def companion_secrets(self, spec: RuntimeSpec) -> dict[str, str]:
        """Companion-config fields to fill **only where they are empty**.

        Not managed keys: the agent never overwrites or clears them, so
        an operator's own value -- or one the driver has since sealed --
        stands. Kev is why this exists: a Kev started with `KEV_API_KEY`
        refuses the companion's requests without that bearer.
        """
        return {}

    def readiness_headers(self, spec: RuntimeSpec) -> dict[str, str]:
        """Headers the readiness probe must send to this runtime.

        Nothing, for every engine but one: a Kev started with
        `KEV_API_KEY` refuses `/v1/*` without its bearer. The supervisor
        passes these to `probe_readiness` only when there are some.
        """
        return {}

    def context_pool(
        self,
        capabilities: RuntimeCapabilities,
        argv: list[str],
        env: dict[str, str] | None,
    ) -> int | None:
        """The context this runtime's slots SHARE, or None (CB3).

        Only an engine whose slots draw on one pool can have prompts in
        flight outgrow it together; the gateway budgets against this.
        None is the honest default: an engine that does not say, or one
        whose slots each have their own context.
        """
        return None

    def accepts_mode(self, mode: RuntimeMode) -> bool:
        """Whether this engine can start a model as `mode` (MR3).

        Every engine starts a chat model, and `auto` is "whatever the file is":
        for an engine that cannot start a search model that is chat. Only an
        adapter that really adds the flags for an embedder or a reranker says yes
        to the rest, so a declaration for another engine is refused rather than
        started one way and reported another.
        """
        return mode in (RuntimeMode.auto, RuntimeMode.chat)

    def search_flags(self, argv: list[str], env: dict[str, str] | None) -> tuple[bool, bool] | None:
        """`(embeddings, reranking)` for the command line this runtime was started with.

        None for an engine that has no such notion, which leaves
        `RuntimeCapabilities.embeddings` as the engine reported it. The truth
        comes off the argv because that is the only record: llama-server's
        `/props` says nothing of its task (MR3).
        """
        return None

    def upstream_model_id(self, spec: RuntimeSpec) -> str | None:
        """What a companion driver must send this engine, when that is
        not the public alias — or None for an engine launched WITH the
        alias, which is every engine that has a served-name flag.

        Exists for `mlx_lm.server`'s shape of backend: no
        `--served-model-name`, so the only ids it resolves are its own
        `default_model` sentinel and the model's absolute path. The
        companion advertises the public alias as `modelId` and carries
        this value as `upstreamModelId`; the driver translates at the
        backend boundary and nowhere else.
        """
        return None

    def explain_exit(self, return_code: int, output_tail: str) -> str | None:
        """A better `lastError` than "exited with code N", or None.

        The supervisor keeps a bounded tail of the engine's own output
        and offers it here on a non-zero exit. An adapter that recognises
        a known failure signature returns a sentence naming the fix;
        anything else returns None and the generic message stands.

        Deliberately NOT a pre-launch refusal. The obvious design was to
        check the host's toolchain before spawning and refuse early, and
        it is wrong: a warm Triton cache runs vLLM with no C compiler on
        the host at all — measured, `CC=/nonexistent` and it served in
        19.9s — so refusing on a missing compiler would reject a launch
        that works, on any host that has run the engine once. Explaining
        a real failure cannot be a false refusal, which is the whole
        reason it reads output after the fact instead of probing before.
        """
        return None

    # --- observing --------------------------------------------------------

    @abc.abstractmethod
    async def probe_readiness(
        self,
        base_url: str,
        *,
        established: bool = False,
        headers: dict[str, str] | None = None,
    ) -> Readiness:
        """Ask a running engine whether it is serving yet.

        `headers` are this runtime's `readiness_headers`. Only an adapter
        whose `readiness_headers` can return any reads them (Kev); the
        others accept and ignore them, since nothing would be in them.

        A *network* observation only. It must not try to infer whether
        the process is alive — it cannot — and it must keep a short
        timeout: an engine that refuses connections for minutes turns a
        long timeout into a slow poll, not a better answer. The
        supervisor combines this with what it knows about the process in
        `interpret_readiness`.

        `established` is the supervisor saying *this same process has
        already been proved ready once* — keyed on the process's own
        restart marker, so a crash-and-respawn resets it. It exists for
        an engine whose only proof of residency has a real cost (MLX
        proves it by generating a token); such an adapter may downgrade
        to a cheap liveness read once established, because a resident
        model stays resident for the life of the process. Adapters whose
        probes are already cheap ignore it.
        """

    async def warm_up(self, base_url: str) -> str | None:
        """Row 67a-4: the engine's first piece of work, run once per process
        after it first answers (`warms_up`). None when it succeeded; else the
        failure, in the engine's own words. Never raises for an engine's
        answer. Engines that load before they answer do nothing here."""
        return None

    # --- configuring ------------------------------------------------------

    @abc.abstractmethod
    def flag_schema(self) -> ConfigSchema:
        """The **curated** flag surface, as a standard `ConfigSchema`.

        Curated, not complete. `llama-server` alone has hundreds of
        flags and a form exposing all of them is a form nobody can use;
        what belongs here is what a person actually turns. Everything
        omitted stays reachable through `RuntimeSpec.extraArgs`.

        Returning a `ConfigSchema` rather than something engine-shaped is
        what lets the generic config editor render engine flags with no
        engine-specific UI code.
        """

    def declaration_problem(self, spec: RuntimeSpec) -> str | None:
        """What is wrong with this declaration for this engine, beyond unknown
        flag keys, or None. Checked before anything runs."""
        return None

    def companion_files(self, spec: RuntimeSpec) -> tuple[str, ...]:
        """Files beside the model that this declaration also loads, as
        declared (SD1: a drafting companion). A node's own copy of the model
        carries them in their places."""
        return ()

    def speculation_view(self, spec: RuntimeSpec, argv: list[str]) -> RuntimeSpeculation | None:
        """Speculative decoding as this runtime was started with it (SD1)."""
        return None

    def prompt_cache_view(self, spec: RuntimeSpec, argv: list[str]) -> RuntimePromptCache | None:
        """The prompt cache this runtime was started with (row 9, PC7), from its command
        line; `argv` empty is a runtime that has not started yet, and the view is what the
        launch will pass. None for an engine with no such setting, and for a search model."""
        return None

    async def read_speculation(self, base_url: str) -> tuple[int | None, int | None] | None:
        """`(drafted, accepted)` token counters from the running engine."""
        return None

    #: Row 61: this engine loads a language model's LoRA adapters beside it
    #: (`RuntimeSpec.adapters`), each applied per request by its companion.
    loads_adapters: bool = False

    async def read_adapters(self, base_url: str) -> list[tuple[int, str]] | None:
        """Row 61: `(engine id, path)` of each adapter the running engine
        holds, in its own order; None when it cannot say."""
        return None

    async def read_load(self, base_url: str) -> int | None:
        """Requests occupying the running engine now, from every client of it
        (row 14, M4-LOAD). None when the engine has no such number or did not
        answer: an engine that says nothing is never reported as idle."""
        return None

    # --- the prompt cache on disk (row 15) ------------------------------------

    def with_disk_cache(
        self,
        spec: RuntimeSpec,
        argv: list[str],
        env: dict[str, str],
        binary: DiscoveredBinary,
        *,
        root: Path | None,
        settings: disk_prompt_cache.Settings,
    ) -> tuple[list[str], disk_prompt_cache.Launch | None]:
        """The command line with the folder this launch saves its conversations to, and
        what that means; `(argv, None)` for an engine that cannot save them."""
        return argv, None

    async def save_slots(
        self,
        base_url: str,
        filename_for: Callable[[int], str],
        *,
        budget: float,
        skip: Callable[[int, int, float], str | None] | None = None,
    ) -> disk_prompt_cache.SlotSaves:
        """Save each slot that ran a conversation and is not answering now."""
        return disk_prompt_cache.SlotSaves(saves=[], error=None)

    async def restore_slot(
        self, base_url: str, slot: int, filename: str, *, budget: float
    ) -> disk_prompt_cache.SlotRestore:
        """Read one saved conversation back into `slot`."""
        return disk_prompt_cache.SlotRestore(
            slot=slot, tokens=None, error="this engine cannot read one back", refused=False
        )

    def validate_flags(self, flags: dict[str, object]) -> list[str]:
        """Return the flag keys this adapter does not recognise.

        Callers reject on a non-empty result. A typo'd flag that silently
        vanishes is far worse than one that errors: the engine starts,
        behaves differently from what the operator asked for, and nothing
        says why.
        """
        known = {f.key for f in self.flag_schema().fields}
        return sorted(k for k in flags if k not in known)


def interpret_readiness(
    adapter: EngineAdapter,
    outcome: Readiness,
    *,
    process_alive: bool,
    elapsed_seconds: float | None,
) -> Readiness:
    """Combine a network probe with what the supervisor knows.

    The one rule M4 added: for an engine that does not answer while
    loading, **"the process is alive and nothing answers" is `Loading`.**
    It is not an inference or a guess — there is no other thing it could
    be — and it needs the process handle, which the supervisor has and a
    probe does not. That is the whole reason lifecycle adapters live in
    the supervisor rather than in the driver, which sees only the
    network and for which vLLM's entire load phase would look like a dead
    engine.

    Everything else passes through untouched: a probe that reached
    something (a 503, a 500) is information, not silence; an engine that
    narrates its own load never needs this; and a process that is not
    alive has nothing to be loading.

    Past the adapter's startup budget the answer is still `Loading`,
    flagged, with the elapsed time — the operator gets evidence, not a
    state machine that guesses "wedged" from a clock.

    Since the MLX port, a budget also bounds a *narrated* load: an
    adapter that returns `Loading` from its own probe and declares
    `startup_budget_seconds` gets the same flag past the same clock.
    Before that, the budget applied only to silent loads, so an engine
    that says "loading" forever — which is exactly what a wedged
    mlx_lm.server looks like, since nothing it serves can distinguish a
    stall — could never be flagged at all.
    """
    if isinstance(outcome, Loading) and not outcome.past_budget:
        budget = adapter.startup_budget_seconds
        if budget is not None and elapsed_seconds is not None and elapsed_seconds > budget:
            base_detail = outcome.detail or "the engine reports it is loading"
            return Loading(
                detail=(
                    f"{base_detail} — loading for {elapsed_seconds:.0f}s, past "
                    f"{adapter.kind.value}'s {budget:.0f}s startup budget; check the "
                    f"captured engine output for a stall."
                ),
                past_budget=True,
            )
    if (
        not isinstance(outcome, NotAnswering)
        or outcome.reached
        or adapter.answers_while_loading
        or not process_alive
    ):
        return outcome

    budget = adapter.startup_budget_seconds
    elapsed = f"{elapsed_seconds:.0f}s" if elapsed_seconds is not None else "an unknown time"
    past_budget = budget is not None and elapsed_seconds is not None and elapsed_seconds > budget
    if past_budget:
        assert budget is not None
        detail = (
            f"process alive for {elapsed} and still not answering; {adapter.kind.value}'s "
            f"startup budget is {budget:.0f}s. Still treated as loading — a live, silent "
            f"process cannot be anything else — but check the captured engine output "
            f"for a stall."
        )
    else:
        detail = (
            f"process alive, nothing answering yet ({elapsed}). {adapter.kind.value} "
            f"answers nothing until the model is resident, so this is the load."
        )
    return Loading(detail=detail, past_budget=past_budget)


#: A prepared model's provenance file, `<name>.eugene-prepared.json` (LS3).
PREPARED_SUFFIX = ".eugene-prepared.json"


def default_model_alias(model_path: str) -> str:
    """Filename with its extension stripped.

    Because models are stored as plainly-named files in directories the
    user chose, the obvious name is already the right one — so this is
    what `modelAlias` defaults to, and setting it is an override rather
    than a requirement. Multi-file formats point at a directory, whose
    name is the model name.

    Engine-agnostic on purpose: every adapter passes the resolved alias
    to its engine explicitly, so they had better agree on the default.

    Separator-agnostic too (M11): the declared path is the library's
    spelling, which on a Linux node may be `D:\\models\\x.gguf`. The alias
    is a routing key that must agree across every replica of a model on
    every node, so it is taken from the last component under either
    convention rather than from what this host's `Path` makes of it.
    """
    trimmed = model_path.rstrip("\\/")
    last = trimmed.replace("\\", "/").rsplit("/", 1)[-1] or trimmed
    if last.lower().endswith(PREPARED_SUFFIX):
        # A prepared model is called as the Library calls it (LS3).
        return last[: -len(PREPARED_SUFFIX)]
    path = Path(last)
    if path.suffix.lower() == ".gguf":
        return path.stem
    return path.name or path.stem
