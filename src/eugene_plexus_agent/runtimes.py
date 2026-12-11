"""Supervision of engine runtimes.

A *runtime* is one third-party engine process — `llama-server` or
`vllm serve` — launched from an argv an `EngineAdapter` builds. It reuses the whole
supervision loop in `supervisor.py` and adds the two things a foreign
binary needs that a Eugene Plexus component does not: an engine-specific
readiness probe, and a status that distinguishes "still loading the
model" from "not answering at all".

Nothing here knows how to *talk* to an engine. That is the driver's job;
see the agent spec's note on where engine knowledge lives.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from . import (
    container_runtime,
    disk_prompt_cache,
    exec_approvals,
    exec_trust,
    model_copies,
    operations,
    ports,
)
from ._generated.models import (
    CopyProgress,
    EngineAcquisition,
    EngineContainer,
    EngineDescriptor,
    EngineInstall,
    EngineKind,
    ExecTrust,
    HeldRuntime,
    HostAccelerator,
    LastDevice,
    LoadProgress,
    ManagedEngine,
    ManualInstall,
    Origin,
    Policy,
    Runtime,
    RuntimeAdapter,
    RuntimeCapabilities,
    RuntimeContainer,
    RuntimeDiskPromptCache,
    RuntimeLocalPathSource,
    RuntimeMode,
    RuntimePromptCache,
    RuntimeSpec,
    RuntimeSpeculation,
    RuntimeStatus,
    State,
    StopReason,
    StrataEffectiveLaunch,
)
from .card_launch import CardLaunch, DeviceMemory, refit_on_cards_left, select_cards
from .child_env import child_environment, reserved_override
from .companions import companion_name
from .engines import (
    ADAPTERS,
    EngineAdapter,
    EngineUnavailableError,
    Loading,
    Ready,
    adapter_for,
    chat_templates,
    default_model_alias,
    interpret_readiness,
    same_answer,
    speculation,
    vllm_container,
    vllm_managed,
)
from .engines.acquisition import (
    AcquisitionError,
    AcquisitionPlan,
    EngineInstaller,
    Release,
    Unavailable,
    engine_root,
)
from .engines.base import (
    DiscoveredBinary,
    NotAnswering,
    UntrustedBinaryError,
    with_engine_version,
)
from .engines.container_images import ImageInstaller, ImagePlan, ImageStore
from .engines.devices import DeviceSnapshot, DevicesReader, detect_devices
from .engines.host import detect_host
from .engines.vllm import SOURCE_MANAGED, VllmAdapter, container_long_flags
from .library_folders import RulesProvider, effective_rules
from .model_copies import resolve_local_path
from .model_paths import PathRule, rules_from_config
from .process_io import LoadProgressTracker
from .supervisor import (
    ContainerStop,
    ProcessState,
    SpawnPlan,
    SpawnPlanError,
    SupervisedProcess,
)

log = logging.getLogger(__name__)

# Readiness polling cadence. Slower than the component health loop (1.5s)
# on purpose: a model load takes tens of seconds to minutes, so there is
# nothing to learn from probing it four times a second, and `/props` is a
# heavier answer than `/healthz`.
_READINESS_POLL_SECONDS = 2.0
#: How often a speculating engine's `/metrics` is read (SD1).
_SPECULATION_READ_SECONDS = 10.0
#: Row 15: how long a planned stop waits for an engine to save its conversations, and how
#: long a start reads them back before the runtime is reported ready anyway. An agent that
#: is itself stopping gets less: a service manager waits about 20 s in all.
_SAVE_SECONDS = 60.0
_SHUTDOWN_SAVE_SECONDS = 10.0
_READ_BACK_SECONDS = 120.0
#: How often the limits (days, size) are applied while nothing else applies them.
_SWEEP_SECONDS = 3600.0
#: Row 42: the other way to run vLLM, named where the owner's own is not found.
_CONTAINER_HINT = (
    "Or run vLLM from its official container: pull it on this machine's Engines page "
    "(vLLM, Install container)"
)


def _companions(spec: RuntimeSpec) -> tuple[str, ...]:
    """Files beside the model this declaration also loads, as declared."""
    adapter = adapter_for(spec.engine)
    return adapter.companion_files(spec) if adapter is not None else ()


# The statuses in which a process holds the file its plan opened.
_PROCESS_RUNNING = frozenset(
    {RuntimeStatus.starting, RuntimeStatus.loading, RuntimeStatus.ready, RuntimeStatus.draining}
)
#: Every status in which a runtime holds memory, or is on its way to it: `copying` too, where
#: no process exists yet (the same set admission counts).
_MEMORY_HOLDING = _PROCESS_RUNNING | {RuntimeStatus.copying}

# `key -> value` over the agent's own config. What an adapter's
# `configured_binary_key` is read through: config lives in `AgentState`,
# adapters are stateless singletons, and the two meet here.
ConfigGetter = Callable[[str], Any]


def _configured_binary(adapter: EngineAdapter, get_config: ConfigGetter | None) -> str | None:
    """The install-wide binary path for this engine, if one is configured."""
    if get_config is None or adapter.configured_binary_key is None:
        return None
    value = get_config(adapter.configured_binary_key)
    return str(value) if isinstance(value, str) and value.strip() else None


def _launch_policy(
    spec: RuntimeSpec, adapter: EngineAdapter, get_config: ConfigGetter | None
) -> str | None:
    """Check declarations before even a --version probe can execute code."""
    reserved = reserved_override(spec.env or {})
    if reserved is not None:
        return f"runtime env variable {reserved!r} is reserved for Plexus"
    if get_config is not None and get_config("allowUnrestrictedEngineLaunch") is True:
        return None
    if spec.extraArgs:
        return "extraArgs requires allowUnrestrictedEngineLaunch in this agent's Config"
    if not spec.binary:
        return None  # discovery chooses a managed, configured, or PATH engine
    try:
        binary = Path(spec.binary).resolve()
        roots = [adapter.managed_store().directory]
        configured_roots = get_config("engineBinaryRoots") if get_config else None
        if isinstance(configured_roots, list):
            roots.extend(
                Path(root).expanduser() for root in configured_roots if isinstance(root, str)
            )
        if any(binary.is_relative_to(root.resolve()) for root in roots):
            return None
        configured = _configured_binary(adapter, get_config)
        discovered = shutil.which(adapter.binary_name)
        if any(
            binary == Path(path).expanduser().resolve() for path in (configured, discovered) if path
        ):
            return None
    except (OSError, ValueError, RuntimeError):
        return "cannot resolve runtime binary or engineBinaryRoots"
    return (
        "runtime binary is outside the managed engine store and configured paths; "
        "add its directory to engineBinaryRoots in this agent's Config, or explicitly "
        "enable allowUnrestrictedEngineLaunch"
    )


class _RuntimePlanner:
    """Launch plans for one engine runtime.

    Contrast with `_ComponentPlanner`: no config-file path, no bind-port
    env var, no auth trio (an engine has no notion of our tokens and is
    bound to loopback precisely because it can't authenticate), and no
    recovery — see `on_crash_threshold`.
    """

    def __init__(
        self,
        spec: RuntimeSpec,
        adapter: EngineAdapter,
        log: logging.Logger,
        get_config: ConfigGetter | None = None,
        inherited_rules: RulesProvider | None = None,
        library_roots: Callable[[], Sequence[str]] | None = None,
        prompt_cache_root: Path | None = None,
        data_dir: Path | None = None,
        node_name: Callable[[], str | None] | None = None,
    ) -> None:
        self.spec = spec
        self._prompt_cache_root = prompt_cache_root
        #: Row 42: this agent's data folder (container labels, compile caches).
        self._data_dir = data_dir
        self._node_name = node_name
        self.container: RuntimeContainer | None = None
        """The container the last plan runs, when it runs one (row 42)."""
        self.disk_launch: disk_prompt_cache.Launch | None = None
        """Row 15: what the last plan does with the prompt cache on disk."""
        self._adapter = adapter
        self._log = log
        self._get_config = get_config
        # The Library folders' mounts for this host, read live like the
        # config (2026-09-14). This node's `pathMappings` are the
        # overrides and come first.
        self._inherited_rules = inherited_rules
        self.refused_binary: str | None = None
        """This runtime's own `binary`, when the last plan refused it because
        Eugene's own account will not run it (row 8): `Runtime.refusedBinary`."""
        self.exec_trust: ExecTrust | None = None
        """Why the last plan did not run the engine's program, and what an
        owner may approve (part 8c): `Runtime.execTrust`."""
        self._library_roots = library_roots
        self.binary: DiscoveredBinary | None = None
        """Whatever the last plan resolved. Read for `Runtime.engineVersion`
        so the operator sees the build that is actually running rather than
        whatever is on PATH now."""
        self.opened_path: str | None = None
        self.before_start: Callable[[RuntimeSpec], Awaitable[CardLaunch | None]] | None = None
        self.after_start: Callable[[CardLaunch], None] | None = None
        self.card_launch: CardLaunch | None = None
        """The model path the last plan handed the engine. Read for
        `Runtime.openedPath`, because `localPath` is recomputed on every
        read and a folder's mount can change under a running process."""
        self.same_answer: bool | None = None
        """The effective setting from the last launch, never from a later profile edit."""
        self.chat_template: chat_templates.CapturedTemplate | None = None
        self.launch_budget: Callable[[], int | None] | None = None
        """Row 67a: what admission reserved for this launch, read when the plan
        is made (`EngineAdapter.with_memory_budget`); None reserves nothing."""

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def log_prefix(self) -> str:
        return f"[engine: {self.spec.name}] "

    def plan(self) -> SpawnPlan:
        self.chat_template = None
        reason = _launch_policy(self.spec, self._adapter, self._get_config)
        if reason is not None:
            raise SpawnPlanError(reason)
        self.container = None
        if isinstance(self._adapter, VllmAdapter) and self._runs_in_container():
            return self._plan_container()
        try:
            binary = self._resolve_binary()
        except EngineUnavailableError as e:
            if isinstance(self._adapter, VllmAdapter) and not isinstance(e, UntrustedBinaryError):
                raise SpawnPlanError(f"{e}. {_CONTAINER_HINT}") from e
            # A declared runtime whose engine is missing is a crash, not a
            # skipped entry: the operator asked for something that cannot
            # be delivered and needs to hear about it.
            self.refused_binary = (
                self.spec.binary
                if isinstance(e, UntrustedBinaryError) and self.spec.binary
                else None
            )
            self.exec_trust = (
                exec_approvals.view(e.verdict) if isinstance(e, UntrustedBinaryError) else None
            )
            raise SpawnPlanError(str(e)) from e

        self.refused_binary = None
        self.exec_trust = None
        self.binary = binary
        port = self.spec.port
        if port is None:
            # Should not happen — the store assigns one at write time —
            # but planning is where it would bite, so say so clearly.
            raise SpawnPlanError(
                f"runtime {self.spec.name!r} has no port assigned; "
                f"re-save it so the agent can allocate one"
            )

        # Strata's HTTPServer permits address reuse on Windows. An old server
        # can otherwise answer the new process's health probe while its model
        # is still loading. A known occupied port is not this launch's readiness.
        if self.spec.engine is EngineKind.strata and not ports.is_free(
            port, host=self.spec.host or "127.0.0.1", reuse_address=True
        ):
            holder = ports.describe_holder(port) or "another listener"
            raise SpawnPlanError(
                f"Strata's port {port} is already held by {holder}; "
                "stop that process or choose a free port before starting this runtime"
            )

        # The engine opens the model where THIS host has it (M11). The
        # declaration keeps the library's spelling; the copy handed to
        # the adapter carries the resolved local path, and that is the
        # only place the two differ.
        launch_spec = self._launch_spec()
        self.opened_path = launch_spec.modelPath
        try:
            argv = self._adapter.build_argv(launch_spec, binary, port)
        except ValueError as e:
            # A setting this model or build cannot honour (a cache precision,
            # a head the model lacks), in the adapter's own words.
            raise SpawnPlanError(str(e)) from e

        # Engines inherit the ambient environment, then the adapter's own
        # defaults for values the engine cannot start without on this
        # host, then the runtime's additions. Accelerator selection
        # (CUDA_VISIBLE_DEVICES and friends) rides in the last of those,
        # which is how a runtime gets pinned to one card and how two
        # replicas end up on two GPUs.
        #
        # The precedence is the point: `setdefault` means an operator who
        # exported the variable in the agent's own shell keeps their
        # value, and `spec.env` last means the runtime's setting beats
        # ours outright — including setting it to something that will
        # fail, which is an expert's prerogative. Anything we actually
        # injected is logged, because an environment variable nobody
        # typed makes a later bug report unreadable.
        env = child_environment()
        injected = {}
        for key, value in self._adapter.default_env(launch_spec, binary).items():
            if key not in env:
                env[key] = value
                injected[key] = value
        if injected:
            log.info(
                "%s: %s set by the %s adapter as this host needs it; "
                "override in the runtime's `env`",
                self.spec.name,
                ", ".join(f"{k}={v}" for k, v in sorted(injected.items())),
                self.spec.engine.value,
            )
        # DI7 is a launch field, not a host prerequisite default. An explicit profile
        # value beats an ambient variable; the runtime's expert override still wins.
        if launch_spec.engine is EngineKind.vllm and same_answer.KEY in (launch_spec.flags or {}):
            env[same_answer.VLLM_ENV] = str(
                int((launch_spec.flags or {}).get(same_answer.KEY) is True)
            )
        if launch_spec.engine is EngineKind.vllm:
            # Row 73 (call 73-C1): the C compiler the person pointed Eugene at,
            # as the value in effect; the runtime's own `env` still wins.
            compiler = self._get_config(vllm_managed.CONFIG_COMPILER) if self._get_config else None
            if isinstance(compiler, str) and compiler.strip():
                problem = vllm_managed.compiler_problem(compiler.strip())
                if problem is not None:
                    raise SpawnPlanError(
                        f"{problem} Set C compiler for vLLM on this machine's Engines page."
                    )
                env["CC"] = compiler.strip()
        if launch_spec.env:
            env.update({k: str(v) for k, v in launch_spec.env.items()})
        # Run as Eugene's own account, the engine finds programs only in
        # folders nobody else can change (row 8c): the runtime's own PATH
        # and the system's, each checked; never the one the agent inherited.
        # No folder passes: the engine is not started (an empty PATH would
        # search the folder it starts in).
        try:
            search = exec_trust.search_path(str((launch_spec.env or {}).get("PATH") or "") or None)
        except exec_trust.Untrusted as e:
            raise SpawnPlanError(str(e)) from e
        if search is not None:
            env["PATH"] = search

        # Row 15: the folder this launch saves its conversations to, in front of the
        # runtime's own extra arguments. From the final environment, so a variable that
        # names one by hand is seen.
        argv, self.disk_launch = self._adapter.with_disk_cache(
            launch_spec,
            argv,
            env,
            binary,
            root=self._prompt_cache_root,
            settings=disk_prompt_cache.settings_from_config(self._get_config),
        )

        cwd = self._adapter.working_directory(launch_spec, binary)
        try:
            self.chat_template = chat_templates.capture(launch_spec, argv, env, cwd=cwd)
        except ValueError as exc:
            raise SpawnPlanError(str(exc)) from exc

        self.same_answer = same_answer.effective(launch_spec.engine, argv, env)
        if self.same_answer is not None:
            log.info(
                "%s: Same answer every time: %s (%s)",
                self.spec.name,
                "on" if self.same_answer else "off",
                "one request at a time; others wait"
                if launch_spec.engine is EngineKind.llama_cpp and self.same_answer
                else f"final launch arguments and {same_answer.VLLM_ENV} environment"
                if launch_spec.engine is EngineKind.vllm
                else "final launch slot count",
            )

        return SpawnPlan(
            argv=argv,
            env=env,
            cwd=cwd,
            launch_settings=(
                self._strata_launch_settings(argv)
                if self.spec.engine is EngineKind.strata
                else None
            ),
            on_spawn=self._record_cards,
        )

    def _runs_in_container(self) -> bool:
        """Row 42: whether this vLLM runtime runs from the container image.

        The profile's `source` when it says; unset, the owner's own vLLM when
        a vLLM program is set (`vllmBinary`, or this runtime's `binary`), then
        the vLLM Eugene installed (row 73), then the image when it is pulled
        here and the container runtime can be used, else the owner's own vLLM
        (`VllmAdapter` flag `source`, `unsetMeans`)."""
        source = (self.spec.flags or {}).get(vllm_container.KEY_SOURCE)
        if source == vllm_container.SOURCE_CONTAINER:
            return True
        if source in (vllm_container.SOURCE_BINARY, SOURCE_MANAGED):
            return False
        if self.spec.binary or _configured_binary(self._adapter, self._get_config):
            return False
        if self._adapter.managed_store().current() is not None:
            return False
        if self._data_dir is None or ImageStore(engine_root()).current() is None:
            return False
        return container_runtime.current().usable

    def _resolve_binary(self) -> DiscoveredBinary:
        """The program this native runtime starts. For vLLM (row 73) the
        profile's `source` decides: `managed` is only the vLLM Eugene
        installed, and `binary` (My own vLLM) never is."""
        configured = _configured_binary(self._adapter, self._get_config)
        if not isinstance(self._adapter, VllmAdapter):
            return self._adapter.resolve_binary(self.spec, configured=configured)
        source = (self.spec.flags or {}).get(vllm_container.KEY_SOURCE)
        if source == SOURCE_MANAGED:
            if not vllm_managed.offered_here():
                raise EngineUnavailableError(
                    "This model runs the vLLM Eugene installs, and Eugene installs vLLM on "
                    "Linux only. Set its Source to Official container image, or to My own vLLM "
                    "with `vllmBinary` set"
                )
            own = self._adapter.managed_store().current(runtime=self.spec.name)
            if own is None:
                raise EngineUnavailableError(
                    "This model runs the vLLM Eugene installs, and none is installed on this "
                    "machine. Install vLLM on this machine's Engines page"
                )
            return DiscoveredBinary(
                path=self._adapter.trusted(own.binary), origin=Origin.managed, version=own.version
            )
        if source == vllm_container.SOURCE_BINARY and not self.spec.binary and not configured:
            found = shutil.which(self._adapter.binary_name)
            if found is None:
                raise EngineUnavailableError(
                    "This model runs your own vLLM, and none is set: set `vllmBinary` in this "
                    "machine's Config, or `binary` on this runtime"
                )
            return self._adapter.describe(Path(found), Origin.path)
        return self._adapter.resolve_binary(self.spec, configured=configured)

    def _plan_container(self) -> SpawnPlan:
        """`docker run` (or `podman run`) in the foreground, the image's `vllm
        serve` inside (`engines/vllm_container.py`)."""
        assert isinstance(self._adapter, VllmAdapter)
        if self._data_dir is None:
            raise SpawnPlanError("this agent has no data folder for a container's cache")
        found = container_runtime.current()
        if not found.usable:
            # Review S2: what was unusable a moment ago (Docker Desktop still
            # starting) is asked again at every start.
            found = container_runtime.current(max_age=0)
        if not found.usable or found.cli is None or found.kind is None:
            raise SpawnPlanError(
                "This model runs vLLM from its container, and "
                + (found.error or "no container runtime answered")
                + (f" {found.fix}" if found.fix else "")
            )
        pulled = ImageStore(engine_root()).current()
        if pulled is None:
            raise SpawnPlanError(
                "The vLLM container image is not on this machine. Pull it on this machine's "
                "Engines page (vLLM, Install container), then start this model again."
            )
        port = self.spec.port
        if port is None:
            raise SpawnPlanError(
                f"runtime {self.spec.name!r} has no port assigned; "
                f"re-save it so the agent can allocate one"
            )
        launch_spec = self._launch_spec()
        self.opened_path = launch_spec.modelPath
        cli, image = found.cli, pulled.image
        context_agent = container_runtime.agent_id(self._data_dir)
        context = vllm_container.Context(
            cli=cli,
            kind=found.kind,
            image=image,
            agent=context_agent,
            node=self._node_name() if self._node_name is not None else None,
            cache_root=self._data_dir / "vllm-cache",
            gpu=vllm_container.gpu_for(detect_host(), found.gpus),
            wsl=found.wsl,
            base_env=child_environment(),
            offered=lambda: container_long_flags(cli, image, agent=context_agent),
        )
        try:
            launch = self._adapter.build_container_launch(launch_spec, port, context)
        except ValueError as e:
            raise SpawnPlanError(str(e)) from e
        # What a stop that was cut short left under this name.
        container_runtime.remove(cli, launch.name)
        self.binary = DiscoveredBinary(
            path=Path(cli), origin=Origin.managed, version=pulled.version
        )
        self.container = RuntimeContainer(name=launch.name, image=image, digest=pulled.digest)
        self.refused_binary = None
        self.exec_trust = None
        self.disk_launch = None
        self.same_answer = same_answer.effective(EngineKind.vllm, launch.argv, launch.env)
        log.info(
            "%s: vLLM %s in container %s (%s)",
            self.spec.name,
            pulled.version,
            launch.name,
            found.kind.value,
        )
        name = launch.name
        return SpawnPlan(
            argv=launch.argv,
            env=launch.env,
            cwd=None,
            port=port,
            on_spawn=self._record_cards,
            container=ContainerStop(
                name=name,
                stop=lambda: container_runtime.stop(cli, name),
                remove=lambda: container_runtime.remove_after_failed_stop(cli, name),
            ),
        )

    @staticmethod
    def _strata_launch_settings(argv: list[str]) -> dict[str, object] | None:
        from .engines.strata_settings import effective_launch

        # Snapshot this private configuration now. The process records it only
        # after a successful spawn; later profile/file edits cannot rewrite it.
        try:
            import json

            config = Path(argv[argv.index("--config") + 1])
            applied = effective_launch(json.loads(config.read_text(encoding="utf-8")))
            return applied.model_dump(mode="json") if applied is not None else None
        except (OSError, ValueError, IndexError) as exc:
            raise SpawnPlanError(
                f"Cannot read Strata's applied launch configuration: {exc}"
            ) from exc

    async def plan_async(self) -> SpawnPlan:
        """The supervisor awaits this before every spawn, crash respawns included."""
        reason = _launch_policy(self.spec, self._adapter, self._get_config)
        if reason is not None:
            raise SpawnPlanError(reason)
        if self.before_start is not None:
            try:
                self.card_launch = await self.before_start(self.spec)
            except ValueError as exc:
                raise SpawnPlanError(str(exc)) from exc
        return await asyncio.to_thread(self.plan)

    def _record_cards(self) -> None:
        if self.card_launch is not None and self.after_start is not None:
            self.after_start(self.card_launch)

    def _rules(self) -> list[PathRule]:
        return effective_rules(
            rules_from_config(self._get_config),
            self._inherited_rules() if self._inherited_rules is not None else (),
        )

    def _map_path(
        self,
        value: Any,
        rules: list[PathRule],
        settings: model_copies.CopySettings,
    ) -> Any:
        """Resolve a single path or list of paths from Library spelling to this
        node's local spelling (or copy), using the same rules as `modelPath`."""
        if isinstance(value, str) and value:
            return resolve_local_path(value, rules, settings).path
        if isinstance(value, list):
            return [
                resolve_local_path(item, rules, settings).path
                if isinstance(item, str) and item
                else item
                for item in value
            ]
        return value

    def _launch_spec(self) -> RuntimeSpec:
        """The declaration as the engine should see it.

        `modelPath` and every declared path flag (`file_path`, `path_list`, and
        `PATH_FLAG_KEYS`, agent#56) are resolved through **this node's own copy
        when it has a current one**, else the Library folder's mount for this
        host and this node's `pathMappings` overrides -- read live, so a rule
        added after the declaration applies at the next start with nothing
        re-declared. Everything else is the declaration verbatim. Logged
        whenever the engine is handed a path nobody typed, because an argv
        naming an unfamiliar file makes a later bug report unreadable.

        **The copy is never made here.** This runs synchronously while
        the supervisor builds argv, and a 25 GB transfer would stall it
        for four minutes. Copying belongs to the runtime's own task, in
        `RuntimeSupervisor`, which finishes before this is ever called.
        """
        rules, settings = self._rules(), self._copy_settings()
        resolved = resolve_local_path(self.spec.modelPath, rules, settings)
        spec = self.card_launch.spec if self.card_launch is not None else self.spec
        if resolved.path != spec.modelPath:
            self._log.info(
                "%s: opening %s as %s (%s)",
                spec.name,
                spec.modelPath,
                resolved.path,
                resolved.source,
            )
            spec = spec.model_copy(update={"modelPath": resolved.path})
        if spec.flags:
            declared = {field.key: field for field in self._adapter.flag_schema().fields}
            mapped_flags: dict[str, Any] | None = None
            for key, value in spec.flags.items():
                field = declared.get(key)
                if field is None or operations.flag_class(spec.engine, field) != "path":
                    continue
                local = self._map_path(value, rules, settings)
                if local != value:
                    self._log.info("%s: opening flags.%s %s as %s", spec.name, key, value, local)
                    if mapped_flags is None:
                        mapped_flags = dict(spec.flags)
                    mapped_flags[key] = local
            if mapped_flags is not None:
                spec = spec.model_copy(update={"flags": mapped_flags})
        # Row 67a: an image model's parts and LoRAs are files too, opened where
        # this node has them, as `modelPath` is.
        if spec.slots:
            slots = {
                key: self._map_path(value, rules, settings) for key, value in spec.slots.items()
            }
            if slots != spec.slots:
                self._log.info("%s: opening the model's parts as %s", spec.name, slots)
                spec = spec.model_copy(update={"slots": slots})
        if spec.loras:
            loras = [
                entry.model_copy(update={"path": self._map_path(entry.path, rules, settings)})
                for entry in spec.loras
            ]
            if loras != spec.loras:
                spec = spec.model_copy(update={"loras": loras})
        # Row 61: a language model's adapters too.
        if spec.adapters:
            adapters = [
                entry.model_copy(update={"path": self._map_path(entry.path, rules, settings)})
                for entry in spec.adapters
            ]
            if adapters != spec.adapters:
                spec = spec.model_copy(update={"adapters": adapters})
        budget = self.launch_budget() if self.launch_budget is not None else None
        return self._adapter.with_memory_budget(spec, budget)

    def _copy_settings(self) -> model_copies.CopySettings:
        if self._get_config is None:
            return model_copies.CopySettings(enabled=False, directory=None, min_free_bytes=0)
        return model_copies.settings_from_config(
            self._get_config, folder_roots=self._library_roots() if self._library_roots else ()
        )

    def explain_exit(self, return_code: int, output_tail: str) -> str | None:
        """Let the engine's own adapter read the wreckage.

        The adapter is the only thing here that knows what a given
        engine's startup failures look like, so the planner does nothing
        but hand the tail over.
        """
        return self._adapter.explain_exit(return_code, output_tail)

    def on_crash_threshold(self) -> bool:
        """Engines get no second chance, unlike components.

        A component can fall back to safe mode because its value in that
        state is still real — `/v1/config` stays reachable and the
        operator repairs it from the UI. An engine has no such mode: a
        `llama-server` that won't start has nothing to serve and nothing
        to configure. Respawning it forever would just churn.
        """
        self._log.error(
            "engine runtime %s failed to start repeatedly; giving up. Check the "
            "captured engine output above — the resolved argv is on "
            "GET /v1/runtimes/%s. POST /v1/runtimes/%s/restart to retry.",
            self.spec.name,
            self.spec.name,
            self.spec.name,
        )
        return False

    def reset(self) -> None:
        """Nothing latched, so nothing to clear."""


class _CopyJob:
    """One local copy in flight, and the task doing it."""

    def __init__(self, plan: model_copies.CopyPlan, total_bytes: int | None) -> None:
        self.plan = plan
        self.state = model_copies.CopyState(destination=plan.destination, total_bytes=total_bytes)
        self.cancelled = False
        self.task: asyncio.Task[None] | None = None

    def cancel(self) -> None:
        """Ask the worker thread to stop at its next chunk.

        Cancelling the task alone would not do it: the copy runs in a
        thread, and `asyncio.to_thread` cannot interrupt one. The flag is
        what the copy loop reads, and it checks it every 4 MB.
        """
        self.cancelled = True
        if self.task is not None:
            self.task.cancel()


class StopMemory(Protocol):
    """Where a person's Stop is kept across agent restarts (agent#11).

    `AgentState`, which writes it to `agent.yaml` beside the declarations.
    """

    def remembered_stops(self) -> set[str]: ...

    def remember_stop(self, name: str) -> None: ...

    def forget_stop(self, name: str) -> None: ...


def _copy_off_note(settings: model_copies.CopySettings, rules: list[PathRule]) -> str | None:
    """The runtime's note while copying is off because the copy folder
    overlaps a Library folder (agent#54 review), by the rule `plan_for`
    applies; None otherwise."""
    if not settings.usable:
        return None
    why = model_copies.copy_dir_overlap(settings, rules)
    if why is None:
        return None
    return (
        f"Copying is off: the copy folder {settings.directory} {why}. "
        "Choose a folder outside every Library folder."
    )


class RuntimeSupervisor:
    """Owns every engine process plus a background readiness-poll task."""

    def __init__(
        self,
        log: logging.Logger | None = None,
        get_config: ConfigGetter | None = None,
        inherited_rules: RulesProvider | None = None,
        stop_memory: StopMemory | None = None,
        library_roots: Callable[[], Sequence[str]] | None = None,
        prompt_cache_root: Path | None = None,
        data_dir: Path | None = None,
    ) -> None:
        self._log = log or logging.getLogger(__name__)
        #: Row 15: this agent's private folder for the prompt cache on disk; None keeps none.
        self.prompt_cache_root = prompt_cache_root
        #: Row 42: this agent's data folder; None runs no runtime in a container.
        self.data_dir = data_dir
        #: Row 42: what `docker inspect` said of each runtime's container, by run:
        #: (run, id, image id, the container's main pid on this host or None).
        self._container_seen: dict[str, tuple[_Run, str | None, str | None, int | None]] = {}
        #: The run whose saved conversations were read back (or had none), by runtime.
        self._read_back: dict[str, _Run] = {}
        self._reading_back: dict[str, tuple[_Run, asyncio.Task[None]]] = {}
        #: Row 67a-4: each runtime's warm-up, for the run it was made for.
        self._warm_ups: dict[str, _WarmUp] = {}
        #: The stops a failed warm-up started, kept until they end.
        self._failing: set[asyncio.Task[None]] = set()
        self._last_sweep: float | None = None
        self._swept_with: disk_prompt_cache.Settings | None = None
        #: Slots per runtime, from the engine's last ready answer.
        self._engine_slots: dict[str, int | None] = {}
        #: Why the last save of each runtime kept less than it held, for its view (S6, S7).
        self._save_notes: dict[str, str] = {}
        #: Bytes a second the last save of each runtime wrote, to tell whether the next fits
        #: its time, and the smallest slot (in tokens) whose save ran out of time.
        self._write_rate: dict[str, float] = {}
        self._too_slow: dict[str, int] = {}
        # A person's Stop outlives the agent: before agent#11 every runtime
        # with `autoStart` came back at the next boot, so a model stopped to
        # free the GPU took it back after every update and reboot.
        self._stop_memory = stop_memory
        self._library_roots = library_roots
        # Read live at plan time, so an operator who sets `vllmBinary` in
        # the UI gets the new path on the next spawn without restarting
        # the agent.
        self._get_config = get_config
        # The Library folders' mounts for this host (2026-09-14), also
        # read live -- this node's copy of the library's folder list,
        # refreshed by every request that talks to the library.
        self._inherited_rules = inherited_rules
        self._processes: dict[str, SupervisedProcess] = {}
        self._planners: dict[str, _RuntimePlanner] = {}
        self.device_memory = DeviceMemory()
        #: Row 67a: what admission reserved for each launch it just admitted, by
        #: runtime, read once by that launch's plan (`set_launch_budget`).
        self._launch_budgets: dict[str, int] = {}
        self.launch_check: Callable[[RuntimeSpec], Awaitable[CardLaunch]] | None = None
        self.force_launches: set[str] = set()
        # Latest readiness per runtime. Held here rather than on the
        # process because it is an *observation*, not loop state — the
        # same reason component safe-mode observations live on Supervisor.
        self._readiness: dict[str, Loading | Ready | None] = {}
        #: Which PROCESS proved residency: runtime name -> the run
        #: (`_run_of`) of the process that returned Ready.
        #: Feeds `probe_readiness(established=...)`, so an expensive
        #: first proof (MLX generates a token) is paid once per process
        #: rather than once per poll. Keyed on the restart marker, not
        #: the name, because a crash-and-respawn binds its port before
        #: loading and would otherwise inherit the old proof.
        self._proved_ready: dict[str, _Run] = {}
        # Why a stopped runtime is stopped — an observation, reported on
        # `Runtime.stopReason` and never replicated. Cleared the moment the
        # runtime is started. Only `operator` is also persisted, through
        # `_stop_memory`.
        self._stop_reasons: dict[str, StopReason] = {}
        # Bytes-read samples per runtime; see `process_io`. Sampled
        # when a view is built rather than on a loop, because a
        # loading runtime is already read every second or two by the
        # control root and every three by a console.
        self._load_progress = LoadProgressTracker()
        # A copy in flight, per runtime, and why the last one did not
        # happen. Both are observations: `_copy_jobs` empties itself when
        # the copy ends, and `_copy_notes` holds the sentence the
        # Inference screen prints under a runtime that is opening the
        # share when the operator asked for a local copy. A skipped copy
        # is the failure mode of this whole feature -- the launch
        # succeeds, the model serves, and the only symptom is four
        # minutes nobody can account for.
        self._copy_jobs: dict[str, _CopyJob] = {}
        self._copy_notes: dict[str, str] = {}
        # SD1: (drafted, accepted) from each speculating engine's `/metrics`,
        # and when they were read, so the counters are read every few
        # seconds rather than on every readiness poll.
        # Keyed on the process too (`_run_of`): counters count from the
        # engine's start, so a restart's are new ones.
        self._speculation: dict[str, tuple[_Run, float, int | None, int | None]] = {}
        #: Row 61: each run's adapters as its engine listed them once ready,
        #: `(engine id, path)` in the engine's order; None when it would not say.
        self._adapters_read: dict[str, tuple[_Run, list[tuple[int, str]] | None]] = {}
        #: Row 14: the engine's own count of requests occupying it, by runtime, with
        #: the run it was read from (a new run drops it) and None when the engine
        #: did not say. Read on every readiness poll of a ready engine.
        self._engine_load: dict[str, tuple[_Run, int | None]] = {}
        # The declared model paths this loop last reconciled against.
        # None until the first pass, so a fresh agent reconciles once.
        self._last_declared: set[str] | None = None
        self._poll_task: asyncio.Task[None] | None = None
        # This node's name once enrolled, read at compose time so it is
        # filled from the agent's own identity and can never disagree
        # with it — the contract's reason `Runtime.node` is reported
        # rather than declared. None until enrollment, which is the only
        # state in which "which node" has no answer.
        self.node_name_provider: Callable[[], str | None] | None = None
        #: Row 13: the drains this agent holds (`runtime_drain.RuntimeDrains`),
        #: read at compose time so `status` and `drain` say what is in effect.
        self.drains: Any = None

    # --- collection management --------------------------------------------

    def start_at_boot(self, spec: RuntimeSpec) -> None:
        """What the agent does with each declaration when it starts: what
        `add_and_start` does, unless someone stopped the runtime, which
        keeps it stopped (agent#11)."""
        if self._stop_memory is not None and spec.name in self._stop_memory.remembered_stops():
            self._planners.pop(spec.name, None)
            self._stop_reasons[spec.name] = StopReason.operator
            self._log.info("runtime %s stays stopped: someone stopped it", spec.name)
            return
        self.add_and_start(spec)

    def _forget_stop(self, name: str) -> None:
        if self._stop_memory is not None:
            self._stop_memory.forget_stop(name)

    def add_and_start(self, spec: RuntimeSpec) -> None:
        """Begin supervising a runtime. Declared-but-not-started when
        `autoStart` is false — that is how a rarely-used large model stays
        configured without holding VRAM."""
        existing = self._processes.get(spec.name)
        if existing is not None:
            if existing.supervising or existing.stopping:
                return
            # A loop that gave up -- a load that failed, or the crash limit
            # -- keeps its record so the error stays readable. Start means
            # try again, from a fresh plan; answering "already running"
            # made Start a silent no-op on exactly the runtime that needed
            # it (2026-09-27, the live install).
            self._forget_ended(spec.name)
        if spec.autoStart is False:
            self._planners.pop(spec.name, None)
            self._stop_reasons.setdefault(spec.name, StopReason.autoStart)
            return
        adapter = adapter_for(spec.engine)
        if adapter is None:
            self._log.error(
                "runtime %s names engine %r, which this agent has no adapter for; not starting it.",
                spec.name,
                spec.engine.value,
            )
            return
        job = self._copy_job_for(spec)
        if job is not None:
            # **Copy first, then launch** (design §4.1). The arithmetic
            # says so: a plain copy moves bytes faster than an engine
            # reading them, so copy-then-load is already marginally
            # faster than loading off the share on the very first start,
            # and it halves the wire traffic against copying in the
            # background. The runtime sits in `copying` until it is done
            # -- no process exists yet, which is exactly why that status
            # is not `starting`.
            self._copy_jobs[spec.name] = job
            self._stop_reasons.pop(spec.name, None)
            self._forget_stop(spec.name)
            job.task = asyncio.create_task(
                self._copy_then_spawn(spec, adapter, job), name=f"copy:{spec.name}"
            )
            return
        self._spawn(spec, adapter)

    def _spawn(self, spec: RuntimeSpec, adapter: EngineAdapter) -> None:
        """Start supervising for real. Reached directly when there is no
        copy to make, and after the copy when there was one."""
        planner = _RuntimePlanner(
            spec,
            adapter,
            self._log,
            self._get_config,
            inherited_rules=self._inherited_rules,
            library_roots=self._library_roots,
            prompt_cache_root=self.prompt_cache_root,
            data_dir=self.data_dir,
            node_name=self.node_name_provider,
        )
        planner.before_start = self._check_cards
        planner.after_start = lambda launch: self.device_memory.record(spec, launch)
        planner.launch_budget = lambda name=spec.name: self._launch_budgets.get(name)
        sp = SupervisedProcess(planner, self._log, stop_on_startup_crash=True)
        self._planners[spec.name] = planner
        self._processes[spec.name] = sp
        self._stop_reasons.pop(spec.name, None)
        self._forget_stop(spec.name)
        sp.start()

    def set_launch_budget(self, name: str, reserved_bytes: int | None) -> None:
        """Row 67a: what admission reserved for the launch of `name` it just
        admitted; the plan hands it to the adapter (`with_memory_budget`)."""
        if reserved_bytes is None or reserved_bytes <= 0:
            self._launch_budgets.pop(name, None)
        else:
            self._launch_budgets[name] = reserved_bytes

    def local_path(self, path: str) -> str:
        """`path`, as the library spells it, as this node opens it: its
        `pathMappings`, the Library folders' mounts, its own current copy."""
        return str(resolve_local_path(path, self._rules(), self.copy_settings()).path)

    async def _check_cards(self, spec: RuntimeSpec) -> CardLaunch:
        if self.launch_check is not None:
            return await self.launch_check(spec)
        from .admission import check_admission

        snapshot = await asyncio.to_thread(detect_devices)
        launch = select_cards(spec, snapshot, expected=self.device_memory.expected(spec))
        if not launch.missing:
            return launch

        async def measure(candidate: RuntimeSpec):  # type: ignore[no-untyped-def]
            return await check_admission(
                candidate, snapshot=snapshot, library=None, running=[], mappings=self._rules()
            )

        launch, answer = await refit_on_cards_left(launch, measure)
        if answer.decision.value == "refuse":
            raise ValueError(answer.reason)
        return launch

    # --- the local copy ---------------------------------------------------

    def copy_settings(self) -> model_copies.CopySettings:
        """This node's copy trio, read live so a toggle takes effect at
        the next start with no restart."""
        if self._get_config is None:
            return model_copies.CopySettings(enabled=False, directory=None, min_free_bytes=0)
        return model_copies.settings_from_config(
            self._get_config, folder_roots=self._library_roots() if self._library_roots else ()
        )

    def _copy_job_for(self, spec: RuntimeSpec) -> _CopyJob | None:
        """A copy to make before this runtime starts, or None.

        None is the common answer and covers every reason not to copy:
        the toggle is off, the copy is already current, the source
        cannot be read, or making it would eat into the headroom the
        operator asked to keep. Each of the last two leaves a note, so
        the screen can say why this start is reading over the network.
        """
        settings = self.copy_settings()
        plan = model_copies.plan_for(
            spec.modelPath, self._rules(), settings, companions=_companions(spec)
        )
        if plan is None:
            self._copy_notes.pop(spec.name, None)
            return None
        check = model_copies.check_copy(plan)
        if check.usable:
            if check.note:
                self._copy_notes[spec.name] = check.note
            else:
                self._copy_notes.pop(spec.name, None)
            return None
        if check.refusal:
            self._copy_notes[spec.name] = f"The copy {check.refusal}"
            return None
        try:
            size = model_copies.total_size(plan)
        except OSError as exc:
            # Not an error here: the model may be on a share that is
            # down, in which case the launch is about to fail for a
            # reason of its own and saying "could not copy" first would
            # bury it.
            self._copy_notes[spec.name] = f"could not read {plan.source} to copy it: {exc}"
            return None

        shortfall = model_copies.headroom_shortfall(plan, settings, size)
        if shortfall > 0:
            # Try to give the space back from copies nothing is using
            # before refusing -- this is the one case eviction exists
            # for. Never evicts to make room for a copy of something
            # else: only copies no runtime here points at any more.
            evicted = model_copies.evict_for_headroom(
                settings.directory,
                settings,
                in_use=self._copies_in_use(),
                keep=list(plan.destinations),
            )
            if evicted.deleted:
                self._log.info(
                    "removed %d local copies to keep %d GB free",
                    len(evicted.deleted),
                    settings.min_free_bytes // model_copies.GIB,
                )
            shortfall = model_copies.headroom_shortfall(plan, settings, size)
        if shortfall > 0:
            note = (
                f"not copied to this machine: {shortfall / model_copies.GIB:.1f} GB more free "
                f"space is needed to keep {settings.min_free_bytes // model_copies.GIB} GB free. "
                f"Reading it from {plan.source} instead."
            )
            self._copy_notes[spec.name] = note
            self._log.warning("%s: %s", spec.name, note)
            return None
        return _CopyJob(plan, total_bytes=size)

    def _copies_in_use(self) -> dict[str, str]:
        """Destination -> the runtime holding it open. Nothing here ever
        stops a runtime to get at its file, so this is what protects a
        copy from eviction and from Clear."""
        in_use: dict[str, str] = {}
        settings = self.copy_settings()
        if not settings.usable:
            return in_use
        rules = self._rules()
        for name in self._processes:
            planner = self._planners.get(name)
            if planner is None:
                continue
            # `allow_overlap`: a runtime started from its copy before the
            # folder overlapped a Library folder still holds that copy.
            plan = model_copies.plan_for(
                planner.spec.modelPath,
                rules,
                settings,
                companions=_companions(planner.spec),
                allow_overlap=True,
            )
            if plan is not None:
                for destination in plan.destinations:
                    in_use[destination] = name
        # A copy being written counts as in use, and it is not the
        # partial that needs protecting -- that name is skipped
        # everywhere -- but the destination it is about to become. Clear
        # would otherwise delete a file seconds before the rename put it
        # back, and report it as freed space that never came back.
        for name, job in self._copy_jobs.items():
            for destination in job.plan.destinations:
                in_use[destination] = name
        return in_use

    async def _copy_then_spawn(
        self, spec: RuntimeSpec, adapter: EngineAdapter, job: _CopyJob
    ) -> None:
        """Make the copy, then start the engine -- **whatever happens**.

        A failed copy is not a failed launch. Every path here ends in a
        spawn that opens whatever `resolve_local_path` then answers,
        which is the share when the copy did not land. The alternative
        would be a node that stops serving because a convenience feature
        could not write a file.
        """
        settings = self.copy_settings()
        note: str | None = None
        try:
            await asyncio.to_thread(
                model_copies.copy_file,
                job.plan,
                settings,
                job.state,
                should_cancel=lambda: job.cancelled,
            )
        except asyncio.CancelledError:
            # The runtime was removed or stopped mid-copy. Nothing to
            # spawn, and `copy_file` has already removed its partial.
            self._copy_jobs.pop(spec.name, None)
            raise
        except model_copies.CopyAborted as exc:
            note = f"{exc}. Reading it from {job.plan.source} instead."
            self._log.warning("%s: %s", spec.name, note)
        except OSError as exc:
            note = f"could not copy the model to this machine: {exc}. Reading it over the network."
            self._log.warning("%s: %s", spec.name, note)
        finally:
            self._copy_jobs.pop(spec.name, None)

        if note is None:
            self._copy_notes.pop(spec.name, None)
        else:
            self._copy_notes[spec.name] = note
        if job.cancelled:
            return
        self._spawn(spec, adapter)

    def reconcile_copies(self, specs: list[RuntimeSpec]) -> None:
        """Drop copies of models no runtime on this node points at.

        The whole eviction policy for the ordinary case, and the reason
        there is no LRU here: the set was never anything but a function
        of the declaration list, so a runtime deleted or repointed takes
        its copy with it.
        """
        settings = self.copy_settings()
        if not settings.usable:
            return
        if model_copies.copy_dir_overlap(settings, self._rules()):
            # agent#54 review N4: under an overlap no copy is planned, so
            # every copy would look unwanted and none in use. Copying is off,
            # and as with the toggle off the copies stay; only the person's
            # own "Delete the local copies" removes them.
            return
        keep = [
            destination
            for plan in model_copies.wanted(
                [(s.modelPath, _companions(s)) for s in specs], self._rules(), settings
            ).values()
            for destination in plan.destinations
        ]
        model_copies.remove_unwanted(settings.directory, keep, in_use=self._copies_in_use())

    def clear_copies(self) -> model_copies.ClearResult:
        """Delete every copy this node holds. Stops nothing."""
        settings = self.copy_settings()
        return model_copies.clear(settings.directory, in_use=self._copies_in_use())

    def _forget_ended(self, name: str) -> None:
        """Drop the record of a supervision loop that has already ended.
        Nothing is running, so nothing is stopped."""
        self._processes.pop(name, None)
        self._planners.pop(name, None)
        self._readiness.pop(name, None)
        self._proved_ready.pop(name, None)
        self._engine_load.pop(name, None)
        self._load_progress.forget(name)

    async def remove_and_stop(self, name: str, *, keep_conversations: bool = False) -> None:
        """Stop the engine and forget the runtime. Its saved conversations (row 15) go with
        it, unless `keep_conversations`: a declaration replaced by an edit saves them first
        and keeps them, and its next launch reads them back when nothing that shapes them
        changed."""
        await self._cancel_copy(name)
        if keep_conversations:
            await self.save_conversations(name)
        sp = self._processes.pop(name, None)
        self._planners.pop(name, None)
        self._readiness.pop(name, None)
        self._proved_ready.pop(name, None)
        self._stop_reasons.pop(name, None)
        self._speculation.pop(name, None)
        self._adapters_read.pop(name, None)
        self._engine_load.pop(name, None)
        self._forget_stop(name)
        self._copy_notes.pop(name, None)
        self._load_progress.forget(name)
        self._forget_read_back(name)
        if sp is not None:
            await sp.stop()
        if not keep_conversations:
            await asyncio.to_thread(disk_prompt_cache.remove_runtime, self.prompt_cache_root, name)
            await asyncio.to_thread(self._remove_compile_cache, name)

    def _remove_compile_cache(self, name: str) -> None:
        """Row 42: a deleted runtime's vLLM compile cache goes with it. A
        container that ran as root may have left files this account cannot
        remove: the log names the folder and why."""
        if self.data_dir is None:
            return
        folder = self.data_dir / "vllm-cache" / container_runtime.safe_name(name)
        if not folder.exists():
            return
        failed: list[str] = []
        shutil.rmtree(folder, onexc=lambda _f, path, exc: failed.append(f"{path}: {exc}"))
        if failed:
            self._log.warning(
                "%s: could not remove all of its vLLM compile cache in %s (%s); a container "
                "running as root wrote it. Remove the folder as an administrator.",
                name,
                folder,
                failed[0],
            )

    async def restart(self, name: str) -> bool:
        sp = self._processes.get(name)
        if sp is None:
            return False
        planner = self._planners.get(name)
        if planner is not None and self._copy_wanted(planner.spec):
            # **A restart is a launch, so it copies first.** Without
            # this, the most natural gesture after switching copying on
            # -- press Restart -- re-plans in place, opens the share
            # again and explains nothing, because `sp.restart()` never
            # passes through the path that makes a copy. Found on the
            # live install at step 8 of the design's build order, which
            # is the first thing that ever pressed it.
            await self.stop_one(name, reason=StopReason.operator)
            self.add_and_start(planner.spec.model_copy(update={"autoStart": True}))
            return True
        await self.save_conversations(name)
        self._forget_read_back(name)
        self._readiness.pop(name, None)
        self._proved_ready.pop(name, None)
        await sp.restart()
        return True

    def _copy_wanted(self, spec: RuntimeSpec) -> bool:
        """Whether this runtime would copy its model if started now."""
        plan = model_copies.plan_for(
            spec.modelPath, self._rules(), self.copy_settings(), companions=_companions(spec)
        )
        return plan is not None and not model_copies.copy_is_current(plan)

    async def stop_one(self, name: str, *, reason: StopReason = StopReason.operator) -> None:
        """Stop the engine but keep the runtime declared.

        Distinct from `remove_and_stop` because an engine holds GPU
        memory: an operator who wants the VRAM back needs a stop that is
        neither a delete nor a crash. `reason` is recorded so the
        dashboard can say *why* — `idle` when the gateway unloaded it.

        A person's stop (`operator`) is also remembered, which keeps it
        stopped across agent restarts until something starts it. A restart
        that stops only to start again leaves nothing behind: the start
        forgets it.
        """
        await self._cancel_copy(name)
        sp = self._processes.get(name)
        if sp is not None:
            # Row 15: a planned stop keeps the conversations it holds for the next start.
            await self.save_conversations(name)
            self._forget_read_back(name)
            await sp.stop()
            if self._processes.get(name) is not sp:
                return
            self._processes.pop(name, None)
        self._planners.pop(name, None)
        self._readiness.pop(name, None)
        self._proved_ready.pop(name, None)
        self._stop_reasons[name] = reason
        if self._stop_memory is not None and reason is StopReason.operator:
            self._stop_memory.remember_stop(name)

    async def stop_all(self) -> None:
        """Shut everything down. Best-effort — never raises."""
        if self._poll_task is not None:
            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, BaseException):
                await self._poll_task
            self._poll_task = None
        for name in list(self._copy_jobs):
            await self._cancel_copy(name)
        # Row 15: an agent stopping (an update, a reboot) keeps its engines' conversations
        # too, in the little time a service manager allows.
        await asyncio.gather(
            *(
                self.save_conversations(name, budget=_SHUTDOWN_SAVE_SECONDS)
                for name in list(self._processes)
            ),
            return_exceptions=True,
        )
        for name in list(self._reading_back):
            self._forget_read_back(name)
        await asyncio.gather(
            *(sp.stop() for sp in self._processes.values()),
            return_exceptions=True,
        )
        self._processes.clear()
        self._planners.clear()
        self._readiness.clear()
        self._proved_ready.clear()
        self._stop_reasons.clear()

    async def start_readiness_loop(self, get_specs: object) -> None:
        """Start the background readiness poll. `get_specs` is a 0-arg
        callable returning the current RuntimeSpec list, so the loop sees
        topology changes without being restarted."""
        if self._poll_task is not None:
            return
        self._poll_task = asyncio.create_task(
            self._readiness_loop(get_specs), name="runtime-readiness"
        )

    def is_running(self, name: str) -> bool:
        """Running, or on its way there.

        A runtime whose copy is still being made counts: nothing has
        been spawned yet, but a second Start would begin a second copy
        of the same 25 GB file into the same destination.
        """
        sp = self._processes.get(name)
        return (sp is not None and sp.supervising) or name in self._copy_jobs

    def host_counts(self) -> tuple[int, int, tuple[int, ...]]:
        """`(ready, on their way, engine pids)` for host history.

        On their way is copying, starting or loading. The pids are the
        launched processes only; the sampler adds their descendants.
        """
        ready = loading = 0
        pids: list[int] = []
        for name in set(self._processes) | set(self._copy_jobs):
            sp = self._processes.get(name)
            status = self._status_for(
                sp, self._readiness.get(name), copying=name in self._copy_jobs
            )
            if status is RuntimeStatus.ready:
                ready += 1
            elif status in (RuntimeStatus.copying, RuntimeStatus.starting, RuntimeStatus.loading):
                loading += 1
            if sp is not None and sp.pid is not None and sp.supervising:
                pids.append(sp.pid)
                seen = self._container_seen.get(name)
                if seen is not None and seen[0] == _run_of(sp) and seen[3] is not None:
                    # Row 42: the engine is the container's, not the CLI's child.
                    pids.append(seen[3])
        return ready, loading, tuple(pids)

    async def _cancel_copy(self, name: str) -> None:
        """Stop a copy in flight and wait for its thread to notice."""
        job = self._copy_jobs.pop(name, None)
        if job is None:
            return
        job.cancel()
        if job.task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await job.task
        self._log.info("%s: local copy cancelled", name)

    # --- read model -------------------------------------------------------

    def _rules(self) -> list[PathRule]:
        return effective_rules(
            rules_from_config(self._get_config),
            self._inherited_rules() if self._inherited_rules is not None else (),
        )

    def compose(self, spec: RuntimeSpec) -> Runtime:
        """Pair a declaration with what is observed of it."""
        sp = self._processes.get(name := spec.name)
        planner = self._planners.get(name)
        readiness = self._readiness.get(name)

        job = self._copy_jobs.get(name)
        status = self._status_for(sp, readiness, copying=job is not None)
        # Row 13: a ready engine with a drain under way is out of routing.
        drain = self.drains.view(name) if self.drains is not None else None
        if drain is not None and status is RuntimeStatus.ready and self.drains.leaving(name):
            status = RuntimeStatus.draining
        effective = (
            planner.card_launch.spec
            if planner is not None
            and planner.card_launch is not None
            and status in _PROCESS_RUNNING
            else spec
        )
        capabilities: RuntimeCapabilities | None = None
        engine_version: str | None = None
        adapter = adapter_for(spec.engine)
        argv = list(sp.last_argv) if sp is not None and sp.last_argv else []
        # MR3: what this process was started as is in the argv it was launched
        # with and nowhere else -- `/props` says nothing of it. Read for any
        # process that has one, `loading` included, so a search model is never
        # counted idle or evictable in the minutes before it answers.
        started = adapter.search_flags(argv, spec.env) if adapter is not None and argv else None
        searching = started is not None and any(started)
        if isinstance(readiness, Ready):
            capabilities = readiness.capabilities
            if started is not None:
                embeds, reranks = started
                capabilities = (capabilities or RuntimeCapabilities()).model_copy(
                    update={"embeddings": embeds, "reranking": reranks}
                )
            # CB3: whether the slots share their context is in the argv
            # this process was launched with, not in anything it reports.
            if capabilities is not None and adapter is not None and argv:
                pool = adapter.context_pool(capabilities, argv, spec.env)
                if pool is not None:
                    capabilities = capabilities.model_copy(update={"contextPoolTokens": pool})
        if planner is not None and planner.binary is not None:
            engine_version = planner.binary.version

        url = None
        if spec.port is not None:
            url = f"http://{spec.host or '127.0.0.1'}:{spec.port}"

        last_restart: datetime | None = sp.last_restart if sp is not None else None

        # A silent load that has outrun its adapter's startup budget is
        # reported on `lastError` — the contract names "a readiness probe
        # that never passed" as one of its three sources — while `status`
        # stays `loading`, because that is still the only thing a live,
        # silent process can be. Cleared the moment the engine answers.
        last_error = sp.last_error if sp is not None else None
        if last_error is None and isinstance(readiness, Loading) and readiness.past_budget:
            last_error = readiness.detail

        # Why a stopped runtime is stopped. Recorded by `stop_one`; a
        # runtime that was never started in this agent's lifetime was
        # declared `autoStart: false`, which is the only other way to be
        # `stopped` without a recorded reason.
        stop_reason: StopReason | None = None
        if status is RuntimeStatus.stopped:
            stop_reason = self._stop_reasons.get(
                name,
                StopReason.autoStart if spec.autoStart is False else StopReason.operator,
            )

        # **Only while it is loading.** A ready engine's counter keeps
        # climbing as it serves, and a bar that filled once and then
        # crept past 100% would be worse than no bar. `starting` counts:
        # llama.cpp opens its socket before it has read anything, so the
        # first seconds of a read are spent in that status.
        copy_settings = self.copy_settings()
        copy_rules = self._rules()
        resolved = resolve_local_path(spec.modelPath, copy_rules, copy_settings)
        copy_off = _copy_off_note(copy_settings, copy_rules)
        local_path = resolved.path
        load_progress: LoadProgress | None = None
        in_container = getattr(planner, "container", None) is not None
        if status in (RuntimeStatus.loading, RuntimeStatus.starting) and not in_container:
            # Not for a container: the process here is the CLI, which reads nothing.
            observed = self._load_progress.sample(
                spec.name, sp.pid if sp is not None else None, local_path
            )
            if observed is not None:
                load_progress = LoadProgress(
                    bytesRead=observed.bytes_read,
                    totalBytes=observed.total_bytes,
                    bytesPerSecond=observed.bytes_per_second,
                    source=observed.source,  # type: ignore[arg-type]
                )
        else:
            self._load_progress.forget(spec.name)

        return Runtime(
            name=spec.name,
            engine=spec.engine,
            modelPath=spec.modelPath,
            # Observed, from the current rules, every time it is read:
            # a stopped runtime shows what its next start would open.
            localPath=local_path,
            localPathSource=RuntimeLocalPathSource(resolved.source),
            # What the process that is running now was handed. Differs
            # from localPath exactly when the rules moved since it started.
            openedPath=(
                planner.opened_path if planner is not None and status in _PROCESS_RUNNING else None
            ),
            # Only when a copy was asked for and is not being used --
            # otherwise there is nothing to explain, and a note on every
            # runtime would train the operator to ignore the one that
            # matters.
            localPathNote=(
                copy_off
                if copy_off is not None and not resolved.is_copy
                else self._copy_notes.get(name)
                if not resolved.is_copy
                or self._copy_notes.get(name, "").startswith("Started from this machine's copy.")
                else None
            ),
            copyProgress=(
                CopyProgress(
                    bytesCopied=job.state.bytes_copied,
                    totalBytes=job.state.total_bytes,
                    bytesPerSecond=job.state.bytes_per_second,
                    destination=job.plan.destination,
                    files=job.state.files,
                    filesCopied=job.state.files_copied,
                )
                if job is not None
                else None
            ),
            modelAlias=spec.modelAlias or _default_alias(spec),
            mode=spec.mode,
            host=spec.host,
            port=spec.port,
            autoStart=spec.autoStart,
            autoDriver=spec.autoDriver,
            # What is in effect, which is what the gateway reads: a search model
            # that is running is never unloaded for being idle or started on
            # demand, whatever the declaration says (`RuntimeSpec.mode`).
            idleUnloadSeconds=None if searching else spec.idleUnloadSeconds,
            startOnDemand=None if searching else spec.startOnDemand,
            flags=(
                {**(effective.flags or {}), same_answer.KEY: planner.same_answer}
                if planner is not None
                and spec.engine in (EngineKind.llama_cpp, EngineKind.vllm)
                and status in _PROCESS_RUNNING
                else effective.flags
            ),
            extraArgs=spec.extraArgs,
            env=effective.env,
            workingDirectory=spec.workingDirectory,
            binary=spec.binary,
            # Row 67a: an image model's parts and LoRA stack, as declared.
            slots=spec.slots,
            loras=spec.loras,
            # Row 61: each adapter as declared, with what the engine said of it.
            adapters=self._adapters_view(spec, status),
            # Recorded by whoever declared it, reported, never read.
            profile=spec.profile,
            # Derived from the declaration: `autoDriver` means the agent
            # keeps a companion under this name (reconciled at boot).
            driver=companion_name(spec.name) if spec.autoDriver is not False else None,
            node=self.node_name_provider() if self.node_name_provider is not None else None,
            status=status,
            drain=drain,
            stopReason=stop_reason,
            url=url,  # type: ignore[arg-type]
            argv=sp.last_argv if sp is not None else None,
            pid=sp.pid if sp is not None else None,
            engineVersion=engine_version,
            effectiveLaunch=(
                StrataEffectiveLaunch.model_validate(sp.last_launch_settings)
                if spec.engine is EngineKind.strata
                and sp is not None
                and getattr(sp, "last_launch_settings", None) is not None
                else None
            ),
            capabilities=capabilities,
            chatTemplate=(
                chat_templates.confirmed(
                    readiness.chat_template, planner.chat_template if planner else None
                )
                if isinstance(readiness, Ready)
                and readiness.chat_template
                and status in (RuntimeStatus.ready, RuntimeStatus.draining)
                and sp is not None
                and sp.pid is not None
                and self._proved_ready.get(name) == _run_of(sp)
                else None
            ),
            lastRestart=last_restart,
            lastError=last_error,
            refusedBinary=planner.refused_binary if planner is not None else None,
            execTrust=planner.exec_trust if planner is not None else None,
            loadProgress=load_progress,
            speculation=self._speculation_for(spec, adapter, argv, status),
            engineLoad=self._engine_load_for(name, sp, status),
            promptCache=self._prompt_cache_for(spec, adapter, argv, status),
            diskPromptCache=self._disk_cache_for(spec, adapter, argv, status, readiness),
            lastDevices=[LastDevice(d) for d in self.device_memory.observed(spec)[0]] or None,
            startedOnFewerCards=self.device_memory.observed(spec)[1],
            container=self._container_for(name, sp, planner, status),
        )

    def _container_for(
        self,
        name: str,
        sp: SupervisedProcess | None,
        planner: _RuntimePlanner | None,
        status: RuntimeStatus,
    ) -> RuntimeContainer | None:
        """Row 42: the container this run runs in, with what `docker inspect` said."""
        container: RuntimeContainer | None = getattr(planner, "container", None)
        if container is None or sp is None:
            return None
        if status not in _PROCESS_RUNNING:
            return None
        seen = self._container_seen.get(name)
        if seen is None or seen[0] != _run_of(sp):
            return container
        return container.model_copy(
            update={"id": seen[1] or None, "digest": seen[2] or container.digest}
        )

    async def _inspect_container(self, name: str, sp: SupervisedProcess, run: _Run) -> None:
        """Once a run: the container's ID, image and main pid (row 42)."""
        planner = self._planners.get(name)
        container = getattr(planner, "container", None)
        if container is None:
            self._container_seen.pop(name, None)
            return
        seen = self._container_seen.get(name)
        if seen is not None and seen[0] == run:
            return
        found = container_runtime.current()
        if found.cli is None:
            return
        info = await asyncio.to_thread(container_runtime.inspect, found.cli, container.name)
        if info is None or self._processes.get(name) is not sp or _run_of(sp) != run:
            return
        state = info.get("State") if isinstance(info.get("State"), dict) else {}
        pid = state.get("Pid") if isinstance(state, dict) else None
        self._container_seen[name] = (
            run,
            str(info.get("Id") or "") or None,
            str(info.get("Image") or "") or None,
            # On Docker Desktop the pid is inside its virtual machine: no
            # process here is the engine's, so none is attributed.
            pid if isinstance(pid, int) and pid > 0 and not found.desktop else None,
        )

    def unattributed(self) -> str | None:
        """Why this host's GPU memory cannot be attributed to its engines, when
        a running one is a container in Docker Desktop's virtual machine."""
        # Read from the history sampler's thread: a snapshot of the planners.
        if not any(
            getattr(planner, "container", None) is not None and self.is_running(name)
            for name, planner in list(self._planners.items())
        ):
            return None
        found = container_runtime.current()
        if not found.desktop:
            return None
        return (
            "Docker Desktop runs this machine's vLLM containers in a virtual machine, so "
            "their memory is not attributed to Eugene's engines"
        )

    async def sweep_orphan_containers(
        self, *, own_port: int | None = None, own_host: str = "127.0.0.1"
    ) -> list[str]:
        """At agent start, before any runtime starts: stop every container an
        earlier run of this agent left running (row 42).

        Not when this agent's own port is held (review S6): that is a second
        agent process on the same data folder, and the containers are the
        first one's, live."""
        if self.data_dir is None:
            return []
        if own_port is not None and not ports.is_free(own_port, host=own_host, reuse_address=True):
            self._log.warning(
                "port %s is held, so another agent on this data folder may be running: its "
                "containers are left alone",
                own_port,
            )
            return []
        if not any(shutil.which(kind) for kind in ("docker", "podman")):
            return []
        found = await asyncio.to_thread(container_runtime.current)
        return await asyncio.to_thread(
            container_runtime.sweep_orphans, found, container_runtime.agent_id(self.data_dir)
        )

    def _engine_load_for(
        self, name: str, sp: SupervisedProcess | None, status: RuntimeStatus
    ) -> int | None:
        """The engine's own load of this run, while the runtime is ready."""
        seen = self._engine_load.get(name)
        if seen is None or sp is None or status is not RuntimeStatus.ready:
            return None
        return seen[1] if seen[0] == _run_of(sp) else None

    def _prompt_cache_for(
        self,
        spec: RuntimeSpec,
        adapter: EngineAdapter | None,
        argv: list[str],
        status: RuntimeStatus,
    ) -> RuntimePromptCache | None:
        """The prompt cache a runtime that holds memory was started with (row 9, PC7).

        From the command line the process was launched with; before there is one (`copying`)
        it is what the launch will pass, since the memory is promised from the moment the
        runtime is on its way up. A stopped or crashed runtime holds none, and says nothing.
        """
        if adapter is None or status not in _MEMORY_HOLDING:
            return None
        return adapter.prompt_cache_view(spec, argv)

    # --- the prompt cache on disk (row 15) ---------------------------------

    def disk_settings(self) -> disk_prompt_cache.Settings:
        if self.prompt_cache_root is None:
            return disk_prompt_cache.Settings(False, disk_prompt_cache.DEFAULT_DAYS, 0)
        return disk_prompt_cache.settings_from_config(self._get_config)

    def _managed_folder(self, name: str) -> Path | None:
        """The folder this run saves to: the one its plan made (`disk_launch`), and only
        while the running process was started with it."""
        planner = self._planners.get(name)
        launch = planner.disk_launch if planner is not None else None
        folder = launch.folder if launch is not None else None
        sp = self._processes.get(name)
        argv = getattr(sp, "last_argv", None) if sp is not None else None
        if self.prompt_cache_root is None or folder is None or not argv:
            return None
        return folder if disk_prompt_cache.folder_of(argv) == folder else None

    def active_cache_folders(self) -> list[Path]:
        """The folders running engines save to: never removed under them."""
        return [
            folder
            for name, sp in list(self._processes.items())
            if getattr(sp, "supervising", False)
            and (folder := self._managed_folder(name)) is not None
        ]

    def _slot_count(self, name: str) -> int:
        """The engine's slots, as its last ready answer said (`/props`); 1 when unknown."""
        slots = self._engine_slots.get(name)
        return slots if isinstance(slots, int) and slots >= 1 else 1

    def _disk_cache_for(
        self,
        spec: RuntimeSpec,
        adapter: EngineAdapter | None,
        argv: list[str],
        status: RuntimeStatus,
        readiness: Loading | Ready | None,
    ) -> RuntimeDiskPromptCache | None:
        """What this run does with its conversations at a planned stop, from the command
        line it was started with and the setting now (settings never lie)."""
        if (
            adapter is None
            or spec.engine is not EngineKind.llama_cpp
            or status not in _PROCESS_RUNNING
            or not argv
        ):
            return None
        started = adapter.search_flags(argv, spec.env)
        if started is not None and any(started):
            return None
        settings = self.disk_settings()
        folder = disk_prompt_cache.folder_of(argv)
        if folder is not None and not disk_prompt_cache.is_managed(self.prompt_cache_root, folder):
            return RuntimeDiskPromptCache(
                saving=False,
                conversations=0,
                bytes=0,
                note=(
                    f"Saving is set by hand ({disk_prompt_cache.FLAG}), so Eugene does not save "
                    "conversations or read them back."
                ),
            )
        if folder is None:
            planner = self._planners.get(spec.name)
            launch = planner.disk_launch if planner is not None else None
            note = launch.note if launch is not None else None
            if settings.enabled and (note is None or note == disk_prompt_cache.NOTE_OFF):
                note = "Turned on after this run started: it applies at the next start."
            return RuntimeDiskPromptCache(saving=False, conversations=0, bytes=0, note=note)
        count, size = disk_prompt_cache.folder_usage(folder, slots=self._slot_count(spec.name))
        if not settings.enabled:
            return RuntimeDiskPromptCache(
                saving=False,
                conversations=count,
                bytes=size,
                note="Turned off: this run saves nothing, and its saved conversations are deleted.",
            )
        return RuntimeDiskPromptCache(
            saving=True, conversations=count, bytes=size, note=self._save_notes.get(spec.name)
        )

    async def save_conversations(self, name: str, *, budget: float = _SAVE_SECONDS) -> int:
        """Before a planned stop: see `_save_conversations`. Never raises: a stop never
        fails, or waits, for a save that went wrong."""
        if self.prompt_cache_root is None:
            return 0
        try:
            return await self._save_conversations(name, budget=budget)
        except Exception as exc:
            self._log.warning("runtime %s: saved no conversations to disk: %s", name, exc)
            return 0

    async def _save_conversations(self, name: str, *, budget: float) -> int:
        """Before a planned stop: the conversations a ready engine holds, to its folder.

        Only a ready engine with Eugene's folder, while the setting is on. A slot that is
        answering is skipped rather than waited for. Never raises: a stop never fails for a
        save. The number saved."""
        sp = self._processes.get(name)
        planner = self._planners.get(name)
        folder = self._managed_folder(name)
        if (
            sp is None
            or planner is None
            or sp.pid is None
            or folder is None
            or not isinstance(self._readiness.get(name), Ready)
        ):
            return 0
        settings = self.disk_settings()
        if not settings.enabled:
            return 0
        adapter = adapter_for(planner.spec.engine)
        if adapter is None:
            return 0
        spec = planner.spec
        base = f"http://{spec.host or '127.0.0.1'}:{spec.port}"
        names: dict[int, str] = {}

        def filename_for(slot: int) -> str:
            names[slot] = disk_prompt_cache.new_name(slot)
            return disk_prompt_cache.part_name(names[slot])

        started = time.perf_counter()
        await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
        per_token = await asyncio.to_thread(disk_prompt_cache.bytes_per_token, folder)
        skip = self._room_for(name, folder, settings, per_token, budget)
        result = await adapter.save_slots(base, filename_for, budget=budget, skip=skip)
        if result.error is not None:
            self._log.warning("runtime %s: saved no conversations to disk: %s", name, result.error)
            self._save_notes[name] = f"The last stop saved nothing: {result.error}."
            return 0
        kept = size = 0
        problems: list[str] = []
        for save in result.saves:
            if save.error is not None or save.filename is None:
                self._log.warning(
                    "runtime %s: the conversation in slot %d was not saved: %s",
                    name,
                    save.slot,
                    save.error,
                )
                problems.append(str(save.error))
                if save.timed_out and save.tokens:
                    self._too_slow[name] = min(self._too_slow.get(name, save.tokens), save.tokens)
                if save.slot in names:
                    disk_prompt_cache.discard(
                        folder / disk_prompt_cache.part_name(names[save.slot])
                    )
                continue
            path = await asyncio.to_thread(
                disk_prompt_cache.finish, folder, names[save.slot], save.tokens
            )
            if path is None:
                problems.append("it could not be kept")
                continue
            written = path.stat().st_size if path.exists() else 0
            free = await asyncio.to_thread(disk_prompt_cache.free_bytes, folder)
            if free is not None and free < settings.min_free_bytes:
                # Written with no size to go by (a first save): it took the disk below the
                # floor, so it goes again (review S6).
                disk_prompt_cache.discard(path)
                floor = settings.min_free_bytes // disk_prompt_cache.GIB
                problems.append(f"it left less than {floor} GB free on this disk")
                continue
            kept += 1
            size += written
            if save.seconds and save.seconds > 0.05 and written:
                self._write_rate[name] = written / save.seconds
        await asyncio.to_thread(disk_prompt_cache.prune, folder, self._slot_count(name))
        await asyncio.to_thread(
            disk_prompt_cache.sweep,
            self.prompt_cache_root,
            settings,
            active=self.active_cache_folders(),
        )
        if problems:
            more = f" ({len(problems) - 1} more)" if len(problems) > 1 else ""
            self._save_notes[name] = (
                f"The last stop did not save {len(problems)} conversation"
                f"{'s' if len(problems) != 1 else ''}: {problems[0]}{more}."
            )
        else:
            self._save_notes.pop(name, None)
        if result.saves:
            self._log.info(
                "runtime %s: saved %d conversation(s) to disk (%.1f MiB) in %.1f s",
                name,
                kept,
                size / 1024**2,
                time.perf_counter() - started,
            )
        return kept

    def _room_for(
        self,
        name: str,
        folder: Path,
        settings: disk_prompt_cache.Settings,
        per_token: float | None,
        budget: float,
    ) -> Callable[[int, int, float], str | None]:
        """Review S6: why the next slot is not saved, asked just before each save. The folder
        is beside agent.yaml and node.yaml, so a save never takes the disk below the floor,
        never writes more than the cap, and is not tried when it cannot finish in time."""
        floor_gb = settings.min_free_bytes // disk_prompt_cache.GIB

        def skip(slot: int, tokens: int, left: float) -> str | None:
            estimate = tokens * per_token if per_token else None
            free = disk_prompt_cache.free_bytes(folder)
            if free is not None and free - (estimate or 0) < settings.min_free_bytes:
                return f"the disk would have less than {floor_gb} GB free"
            if estimate is not None and estimate > settings.cap_bytes:
                gib = disk_prompt_cache.GIB
                return (
                    f"it would take about {estimate / gib:.1f} GiB, more than the "
                    f"{settings.cap_bytes // gib} GiB cap"
                )
            slow = self._too_slow.get(name)
            if slow is not None and tokens >= slow:
                return (
                    f"a save of {slow} tokens did not finish in time before, so one of "
                    f"{tokens} is not tried"
                )
            rate = self._write_rate.get(name)
            if estimate is not None and rate and estimate / rate > left:
                return (
                    f"it would take about {estimate / rate:.0f} s, more than the "
                    f"{left:.0f} s left of {budget:.0f} s"
                )
            return None

        return skip

    def _forget_read_back(self, name: str) -> None:
        self._read_back.pop(name, None)
        self._engine_slots.pop(name, None)
        running = self._reading_back.pop(name, None)
        if running is not None and not running[1].done():
            running[1].cancel()
        warm = self._warm_ups.pop(name, None)
        if warm is not None and warm.task is not None and not warm.task.done():
            warm.task.cancel()

    def _warming_now(
        self,
        spec: RuntimeSpec,
        sp: SupervisedProcess,
        run: _Run,
        adapter: EngineAdapter,
        base: str,
    ) -> Loading | NotAnswering | None:
        """Row 67a-4: an engine whose model loads at its first piece of work
        stays `loading` until that work is done (`EngineAdapter.warm_up`), once
        per run. None once it succeeded. A failure ends the process as a failed
        start (`SupervisedProcess.fail_start`), with the engine's own words and
        what its output says."""
        name = spec.name
        warm = self._warm_ups.get(name)
        if warm is None or warm.run != run:
            if warm is not None and warm.task is not None and not warm.task.done():
                warm.task.cancel()
            task = asyncio.create_task(adapter.warm_up(base), name=f"warm-up:{name}")
            self._warm_ups[name] = _WarmUp(run=run, task=task, started=time.perf_counter())
            self._log.info("runtime %s: %s", name, adapter.warm_up_detail)
            return Loading(detail=adapter.warm_up_detail)
        if warm.done:
            return None if warm.error is None else NotAnswering(detail=warm.error, reached=True)
        running = warm.task
        assert running is not None
        if not running.done():
            return Loading(detail=adapter.warm_up_detail)
        warm.done = True
        warm.task = None
        seconds = time.perf_counter() - warm.started
        try:
            error = running.result()
        except asyncio.CancelledError:
            error = "the first piece of work was cancelled before it ended"
        except Exception as exc:
            self._log.exception("runtime %s: the warm-up raised", name)
            error = f"the first piece of work failed: {type(exc).__name__}: {exc}"
        if error is None:
            self._log.info("runtime %s: warm-up done in %.1f s; ready", name, seconds)
            return None
        planner = self._planners.get(name)
        tail = getattr(sp, "output_tail", "") or ""
        explained = planner.explain_exit(1, tail) if planner is not None and tail else None
        if explained and explained not in error:
            error = f"{error}. {explained}"
        warm.error = error
        self._log.error("runtime %s: warm-up failed after %.1f s: %s", name, seconds, error)
        stopping = asyncio.create_task(sp.fail_start(error), name=f"failed-start:{name}")
        self._failing.add(stopping)
        stopping.add_done_callback(self._failing.discard)
        return NotAnswering(detail=error, reached=True)

    def _reading_back_now(
        self, spec: RuntimeSpec, sp: SupervisedProcess, run: _Run, adapter: EngineAdapter
    ) -> Loading | None:
        """While a ready engine's saved conversations are read back, it stays `loading`, so
        no gateway sends it a turn first. None once done, or when there is nothing to read."""
        name = spec.name
        if self._read_back.get(name) == run:
            return None
        running = self._reading_back.get(name)
        if running is not None and running[0] == run:
            return Loading(detail="Reading saved conversations back from disk")
        folder = self._managed_folder(name)
        if (
            folder is None
            or not self.disk_settings().enabled
            or not disk_prompt_cache.saved(folder)
        ):
            self._read_back[name] = run
            return None
        base = f"http://{spec.host or '127.0.0.1'}:{spec.port}"
        task = asyncio.create_task(
            self._read_back_into(name, run, adapter, base, folder), name=f"read-back:{name}"
        )
        self._reading_back[name] = (run, task)
        return Loading(detail="Reading saved conversations back from disk")

    async def _read_back_into(
        self, name: str, run: _Run, adapter: EngineAdapter, base: str, folder: Path
    ) -> None:
        """The newest saved conversations into the slots, one each (`restore_order`)."""
        started = time.perf_counter()
        done = tried = 0
        try:
            # The limits first, so an expired file is never read back.
            await asyncio.to_thread(
                disk_prompt_cache.sweep,
                self.prompt_cache_root,
                self.disk_settings(),
                active=self.active_cache_folders(),
            )
            files = await asyncio.to_thread(disk_prompt_cache.saved, folder)
            for slot, item in disk_prompt_cache.restore_order(files, self._slot_count(name)):
                left = _READ_BACK_SECONDS - (time.perf_counter() - started)
                if left <= 0:
                    self._log.warning(
                        "runtime %s: stopped reading saved conversations back after %.0f s",
                        name,
                        _READ_BACK_SECONDS,
                    )
                    break
                tried += 1
                result = await adapter.restore_slot(base, slot, item.path.name, budget=left)
                if result.error is None:
                    # Not marked used (review S2): a file read back and never continued
                    # still expires its days after it was saved. A continued conversation
                    # is saved anew at the next stop.
                    done += 1
                elif result.refused:
                    # The engine said the file is not one it can use: never tried again.
                    await asyncio.to_thread(disk_prompt_cache.discard, item.path)
                    self._log.warning(
                        "runtime %s: deleted saved conversation %s, which the engine refused: %s",
                        name,
                        item.path.name,
                        result.error,
                    )
                else:
                    self._log.warning(
                        "runtime %s: could not read saved conversation %s back: %s",
                        name,
                        item.path.name,
                        result.error,
                    )
            if tried:
                self._log.info(
                    "runtime %s: read %d of %d saved conversation(s) back in %.1f s",
                    name,
                    done,
                    tried,
                    time.perf_counter() - started,
                )
        except Exception:
            self._log.exception("runtime %s: reading saved conversations back failed", name)
        finally:
            current = self._reading_back.get(name)
            if current is not None and current[0] == run:
                self._reading_back.pop(name, None)
                self._read_back[name] = run

    async def sweep_prompt_cache(self, declared: Sequence[str] | None) -> None:
        """Apply the limits now (`disk_prompt_cache.sweep`)."""
        if self.prompt_cache_root is None:
            return
        settings = self.disk_settings()
        self._last_sweep = time.perf_counter()
        self._swept_with = settings
        await asyncio.to_thread(
            disk_prompt_cache.sweep,
            self.prompt_cache_root,
            settings,
            declared=declared,
            active=self.active_cache_folders(),
        )

    async def _sweep_when_due(self, specs: list[RuntimeSpec]) -> None:
        """At start, every hour, and as soon as a limit or the switch changes."""
        if self.prompt_cache_root is None:
            return
        due = (
            self._last_sweep is None
            or time.perf_counter() - self._last_sweep > _SWEEP_SECONDS
            or self.disk_settings() != self._swept_with
        )
        if due:
            await self.sweep_prompt_cache([s.name for s in specs])

    def clear_prompt_cache(self) -> disk_prompt_cache.Cleared:
        return disk_prompt_cache.clear(self.prompt_cache_root)

    def _speculation_for(
        self,
        spec: RuntimeSpec,
        adapter: EngineAdapter | None,
        argv: list[str],
        status: RuntimeStatus,
    ) -> RuntimeSpeculation | None:
        if adapter is None:
            return None
        view = adapter.speculation_view(spec, argv)
        if view is None:
            return None
        sp = self._processes.get(spec.name)
        counters = self._speculation.get(spec.name) if status in _PROCESS_RUNNING else None
        if counters is not None and sp is not None and counters[0] == _run_of(sp):
            view.draftedTokens, view.acceptedTokens = counters[2], counters[3]
        return view

    def _status_for(
        self,
        sp: SupervisedProcess | None,
        readiness: Loading | Ready | None,
        *,
        copying: bool = False,
    ) -> RuntimeStatus:
        """Map loop state + readiness onto the wire enum.

        The interesting half is `starting` vs `loading` vs `ready`: the
        loop cannot tell those apart — as far as it knows the child is
        simply alive — so the readiness observation supplies the
        distinction. This is the same shape as the component mapping,
        which pairs loop state with a /healthz observation.
        """
        if copying:
            # Before `sp` exists at all: this node is making its local
            # copy of the model file. Reported ahead of everything else
            # because `sp is None` would otherwise read as `stopped`,
            # which says the operator asked for this -- and they asked
            # for the opposite.
            return RuntimeStatus.copying
        if sp is None:
            # Declared but not running: autoStart false, or explicitly
            # stopped. Not an error.
            return RuntimeStatus.stopped
        if sp.state == ProcessState.crashed:
            return RuntimeStatus.crashed
        if sp.state == ProcessState.exited:
            return RuntimeStatus.exited
        if sp.state == ProcessState.not_spawnable:
            # Unreachable for engines — `_RuntimePlanner.plan` never
            # returns None — but mapping it to `stopped` would claim the
            # operator asked for this.
            return RuntimeStatus.crashed
        if isinstance(readiness, Ready):
            return RuntimeStatus.ready
        if isinstance(readiness, Loading):
            return RuntimeStatus.loading
        return RuntimeStatus.starting

    # --- internals --------------------------------------------------------

    async def _readiness_loop(self, get_specs: object) -> None:
        try:
            while True:
                specs: list[RuntimeSpec] = get_specs()  # type: ignore[operator]
                await self._reconcile_copies_if_changed(specs)
                try:
                    await self._sweep_when_due(specs)
                except Exception:
                    self._log.exception("the prompt cache on disk could not apply its limits")
                await asyncio.gather(
                    *(self._probe_one(s) for s in specs),
                    return_exceptions=True,
                )
                await asyncio.sleep(_READINESS_POLL_SECONDS)
        except asyncio.CancelledError:
            return

    async def _reconcile_copies_if_changed(self, specs: list[RuntimeSpec]) -> None:
        """Drop copies nothing points at, when the declarations change.

        Hung off this loop because it is the one place that already sees
        the current declaration list. Gated on the set actually changing
        so the common case costs a set comparison rather than a walk of
        the copy directory every two seconds -- which on a spinning disk
        holding 200 GB of models is not free.
        """
        declared = {path for s in specs for path in (s.modelPath, *_companions(s))}
        if declared == self._last_declared:
            return
        self._last_declared = declared
        with contextlib.suppress(OSError):
            await asyncio.to_thread(self.reconcile_copies, specs)

    async def _probe_one(self, spec: RuntimeSpec) -> None:
        sp = self._processes.get(spec.name)
        if sp is None or spec.port is None:
            return
        if sp.pid is None:
            self._readiness.pop(spec.name, None)
            self._proved_ready.pop(spec.name, None)
            return
        adapter = adapter_for(spec.engine)
        if adapter is None:
            return
        started_at = _run_of(sp)
        base = f"http://{spec.host or '127.0.0.1'}:{spec.port}"
        established = started_at[0] is not None and self._proved_ready.get(spec.name) == started_at
        # A credential the engine was started with (Kev's `KEV_API_KEY`):
        # passed only when there is one, so every other engine's probe
        # is called exactly as before.
        headers = adapter.readiness_headers(spec)
        outcome = await (
            adapter.probe_readiness(base, established=established, headers=headers)
            if headers
            else adapter.probe_readiness(base, established=established)
        )
        if self._processes.get(spec.name) is not sp or _run_of(sp) != started_at or sp.pid is None:
            return
        # The probe saw the network. This is where what the supervisor
        # knows — the pid is alive, and for how long — is added: for an
        # engine that answers nothing while it loads, alive-and-refusing
        # IS loading, and only this side of the split can say so.
        elapsed: float | None = None
        if sp.last_restart is not None:
            elapsed = (datetime.now(UTC) - sp.last_restart).total_seconds()
        outcome = interpret_readiness(
            adapter,
            outcome,
            process_alive=sp.pid is not None,
            elapsed_seconds=elapsed,
        )
        if isinstance(outcome, Ready) and adapter.warms_up:
            warming = self._warming_now(spec, sp, started_at, adapter, base)
            if warming is not None:
                outcome = interpret_readiness(
                    adapter, warming, process_alive=True, elapsed_seconds=elapsed
                )
        if isinstance(outcome, Ready):
            self._engine_slots[spec.name] = (
                outcome.capabilities.parallelSlots if outcome.capabilities is not None else None
            )
            # Row 15: its saved conversations go back into its slots before any gateway
            # is told it is ready.
            reading = self._reading_back_now(spec, sp, started_at, adapter)
            if reading is not None:
                outcome = reading
        sp.observe_readiness(isinstance(outcome, Ready))
        if isinstance(outcome, Ready) and started_at[0] is not None:
            self._proved_ready[spec.name] = started_at
        if isinstance(outcome, Ready | Loading):
            self._readiness[spec.name] = outcome
        else:
            self._readiness[spec.name] = None
        if isinstance(outcome, Ready) and speculation.in_argv(sp.last_argv or []):
            await self._read_speculation(spec, adapter, base, started_at)
        if isinstance(outcome, Ready) and spec.adapters and adapter.loads_adapters:
            read = self._adapters_read.get(spec.name)
            if read is None or read[0] != started_at:
                listed = await adapter.read_adapters(base)
                if self._processes.get(spec.name) is sp and _run_of(sp) == started_at:
                    self._adapters_read[spec.name] = (started_at, listed)
        if isinstance(outcome, Ready):
            load = await adapter.read_load(base)
            if self._processes.get(spec.name) is sp and _run_of(sp) == started_at:
                self._engine_load[spec.name] = (started_at, load)
        else:
            self._engine_load.pop(spec.name, None)
        await self._inspect_container(spec.name, sp, started_at)

    def _adapters_view(
        self, spec: RuntimeSpec, status: RuntimeStatus
    ) -> list[RuntimeAdapter] | None:
        """Row 61: each declared adapter, and whether the running engine lists
        it. llama-server numbers its adapters in `--lora` order, so the entry
        at an adapter's place is its own when it names the same file."""
        if not spec.adapters:
            return None
        sp = self._processes.get(spec.name)
        read = self._adapters_read.get(spec.name)
        listed: list[tuple[int, str]] | None = None
        if (
            status in _PROCESS_RUNNING
            and sp is not None
            and read is not None
            and read[0] == _run_of(sp)
        ):
            listed = read[1]
        out: list[RuntimeAdapter] = []
        for index, entry in enumerate(spec.adapters):
            loaded: bool | None = None
            engine_id: int | None = None
            if listed is not None:
                found = listed[index] if index < len(listed) else None
                loaded = found is not None and _same_file_name(found[1], entry.path)
                engine_id = found[0] if loaded and found is not None else None
            out.append(
                RuntimeAdapter(
                    name=entry.name,
                    path=entry.path,
                    rank=entry.rank,
                    loaded=loaded,
                    engineId=engine_id,
                )
            )
        return out

    async def _read_speculation(
        self, spec: RuntimeSpec, adapter: EngineAdapter, base: str, started_at: _Run
    ) -> None:
        """The engine's drafted and accepted token counts, for the run's
        acceptance rate (SD1). A fact on the screen, never a decision."""
        last = self._speculation.get(spec.name)
        if last is not None and last[0] != started_at:
            last = None
        now = time.perf_counter()
        if last is not None and now - last[1] < _SPECULATION_READ_SECONDS:
            return
        counters = await adapter.read_speculation(base)
        if counters is None:
            # Kept as it was: a slow `/metrics` under load is not a reset.
            if last is None:
                self._speculation[spec.name] = (started_at, now, None, None)
            return
        self._speculation[spec.name] = (started_at, now, *counters)


#: One run of a runtime's process: when it was spawned, and which spawn it was. The time
#: alone does not tell two runs apart on Windows under Python 3.12 (15.6 ms ticks).
_Run = tuple[datetime | None, int]


@dataclass
class _WarmUp:
    """Row 67a-4: one run's warm-up: running (`task`), or done, with its
    error if it failed."""

    run: _Run
    task: asyncio.Task[str | None] | None
    started: float
    done: bool = False
    error: str | None = None


def _run_of(sp: SupervisedProcess) -> _Run:
    return (sp.last_restart, sp.spawns)


def _same_file_name(opened: str, declared: str) -> bool:
    """The engine reports the path it was given, which is this node's
    spelling; the declaration keeps the Library's. Their last parts agree."""

    def last(path: str) -> str:
        return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]

    return last(opened) == last(declared)


# One installer per engine, created on demand and kept for the life of the
# process so a terminal install state survives long enough for a UI that
# reconnects afterwards to read how it ended.
_INSTALLERS: dict[EngineKind, EngineInstaller] = {}


#: Row 73: the managed vLLM install, beside the image pull (`_INSTALLERS`).
_VLLM_MANAGED: list[vllm_managed.VllmInstaller] = []


def running_vllm_versions(app: Any) -> set[str]:
    """The vLLM versions this node's runtimes run now, as the supervisor
    reports them (`engineVersion`): a version a process runs from is never
    removed (row 73)."""
    state = getattr(app.state, "agent_state", None)
    supervisor = getattr(app.state, "runtime_supervisor", None)
    if state is None or supervisor is None:
        return set()
    found: set[str] = set()
    for spec in state.list_runtime_specs():
        if spec.engine is not EngineKind.vllm or not supervisor.is_running(spec.name):
            continue
        version = getattr(supervisor.compose(spec), "engineVersion", None)
        if version:
            found.add(str(version))
    return found


def record_vllm_compiler(state: Any, plan: Any) -> None:
    """Record the C compiler a managed vLLM install uses as `vllmCCompiler`,
    so the setting reads back as the compiler in effect and every vLLM
    start gets it as CC (call 73-C1). Every install records it: the Engines
    page's, a one-click run's and an update's."""
    if not isinstance(plan, vllm_managed.VllmPlan) or not plan.compiler:
        return
    if state.get_config(vllm_managed.CONFIG_COMPILER) == plan.compiler:
        return
    from ._generated.common_models import ConfigUpdateRequest

    state.apply_config_patch(
        ConfigUpdateRequest.model_validate({vllm_managed.CONFIG_COMPILER: plan.compiler})
    )


def vllm_installers() -> list[EngineInstaller]:
    """Every vLLM installer this process made: the image pull and the managed
    install (row 73)."""
    found: list[EngineInstaller] = list(_VLLM_MANAGED)
    image = _INSTALLERS.get(EngineKind.vllm)
    if image is not None:
        found.append(image)
    return found


def _managed_vllm_installer(get_config: ConfigGetter | None) -> vllm_managed.VllmInstaller:
    if not _VLLM_MANAGED:
        adapter = adapter_for(EngineKind.vllm)
        assert adapter is not None
        _VLLM_MANAGED.append(
            vllm_managed.VllmInstaller(
                adapter.managed_store(), root=engine_root(), get_config=get_config
            )
        )
    installer = _VLLM_MANAGED[0]
    if get_config is not None:
        installer.get_config = get_config
    return installer


def installer_for(
    kind: EngineKind, get_config: ConfigGetter | None = None, *, variant: str | None = None
) -> EngineInstaller | None:
    """The installer for `kind`. vLLM has two (row 73): `variant` `container`
    is the image pull, `managed` the private environment; with no variant,
    the one running, else the one started last, else the managed one where
    it is offered."""
    adapter = adapter_for(kind)
    if adapter is None:
        return None
    if kind is EngineKind.vllm and variant != CONTAINER_VARIANT:
        if variant == vllm_managed.VARIANT:
            return _managed_vllm_installer(get_config)
        made = vllm_installers()
        running = [i for i in made if i.running]
        if running:
            return running[0]
        started = [(i.snapshot(), i) for i in made if i.snapshot() is not None]
        if started:
            return max(
                started,
                key=lambda pair: (
                    pair[0].startedAt.timestamp() if pair[0] and pair[0].startedAt else 0.0
                ),
            )[1]
        if vllm_managed.offered_here():
            return _managed_vllm_installer(get_config)
    existing = _INSTALLERS.get(kind)
    if existing is not None and kind is EngineKind.strata and get_config is not None:
        existing.finish_note = _strata_finish_note(get_config)
    if existing is None:
        if kind is EngineKind.strata:
            from .engines.strata_install import StrataInstaller

            existing = StrataInstaller(adapter.managed_store(), kind)
            if get_config is not None:
                existing.finish_note = _strata_finish_note(get_config)
        elif kind is EngineKind.vllm:
            # Row 42: the one vLLM install Eugene makes is its container image.
            existing = ImageInstaller(ImageStore(engine_root()), kind)
        else:
            existing = EngineInstaller(adapter.managed_store(), kind)
        _INSTALLERS[kind] = existing
    return existing


def _strata_finish_note(get_config: ConfigGetter) -> Callable[[], str | None]:
    def note() -> str | None:
        from . import drives

        settings = model_copies.settings_from_config(get_config)
        return drives.strata_install_note(settings.directory if settings.usable else None)

    return note


async def close_installers() -> None:
    """Cancel anything in flight at shutdown."""
    for installer in [*_INSTALLERS.values(), *_VLLM_MANAGED]:
        await installer.aclose()
    _INSTALLERS.clear()
    _VLLM_MANAGED.clear()


#: Builds to fetch again, beside the managed builds (row 8, R8-ENGINES-COPY).
#: The move of a Mac's per-user install to its daemon copies the person's
#: engine builds, keeps one only when every file matches the record made
#: when it was downloaded, and removes and lists the rest here.
REFETCH_NAME = "refetch.json"


async def refetch_listed_builds() -> list[str]:
    """Fetch again each build listed in `<engine root>/refetch.json`.

    The same install as the console's: the release's own archives,
    verified against upstream's digests. A version upstream no longer has
    for this host is replaced by the newest that it does. An entry whose
    fetch fails stays listed, and the next start tries again; the list goes
    once nothing is left in it. Returns what was installed."""
    from .engines.acquisition import engine_root

    marker = engine_root() / REFETCH_NAME
    if marker.is_symlink() or not marker.is_file():
        return []
    try:
        listed = json.loads(marker.read_text(encoding="utf-8")).get("builds") or []
    except (OSError, ValueError, AttributeError) as e:
        log.warning("could not read %s, so no engine build was fetched again: %s", marker, e)
        return []
    installed: list[str] = []
    remaining: list[dict[str, Any]] = []
    for entry in listed:
        if not isinstance(entry, dict):
            continue
        try:
            kind = EngineKind(str(entry.get("engine")))
        except ValueError:
            continue
        installer = installer_for(kind)
        if installer is None:
            continue
        version = str(entry["version"]) if entry.get("version") else None
        variant = str(entry["variant"]) if entry.get("variant") else None
        plan = await asyncio.to_thread(plan_for, kind, version=version, variant=variant)
        if isinstance(plan, Unavailable) and version is not None:
            plan = await asyncio.to_thread(plan_for, kind)
        if isinstance(plan, Unavailable | ImagePlan | vllm_managed.VllmPlan):
            why = plan.reason if isinstance(plan, Unavailable) else "not a build"
            log.warning("%s %s was not fetched again: %s", kind.value, version or "", why)
            remaining.append(entry)
            continue
        try:
            installer.start(plan)
        except AcquisitionError as e:
            log.warning("%s %s was not fetched again: %s", kind.value, plan.version, e)
            remaining.append(entry)
            continue
        done = await installer.wait()
        if done is not None and done.state is State.done:
            log.info(
                "fetched %s %s again (a move could not check its copy)", kind.value, plan.version
            )
            installed.append(f"{kind.value} {plan.version}")
        else:
            log.warning(
                "%s %s was not fetched again: %s",
                kind.value,
                plan.version,
                (done.error if done is not None else None) or "the install did not finish",
            )
            remaining.append(entry)
    if remaining:
        marker.write_text(json.dumps({"builds": remaining}, indent=2), encoding="utf-8")
    else:
        marker.unlink(missing_ok=True)
    return installed


def _manual_reason(adapter: EngineAdapter, manual: ManualInstall | None) -> str:
    """Why we will not install a `manual` engine, written so the 422 from
    the install endpoint still tells the operator what to do."""
    parts = [
        # Row 73: Eugene installs vLLM where its builds run, on Linux.
        "vllm is installed by the operator on this machine: Eugene installs vLLM on Linux only."
        if adapter.kind is EngineKind.vllm
        else f"{adapter.kind.value} is installed by the operator, not by this agent: its unit "
        f"of installation is a Python environment, which is not something we can fetch "
        f"and verify."
    ]
    if manual is not None:
        if manual.command:
            parts.append(f"For this host: `{manual.command}`.")
        if manual.notes:
            parts.append(manual.notes)
        parts.append(f"Upstream's install page: {manual.docsUrl}")
    return " ".join(parts)


def plan_for(
    kind: EngineKind,
    *,
    version: str | None = None,
    host: HostAccelerator | None = None,
    variant: str | None = None,
    get_config: ConfigGetter | None = None,
    compiler: str | None = None,
) -> AcquisitionPlan | ImagePlan | vllm_managed.VllmPlan | Unavailable:
    """What we would fetch for this host, or why we cannot.

    A `manual` engine is always `Unavailable`, on every host, and the
    reason carries the install command — that is what makes the install
    endpoint's 422 an answer rather than a refusal.

    Otherwise adapter-specific by necessity — asset naming is engine
    knowledge, the same kind as argv construction — so this dispatches
    rather than generalising over an interface with one implementation.

    **`host` is passed in by a caller that already resolved it** (review
    §6.1 #5). `detect_host()` shells out to a vendor tool with a 5 s cap
    per probe and is not cached, and `GET /v1/engines` used to reach it
    three times per request — once here, once in `_acquisition_for`, and
    once more for the manual engine's install command. Defaulted rather
    than required so the install route, which resolves nothing else,
    keeps its one call.
    """
    detected = host if host is not None else detect_host()
    adapter = adapter_for(kind)
    if kind is EngineKind.vllm and variant == CONTAINER_VARIANT:
        return container_plan(detected, get_config)
    if kind is EngineKind.vllm and vllm_managed.offered_here():
        # Row 73: vLLM in a private Python environment, on Linux.
        if variant not in (None, vllm_managed.VARIANT):
            return Unavailable(
                reason=f"vLLM installs as {vllm_managed.VARIANT!r} or {CONTAINER_VARIANT!r}, "
                f"not {variant!r}."
            )
        return vllm_managed.plan(
            detected, version=version, get_config=get_config, compiler=compiler
        )
    if kind is EngineKind.strata:
        from .engines.strata_install import plan

        return plan(detected, version, variant)
    if adapter is not None and adapter.install_policy is Policy.manual:
        reason = _manual_reason(adapter, adapter.manual_install(detected))
        if kind is EngineKind.vllm:
            reason += (
                " Or pull its official container image with Docker or Podman: "
                "install with variant container."
            )
        return Unavailable(reason=reason)
    if adapter is None or adapter.releases is None:
        return Unavailable(
            reason=f"engine {kind.value!r} has no managed-install support in this build"
        )

    if version is None:
        # The newest build that carries THIS host's assets, which since
        # 2026-09-15 is not always the newest build with assets: a release
        # mid-upload has some and not ours.
        return adapter.plan_latest(detected, variant=variant)
    return adapter.plan_build(detected, version, variant=variant)


#: Row 42: the install variant that pulls vLLM's container image.
CONTAINER_VARIANT = "container"


def container_plan(
    host: HostAccelerator, get_config: ConfigGetter | None = None
) -> ImagePlan | Unavailable:
    """The pull an install of vLLM's container makes here, or why it cannot."""
    found = container_runtime.current()
    if not found.usable or found.cli is None or found.kind is None:
        return Unavailable(
            reason=" ".join(
                part
                for part in (found.error or "No container runtime answered.", found.fix)
                if part
            )
        )
    try:
        choice = vllm_container.image_choice(get_config, host)
    except ValueError as exc:
        return Unavailable(reason=str(exc))
    return ImagePlan(
        cli=found.cli,
        kind=found.kind,
        image=choice.image,
        version=choice.version,
        variant=choice.variant,
    )


def _container_for_engine(
    host: HostAccelerator, get_config: ConfigGetter | None
) -> EngineContainer:
    """`EngineDescriptor.container` for vLLM (row 42)."""
    found = container_runtime.current()
    reason: str | None = None
    try:
        choice: vllm_container.ImageChoice | None = vllm_container.image_choice(get_config, host)
    except ValueError as exc:
        choice, reason = None, str(exc)
    if not found.usable:
        reason = (
            " ".join(p for p in (found.error, found.fix) if p) or "No container runtime answered."
        )
    pinned = vllm_container.pinned_for(host)
    return EngineContainer(
        image=choice.image if choice is not None else pinned.image,
        version=choice.version if choice is not None else None,
        source=choice.source if choice is not None else None,
        variant=choice.variant if choice is not None else None,
        untested=(choice.untested or None) if choice is not None else None,
        installable=found.usable and choice is not None,
        reason=reason,
        pulled=ImageStore(engine_root()).view(),
    )


def _vllm_acquisition(host: HostAccelerator, get_config: ConfigGetter | None) -> EngineAcquisition:
    """Row 73: the managed vLLM offer on Linux. The C compiler is reported
    whether or not one is found: the page asks for it when it is absent, and
    the install route refuses without one."""
    offer = vllm_managed.plan(host, version=None, get_config=get_config, require_compiler=False)
    compiler = vllm_managed.find_compiler(get_config)
    pinned = vllm_managed.pins().vllm
    if isinstance(offer, Unavailable):
        return EngineAcquisition(
            policy=Policy.managed,
            installable=False,
            reason=offer.reason,
            detected=host,
            latestVersion=pinned,
            cCompiler=compiler,
        )
    return EngineAcquisition(
        policy=Policy.managed,
        installable=True,
        variant=offer.variant,
        reason=vllm_managed.offer_note(offer.recipe, offer.version),
        detected=host,
        latestVersion=pinned,
        cCompiler=compiler,
    )


def _acquisition_for(
    kind: EngineKind, host: HostAccelerator, get_config: ConfigGetter | None = None
) -> EngineAcquisition:
    """The acquisition half of an `EngineDescriptor`.

    Never raises and never blocks on the network beyond the release cache:
    this backs `GET /v1/engines`, which the UI polls, and a failed upstream
    check has to leave the panel stale rather than turn it into an error.

    `host` is required rather than optional here, unlike `plan_for`'s:
    this function has exactly one caller and the whole point is that the
    caller resolved the host once for every adapter.
    """
    adapter = adapter_for(kind)
    detected = host

    if adapter is not None and adapter.install_policy is Policy.manual:
        # Not by us, anywhere. `installable` is false by decision rather
        # than by host, `manualInstall` carries the command for this host,
        # and `reason` says the same thing in prose for a client that
        # reads only that.
        manual = adapter.manual_install(detected)
        return EngineAcquisition(
            policy=Policy.manual,
            installable=False,
            reason=_manual_reason(adapter, manual),
            manualInstall=manual,
            detected=detected,
        )

    if kind is EngineKind.vllm:
        return _vllm_acquisition(detected, get_config)

    latest: Release | None = None
    checked_at: datetime | None = None
    # Row 67a: every engine installed from release assets, by its adapter's
    # hook (`EngineAdapter.releases`), never a dispatch on one adapter.
    releases = adapter.releases if adapter is not None else None
    if adapter is not None and releases is not None:
        latest = adapter.latest_release()
        checked_at = releases.checked_at
    plan = plan_for(kind, host=detected)

    if isinstance(plan, Unavailable):
        return EngineAcquisition(
            policy=Policy.managed,
            installable=False,
            reason=plan.reason,
            detected=detected,
            latestVersion=latest.version if latest else None,
            latestPublishedAt=latest.published_at if latest else None,
            checkedAt=checked_at,
        )
    # The expert's menu comes from the release the plan was made against:
    # the newest one may be mid-upload and list builds this host would
    # then be refused.
    planned = (
        next((r for r in adapter.builds() if r.version == plan.version), latest)
        if adapter is not None and releases is not None
        else None
    )
    return EngineAcquisition(
        policy=Policy.managed,
        installable=True,
        variant=plan.variant,
        # Row 67a: a note beside an offer (stable-diffusion.cpp on Linux with
        # NVIDIA gets Vulkan); `reason` carries it, as it carries a refusal.
        reason=adapter.acquisition_note(detected, plan)
        if adapter is not None and isinstance(plan, AcquisitionPlan)
        else None,
        alternatives=adapter.alternatives(detected, planned)
        if adapter is not None and planned is not None
        else [],
        detected=detected,
        latestVersion=latest.version if latest else plan.version,
        latestPublishedAt=latest.published_at if latest else None,
        checkedAt=checked_at,
    )


def _managed_for(adapter: EngineAdapter) -> ManagedEngine | None:
    """The managed build **in use** (row 13), what is staged beside it, and
    the runtimes held on another build: what is in effect, never the newest
    on disk by accident."""
    store = adapter.managed_store()
    builds = store.list_builds()
    if not builds:
        return None
    current = store.current()
    assert current is not None
    record = store.in_use()
    on_disk = {b.version for b in builds}
    staged = store.staged()
    previous = record.previous if record.previous in on_disk else None
    if record.version is None and len(builds) > 1:
        previous = builds[1].version
    return ManagedEngine(
        version=current.version,
        binaryPath=str(current.binary),
        variant=current.variant,
        installedAt=current.installed_at,
        sizeBytes=current.size_bytes,
        previousVersion=previous,
        stagedVersion=staged.version if staged is not None and record.version is not None else None,
        heldRuntimes=[
            HeldRuntime(runtime=name, version=entry.version, reason=entry.reason or "")
            for name, entry in sorted(record.held.items())
            if entry.version in on_disk
        ]
        or None,
        # Row 73: what the install recorded of its Python environment.
        python=vllm_managed.read_python(current.directory)
        if adapter.kind is EngineKind.vllm
        else None,
    )


#: How long the devices an engine's fit table reads stay fresh (LS6). Their
#: totals do not move, and `GET /v1/engines` is polled.
FIT_DEVICES_SECONDS = 60.0
_fit_devices: tuple[float, DeviceSnapshot] | None = None


def devices_for_fit() -> DeviceSnapshot:
    """This node's devices for an engine's fit table, read at most once a
    minute."""
    global _fit_devices
    now = time.perf_counter()
    if _fit_devices is None or now - _fit_devices[0] > FIT_DEVICES_SECONDS:
        _fit_devices = (now, detect_devices())
    return _fit_devices[1]


def describe_engines(
    get_config: ConfigGetter | None = None, devices: DevicesReader | None = None
) -> list[EngineDescriptor]:
    """What this agent knows how to start, and what it found on disk.

    Backs `GET /v1/engines`. Note what `available` does and does not mean:
    it answers "is a binary discoverable on this host" — by managed
    install, by an install-wide configured path (`vllmBinary`, read
    through `get_config`), or on PATH. A runtime carrying an explicit
    `binary` bypasses discovery entirely and runs happily against an
    engine reported here as unavailable — which reads as a contradiction
    on a dashboard and is worth saying out loud in the `error` text.
    """
    # **Once, for every adapter.** See `plan_for`'s note: this was three
    # `detect_host()` calls per request, each one up to two subprocess
    # probes at a 5 s cap, on a route two pollers hit continuously.
    host = detect_host()
    read = devices or devices_for_fit
    out: list[EngineDescriptor] = []
    for kind, adapter in ADAPTERS.items():
        fit = adapter.fit_model_here(read)
        acquisition = _acquisition_for(kind, host, get_config)
        managed = _managed_for(adapter)
        container = _container_for_engine(host, get_config) if kind is EngineKind.vllm else None

        error: str | None = None
        exec_trust: ExecTrust | None = None
        found: DiscoveredBinary | None
        try:
            found = adapter.discover(configured=_configured_binary(adapter, get_config))
        except EngineUnavailableError as e:
            # A configured path that does not exist. Reported as
            # unavailable with the path named, never quietly replaced by
            # whatever is on PATH. Or one Eugene's own account did not
            # run, and what an owner may approve (row 8, part 8c).
            found = None
            error = str(e)
            if isinstance(e, UntrustedBinaryError):
                exec_trust = exec_approvals.view(e.verdict)

        if (
            found is None
            and error is None
            and container is not None
            and container.pulled is not None
            and container.installable
        ):
            # Row 42: vLLM from its container image is vLLM installed.
            out.append(
                EngineDescriptor(
                    engine=kind,
                    available=True,
                    modelFormats=list(adapter.model_formats),
                    accepts=list(adapter.accepts_for(None)),
                    supportedModels=list(adapter.supported_models_here()),
                    fit=fit,
                    experimental=adapter.experimental,
                    version=container.pulled.version,
                    origin=Origin.managed,
                    flagSchema=adapter.flag_schema(),
                    managed=managed,
                    acquisition=acquisition,
                    container=container,
                )
            )
            continue
        if found is None:
            if error is None:
                if adapter.configured_binary_key is not None:
                    hint = (
                        f"set `{adapter.configured_binary_key}` in the agent config to the "
                        f"{adapter.binary_name!r} console script inside the environment where "
                        f"you installed it, or put it on PATH; `acquisition.manualInstall` "
                        f"has the install command for this host"
                    )
                elif acquisition.installable:
                    hint = f"install one with POST /v1/engines/{kind.value}/install"
                else:
                    hint = "set `binary` on a runtime to point at an existing build"
                error = f"no {adapter.binary_name!r} installed or on PATH — {hint}"
            out.append(
                EngineDescriptor(
                    engine=kind,
                    available=False,
                    modelFormats=list(adapter.model_formats),
                    accepts=list(adapter.accepts_for(None)),
                    supportedModels=list(adapter.supported_models_here()),
                    fit=fit,
                    experimental=adapter.experimental,
                    error=error,
                    execTrust=exec_trust,
                    flagSchema=adapter.flag_schema(),
                    managed=managed,
                    acquisition=acquisition,
                    container=container,
                )
            )
            continue
        out.append(
            EngineDescriptor(
                engine=kind,
                available=True,
                modelFormats=list(adapter.model_formats),
                accepts=list(adapter.accepts_for(found)),
                supportedModels=with_engine_version(adapter.supported_models_here(), found.version),
                recipes=adapter.recipes_for(found) or None,
                fit=fit,
                experimental=adapter.experimental,
                binaryPath=str(found.path),
                version=found.version,
                origin=found.origin,
                flagSchema=adapter.flag_schema(),
                managed=managed,
                acquisition=acquisition,
                python=found.python,
                container=container,
            )
        )
    return out


def validate_spec(spec: RuntimeSpec, get_config: ConfigGetter | None = None) -> str | None:
    """Reject a runtime we cannot honour. Returns a reason, or None.

    Runs before persisting, so `POST /v1/runtimes` fails loudly instead
    of storing a declaration that will only fail at spawn.
    """
    adapter = adapter_for(spec.engine)
    if adapter is None:
        return f"no adapter for engine {spec.engine.value!r}"
    if spec.engine is EngineKind.strata:
        if spec.startOnDemand or spec.idleUnloadSeconds:
            return (
                "Strata requires explicit start/stop: memory fit and automatic eviction "
                "are not supported yet"
            )
        if spec.host not in (None, "localhost", "127.0.0.1"):
            return "Strata binds to loopback only; reach it through the gateway"
        if spec.extraArgs or spec.workingDirectory:
            return (
                "Strata uses a prepared model config; extraArgs and workingDirectory "
                "are not supported"
            )
        if Path(spec.modelPath).suffix.lower() != ".json":
            return (
                "Strata loads a prepared model: modelPath must name its provenance file "
                "(.eugene-prepared.json) or a Strata JSON config, not a GGUF"
            )
    if spec.engine is EngineKind.kev and spec.host not in (None, "127.0.0.1", "localhost"):
        # Upstream hardcodes the bind to loopback (no --host flag at the
        # pinned commit), so honouring this host is not in our power and
        # accepting it would declare an address nothing listens on.
        return (
            f"kev.serve binds 127.0.0.1 only (upstream has no --host flag), so host "
            f"{spec.host!r} cannot be honoured. Reach it through the gateway instead."
        )
    mode = RuntimeMode(spec.mode) if spec.mode else RuntimeMode.auto
    if not adapter.accepts_mode(mode):
        if mode is RuntimeMode.image or adapter.accepts_mode(RuntimeMode.image):
            # Row 67a: images are one engine's, and that engine makes nothing else.
            return (
                f"{spec.engine.value} cannot start a model as {mode.value!r}: only "
                f"stable-diffusion.cpp (sd_cpp) makes images, and it makes nothing else. "
                f"Use mode auto."
            )
        return (
            f"{spec.engine.value} cannot start a model as {mode.value!r}: only llama.cpp starts "
            f"a model as a search model (an embedding or reranking model). Use mode auto or chat."
        )
    if (spec.slots or spec.loras) and not adapter.accepts_mode(RuntimeMode.image):
        return (
            f"{spec.engine.value} starts no image model, so it takes no image parts (slots) or "
            f"LoRA stack (loras). Use engine sd_cpp."
        )
    if spec.adapters:
        # Row 61: a language model's adapters, held by the engines that load them.
        if not adapter.loads_adapters:
            return (
                f"{spec.engine.value} loads no LoRA adapters beside a model (adapters). "
                "Use engine llama_cpp or vllm, or remove the adapters."
            )
        names = [entry.name for entry in spec.adapters]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            return f"Two adapters are named {', '.join(twice)}. Give each its own name."
    if spec.flags:
        unknown = adapter.validate_flags(spec.flags)
        if unknown:
            known = sorted(f.key for f in adapter.flag_schema().fields)
            return (
                f"unknown flag(s) for {spec.engine.value}: {', '.join(unknown)}. "
                f"Known flags: {', '.join(known)}. Anything not in the curated "
                f"surface goes in extraArgs, which requires allowUnrestrictedEngineLaunch "
                f"in this agent's Config."
            )
    problem = adapter.declaration_problem(spec)
    if problem is not None:
        return problem
    return _launch_policy(spec, adapter, get_config)


def _default_alias(spec: RuntimeSpec) -> str:
    """What the runtime serves under when the operator didn't say."""
    return default_model_alias(spec.modelPath)


__all__ = [
    "AcquisitionError",
    "ConfigGetter",
    "EngineInstall",
    "EngineKind",
    "RuntimeSupervisor",
    "close_installers",
    "describe_engines",
    "installer_for",
    "plan_for",
    "validate_spec",
]
