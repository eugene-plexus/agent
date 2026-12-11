"""Standard config trio for the agent: UI prefs + firstRunComplete only.

Topology lives under /v1/components, deliberately NOT here — editing UI
prefs in the generic config editor must never accidentally restructure
the install. See `state.py` for the rationale.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request

from .. import (
    disk_prompt_cache,
    enrollment,
    keyring_store,
    library_folders,
    model_copies,
    model_paths,
    share_credentials,
)
from .._generated.common_models import (
    ConfigDocument,
    ConfigField,
    ConfigFieldError,
    ConfigFieldStatus,
    ConfigFieldStatusLevel,
    ConfigSchema,
    ConfigTestRequest,
    ConfigTestResult,
    ConfigUpdateRequest,
    ConfigUpdateResult,
)
from .._generated.models import EngineKind, LibraryFolderCheckRequest, LibraryFolderReach
from ..admission import model_size_bytes
from ..engines import vllm_managed
from ..engines.acquisition import ManagedStore, engine_root
from ..state import AgentState
from ..trust import MAX_AGE_HOURS_KEY, NOT_ENFORCED, frozen_refusal, max_age_hours
from .runtimes import (
    effective_rules_for,
    folder_cache_for,
    library_client_for,
    refresh_library_folders,
)

log = logging.getLogger(__name__)

router = APIRouter(tags=["config"])


@router.get("/v1/config", response_model=ConfigDocument)
async def get_config(request: Request) -> ConfigDocument:
    state: AgentState = request.app.state.agent_state
    document = state.as_config_document()
    # **The one field here that holds a secret.** Redaction is per entry
    # rather than per field: host and user name are the half a person
    # edits, so a row has to come back renderable, and a UI has to be
    # able to tell *a password is stored* from *there is none*. The merge
    # in `_seal_share_credentials` is what makes writing the redacted row
    # back safe.
    stored = getattr(document, SHARE_CREDENTIALS_KEY, None)
    if stored:
        setattr(document, SHARE_CREDENTIALS_KEY, share_credentials.redact_entries(stored))
    return document


@router.get("/v1/config/schema", response_model=ConfigSchema)
async def get_config_schema(request: Request) -> ConfigSchema:
    state: AgentState = request.app.state.agent_state
    schema = state.as_config_schema()
    keyring: bool | None = None
    if state.get_config("securityMode") == "os_keyring":
        # Memoised per process, but a locked Secret Service can block on a
        # prompt nobody answers: the same deadline `/v1/auth/status` keeps.
        from .auth import KEYRING_PROBE_BUDGET_SECONDS

        try:
            keyring = await asyncio.wait_for(
                asyncio.to_thread(keyring_store.probe_sync), timeout=KEYRING_PROBE_BUDGET_SECONDS
            )
        except TimeoutError:
            keyring = None
    live = await asyncio.to_thread(_live_facts, request, state)
    live["keyring"] = keyring
    schema.fields = [_with_live_facts(f, live) for f in schema.fields]
    return schema


def _live_facts(request: Request, state: AgentState) -> dict[str, Any]:
    """What this machine can say, now, about what an unset or chosen value
    does. Blocking lookups (PATH, the keyring probe): off the event loop.

    **Settings never lie** (2026-09-30): an empty engine path is not
    "nothing" -- it is whatever PATH finds; an unset advertise address is
    the one derived from the route to the root; a security mode this
    machine cannot carry out is not the mode it runs.
    """
    from .. import apps, node_identity, reach
    from .node import _listeners

    settings = getattr(request.app.state, "settings", None)
    record = request.app.state.node_identity.record
    advertise = node_identity.effective_advertise_url(
        state.get_config("advertiseUrl"), record.advertise_url
    )
    try:
        bound = reach.bound_addresses(_listeners(request))
        agent_bound = next((b for b in bound if b.process == "agent"), None)
        restart = reach.restart_required(advertise_url=advertise, agent_bound=agent_bound)
    except Exception:  # pragma: no cover - a status line is never a reason to fail the schema
        restart = False
    uv = apps.find_uv(None)
    trust = request.app.state.auth_state.trust
    copy_dir = state.get_config(model_copies.DIR_KEY)
    copy_dir = copy_dir.strip() if isinstance(copy_dir, str) and copy_dir.strip() else None
    # agent#54: a folder that overlaps a Library folder, and the files Eugene
    # leaves alone. Guarded as `restart` is: a status line never fails the schema.
    copy_overlap: str | None = None
    copy_others = 0
    if copy_dir:
        try:
            copy_overlap = _copy_dir_overlap(request, copy_dir)
        except Exception:  # pragma: no cover - see above
            log.exception("could not check the copy folder against the Library folders")
        try:
            copy_others = model_copies.files_not_copied(os.path.expanduser(copy_dir))
        except Exception:  # pragma: no cover - see above
            log.exception("could not count the files in the copy folder")
    return {
        "enrolled": record.enrolled,
        "trust_limit": max_age_hours(state.get_config(MAX_AGE_HOURS_KEY)),
        "trust_authenticated": trust.root_channel_authenticated(),
        "trust_frozen": trust.frozen_age(max_age_hours(state.get_config(MAX_AGE_HOURS_KEY))),
        "derived_advertise": (
            node_identity.effective_advertise_url(None, record.advertise_url)
            if record.advertise_url
            else None
        ),
        "advertise_restart": restart,
        "vllm": shutil.which("vllm"),
        "vllm_image": _vllm_image_in_use(),
        "vllm_image_set": state.get_config("vllmContainerImage"),
        "mlx": shutil.which("mlx_lm.server"),
        "uv": str(uv) if uv is not None else None,
        "passphrase_path": getattr(settings, "passphrase_file", None),
        "root_passphrase_path": getattr(settings, "root_passphrase_file", None),
        "root_passphrase_problem": _root_file_problem(settings, state),
        "mode": state.get_config("securityMode"),
        "copy_enabled": state.get_config("modelCopyEnabled") is True,
        "copy_dir": state.get_config("modelCopyDir"),
        "copy_overlap": copy_overlap,
        "copy_others": copy_others,
        "history_bytes": _history_bytes(request),
        "prompt_cache": _prompt_cache_usage(request, state),
    }


def _vllm_image_in_use() -> str | None:
    """Row 42: the vLLM image this machine pulled and runs, if any."""
    from ..engines.acquisition import engine_root
    from ..engines.container_images import ImageStore

    current = ImageStore(engine_root()).current()
    return f"{current.image} (vLLM {current.version})" if current is not None else None


def _prompt_cache_usage(request: Request, state: AgentState) -> disk_prompt_cache.Usage | None:
    """Row 15: what the prompt cache on disk holds now; None when this agent keeps none."""
    supervisor = getattr(request.app.state, "runtime_supervisor", None)
    root = getattr(supervisor, "prompt_cache_root", None)
    if root is None:
        return None
    return disk_prompt_cache.usage(root, [spec.name for spec in state.list_runtime_specs()])


def _history_bytes(request: Request) -> int | None:
    from ..host_history import HostHistoryStore

    store = getattr(request.app.state, "host_history", None)
    return store.size_bytes() if isinstance(store, HostHistoryStore) else None


_HISTORY_RETENTION_KEYS = ("hostHistoryRawHours", "hostHistoryMinuteDays", "hostHistoryHourDays")


def _with_live_facts(field: ConfigField, live: dict[str, Any]) -> ConfigField:
    update: dict[str, Any] = {}
    key = field.key
    if key == "advertiseUrl":
        derived = live["derived_advertise"]
        update["unsetMeans"] = (
            f"Derived when this machine joined the install: {derived}."
            if derived
            else "Not set, and nothing derived: other machines cannot reach this one, "
            "which is right for a single machine."
        )
        if derived:
            update["unsetResolvesTo"] = derived
        if live["advertise_restart"]:
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.warning,
                text=(
                    "This machine's own agent still listens only on 127.0.0.1, and a "
                    "listening socket is fixed for the life of a process: it answers on "
                    "this address after its next restart."
                ),
            )
    elif key in ("vllmBinary", "mlxBinary"):
        found = live["vllm" if key == "vllmBinary" else "mlx"]
        script = "vllm" if key == "vllmBinary" else "mlx_lm.server"
        update["unsetMeans"] = (
            f"Not set: uses the `{script}` found on PATH ({found}), unless a runtime names "
            "its own binary."
            if found
            else f"Not set, and no `{script}` is on PATH: a runtime on this engine needs its "
            "own binary until this is set."
        )
        if found:
            update["unsetResolvesTo"] = found
    elif key == "vllmContainerImage":
        from ..engines.vllm_container import by_digest

        in_use = live["vllm_image"]
        update["unsetMeans"] = "The image this release pins for this machine's GPUs." + (
            f" In use now: {in_use}." if in_use else " None is pulled yet."
        )
        chosen = live["vllm_image_set"]
        if isinstance(chosen, str) and chosen.strip() and not by_digest(chosen.strip()):
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.warning,
                text=(
                    "Not named by digest (name@sha256:<64 hex digits>), so it is not pulled "
                    "or run; the image in use stays."
                ),
            )
        elif in_use and isinstance(chosen, str) and chosen.strip() and chosen.strip() not in in_use:
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.warning,
                text=f"Not pulled yet: models run {in_use} until it is pulled on the Engines page.",
            )
    elif key == "uvBinary":
        found = live["uv"]
        update["unsetMeans"] = (
            f"Not set: uses {found}, the uv beside this install or on PATH."
            if found
            else "Not set, and no uv is beside this install or on PATH: apps cannot be "
            "installed until this is set."
        )
        if found:
            update["unsetResolvesTo"] = found
    elif key == "kevPython":
        update["unsetMeans"] = (
            "Not set: Kev reads as not installed. It is never looked for on PATH, because a "
            "bare python is not evidence of a Kev environment."
        )
    elif key == "modelCopyDir":
        update["unsetMeans"] = "Not set: nothing is copied, even with copying turned on."
        if live["copy_enabled"] and not live["copy_dir"]:
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.warning,
                text="Copying is on, but with no folder nothing is copied.",
            )
        elif live["copy_dir"]:
            status = _copy_dir_status(live)
            if status is not None:
                update["status"] = status
    elif key == disk_prompt_cache.ENABLED_KEY:
        kept = live["prompt_cache"]
        if kept is not None:
            count = kept.conversations
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.info,
                text=(
                    f"{count} saved conversation{'s take' if count != 1 else ' takes'} "
                    f"{kept.bytes / 1024**2:.1f} MiB on disk now."
                    if count
                    else "No conversation is saved on disk now."
                ),
            )
    elif key in _HISTORY_RETENTION_KEYS:
        size = live["history_bytes"]
        update["status"] = ConfigFieldStatus(
            level=ConfigFieldStatusLevel.info,
            text=(
                f"This machine's history takes {size / 1024**2:.1f} MB on disk now."
                if size is not None
                else "Nothing is recorded on this machine yet."
            ),
        )
    elif key == "securityMode":
        status = _security_mode_status(live)
        if status is not None:
            update["status"] = status
    elif key == MAX_AGE_HOURS_KEY:
        # Row 46: whether the limit is refusing changes now, said where it is set.
        if not live["enrolled"]:
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.info,
                text="This machine has joined no install, so there is no root to hear from.",
            )
        elif live["trust_limit"] > 0 and not live["trust_authenticated"]:
            # A pull in plain HTTP cannot be told from a replay, and a live
            # root whose bundle does not change would freeze this machine.
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.warning, text=NOT_ENFORCED
            )
        elif live["trust_frozen"] is not None:
            update["status"] = ConfigFieldStatus(
                level=ConfigFieldStatusLevel.warning,
                text=frozen_refusal(live["trust_frozen"]),
            )
    return field.model_copy(update=update) if update else field


def _copy_dir_status(live: dict[str, Any]) -> ConfigFieldStatus | None:
    """The copy folder's line: a Library folder it overlaps (a value saved
    before agent#54), which drive it is on, and the files in it that are not
    Eugene's copies. The most serious level wins; the sentences join."""
    from .. import drives

    parts: list[tuple[str, str]] = []
    if live["copy_overlap"]:
        parts.append(
            (
                "warning",
                f"Copying is off: this folder {live['copy_overlap']}. Choose a folder "
                "outside every Library folder.",
            )
        )
    # Which drive the folder is on (LS7): the point of a copy is a fast local
    # drive, and Strata reads from it while it answers.
    found = drives.copy_folder_status(str(live["copy_dir"]))
    if found is not None:
        parts.append(found)
    others = live["copy_others"]
    if others:
        parts.append(
            (
                "info",
                (
                    f"{others} files here are not marked as Eugene's copies. Eugene leaves them "
                    "alone."
                    if others != 1
                    else "1 file here is not marked as Eugene's copy. Eugene leaves it alone."
                )
                # Remove this sentence when specs#136 lands: the uninstaller's
                # purge option still deletes the whole copy folder.
                + f" {model_copies.UNINSTALL_PURGE_WARNING}",
            )
        )
    if not parts:
        return None
    level = "warning" if any(level == "warning" for level, _ in parts) else "info"
    return ConfigFieldStatus(
        level=ConfigFieldStatusLevel(level), text=" ".join(text for _, text in parts)
    )


def _operators_file_problem(path: Path, state: AgentState) -> str | None:
    """Why the operator's passphrase file would not unlock this agent at its next
    start, or None when it would: read and verified by the rule a restart uses."""
    from .. import passphrase_file, security

    if not path.is_file():
        return "does not exist"
    passphrase = passphrase_file.read_passphrase(path, operators=True)
    if passphrase is None:
        return "cannot be read as a passphrase (the log says why)"
    stored = state.get_passphrase_hash()
    if stored is None or not security.verify_passphrase(passphrase, stored):
        return "does not hold this install's passphrase"
    return None


#: The last verdict on the operator's file: one Argon2id run per change of the file
#: or of this install's passphrase, not one per schema read (review of agent#44).
_root_file_verdict: dict[str, Any] = {}


def _root_file_problem(settings: Any, state: AgentState) -> str | None:
    """`_operators_file_problem` for the operator's file when this agent unlocks from
    it (`passphrase_file`, no file of its own); None otherwise. Cached by the file's
    identity, size and time and the stored passphrase hash, which is all a verdict
    reads."""
    root = getattr(settings, "root_passphrase_file", None)
    if (
        root is None
        or getattr(settings, "passphrase_file", None) is not None
        or state.get_config("securityMode") != "passphrase_file"
    ):
        return None
    try:
        stat = root.stat()
        seen: tuple[Any, ...] = (str(root), stat.st_ino, stat.st_mtime_ns, stat.st_size)
    except OSError:
        seen = (str(root), None, None, None)
    key = (*seen, state.get_passphrase_hash())
    if _root_file_verdict.get("key") != key:
        _root_file_verdict.update(key=key, problem=_operators_file_problem(root, state))
    problem: str | None = _root_file_verdict["problem"]
    return problem


def _security_mode_status(live: dict[str, Any]) -> ConfigFieldStatus | None:
    mode = live["mode"]
    root = live.get("root_passphrase_path")
    if (
        mode != "passphrase_file"
        and live["passphrase_path"] is None
        and root is not None
        and (mode != "os_keyring" or live["keyring"] is False)
    ):
        # agent#43: the root beside it unlocks from the operator's file, and this agent
        # would ask, so its drivers' saved keys would wait for a sign-in after a restart.
        return ConfigFieldStatus(
            level=ConfigFieldStatusLevel.warning,
            text=(
                f"The control root on this machine unlocks itself from {root}, and this "
                "agent does not: after a restart, its providers' saved keys wait for a "
                "sign-in. Choose Passphrase file auto-unlock to unlock from the same file."
            ),
        )
    if mode == "os_keyring" and live["keyring"] is False:
        return ConfigFieldStatus(
            level=ConfigFieldStatusLevel.warning,
            text=(
                "This machine's keyring refused a test entry, so it cannot keep the key: "
                "it asks for the passphrase at every start, as Prompt on startup does."
            ),
        )
    if mode == "passphrase_file":
        path = live["passphrase_path"]
        root = live.get("root_passphrase_path")
        if path is None and root is not None:
            # agent#43: the container's only file, the control root's. Checked as a
            # restart reads it, so the field never claims an unlock that would not happen.
            why = live.get("root_passphrase_problem")
            if why is not None:
                return ConfigFieldStatus(
                    level=ConfigFieldStatusLevel.warning,
                    text=(
                        f"{root} {why}, so a restart leaves this machine locked. Put this "
                        "install's passphrase in it."
                    ),
                )
            return ConfigFieldStatus(
                level=ConfigFieldStatusLevel.info,
                text=(
                    f"This agent reads {root} at every start to unlock itself: the passphrase "
                    "file this machine was given (EUGENE_PLEXUS_CONTROL_PASSPHRASE_FILE). "
                    "The agent never writes it."
                ),
            )
        if path is None:
            return ConfigFieldStatus(
                level=ConfigFieldStatusLevel.warning,
                text=(
                    "This agent has no passphrase file configured "
                    "(EUGENE_PLEXUS_AGENT_PASSPHRASE_FILE, which the Linux system install "
                    "sets), so it asks for the passphrase at every start, as Prompt on "
                    "startup does."
                ),
            )
        if not path.is_file():
            return ConfigFieldStatus(
                level=ConfigFieldStatusLevel.info,
                text=f"{path} is written at your next sign-in; until then a restart asks "
                "for the passphrase.",
            )
    return None


@router.post("/v1/config/test", response_model=ConfigTestResult)
async def test_config(
    request: Request,
    body: ConfigTestRequest | None = None,
) -> ConfigTestResult:
    """Probe the agent's effective config without committing.

    Most config fields here (UI prefs, firstRunComplete) have no
    external dependency to verify, so they always succeed. The
    interesting case is `securityMode=os_keyring` — the OS keyring
    backend varies by platform and can fail silently (Linux without
    a running secret service, Windows without Credential Manager,
    etc.). We probe a round-trip read here so the operator finds
    out at config-time rather than at the next-boot auto-unlock
    attempt.

    Body's `overrides` are honored so the operator can test a
    pending switch BEFORE saving it. Two fields are consumed:
    `securityMode`, and (M11) `pathMappings` -- each mapping's target is
    stat'd, and when the library can be reached every model it lists
    under a mapping's `from` is resolved and checked for being here and
    being the size the library says. That is the verification that
    launches nothing, and the Test button beside the mapping editor.
    """
    start = time.perf_counter()
    state: AgentState = request.app.state.agent_state
    overrides: dict[str, Any] = (
        body.overrides.model_dump() if body is not None and body.overrides is not None else {}
    )
    effective_mode = (
        overrides.get("securityMode")
        if "securityMode" in overrides
        else state.get_config("securityMode")
    )

    problems: list[str] = []
    notes: list[str] = []

    if effective_mode == "os_keyring":
        # A real round trip — write, read back, delete a throwaway
        # entry — rather than a read of whatever is there. A read
        # returning None cannot tell a working keyring with nothing
        # stored from a `fail` backend, and the old version of this
        # check could not either.
        if await asyncio.to_thread(keyring_store.probe_sync):
            notes.append(
                "OS keyring accepted a probe entry. Auto-unlock will work "
                "on next boot once the operator has logged in (the "
                "master key is persisted on login or on securityMode "
                "transition to os_keyring)."
            )
        else:
            problems.append(
                "This host's OS keyring did not accept a probe entry, so "
                "securityMode=os_keyring will not auto-unlock on the next "
                "boot. Switch to prompt_on_startup, or install / start the "
                "platform's keyring backend (Credential Manager on Windows, "
                "Secret Service on Linux, Keychain on macOS)."
            )
    elif effective_mode == "passphrase_file":
        settings = getattr(request.app.state, "settings", None)
        path = getattr(settings, "passphrase_file", None)
        root = getattr(settings, "root_passphrase_file", None)
        if path is None and root is not None:
            # agent#43: the operator's file, read and never written. Checked as a
            # restart reads it, not by its existence: the operator wrote it, not us.
            why = await asyncio.to_thread(_operators_file_problem, root, state)
            if why is None:
                notes.append(
                    f"This agent unlocks itself on restart from {root}, the passphrase file "
                    "this machine was given. The agent never writes it: after a passphrase "
                    "change, put the new passphrase in it."
                )
            else:
                problems.append(
                    f"{root} (EUGENE_PLEXUS_CONTROL_PASSPHRASE_FILE) {why}, so every restart "
                    "leaves this agent locked."
                )
        elif path is None:
            problems.append(
                "securityMode=passphrase_file needs EUGENE_PLEXUS_AGENT_PASSPHRASE_FILE in "
                "this agent's environment, which the Linux system install sets. Without it "
                "there is nowhere to keep the passphrase and every restart leaves this agent "
                "locked. Switch to prompt_on_startup, or set the variable where the service "
                "is defined."
            )
        elif await asyncio.to_thread(path.is_file):
            notes.append(f"The passphrase is kept in {path}; this agent unlocks itself on restart.")
        else:
            notes.append(
                f"{path} does not exist yet. Signing in writes it; until then a restart "
                "leaves this agent locked."
            )
    else:
        notes.append(
            f"securityMode={effective_mode}; no external dependency to "
            f"verify. (Switch to os_keyring to probe the OS secret "
            f"store round-trip.)"
        )

    raw_rules = (
        overrides[model_paths.CONFIG_KEY]
        if model_paths.CONFIG_KEY in overrides
        else state.get_config(model_paths.CONFIG_KEY)
    )
    # The EFFECTIVE rules (2026-09-14): the overrides under test, then
    # the Library folders' mounts they do not shadow -- so the Test
    # button on the agent's own field stays honest about what a spawn
    # would open.
    await refresh_library_folders(request)
    cache = folder_cache_for(request)
    rules = library_folders.effective_rules(
        model_paths.parse_rules(raw_rules),
        cache.inherited_rules() if cache is not None else (),
    )
    if rules:
        library = await library_client_for(request)
        models = await library.list_models() if library is not None else None
        # Real filesystem calls, off the event loop: a mapping whose
        # target is a dead share blocks for as long as the OS allows.
        checks = await asyncio.to_thread(
            model_paths.check_rules, rules, models, size_of=model_size_bytes
        )
        _ok, summary, error = model_paths.describe_checks(
            checks, library_consulted=models is not None
        )
        notes.append(summary)
        if error is not None:
            problems.append(error)

    # Share logins, which is the one thing here that can be tried for
    # real without changing anything: `WNetAddConnection2W` either
    # establishes a session or says why, and a session this host would
    # have made at the next restart anyway is not a side effect worth
    # avoiding. An override in the body is honoured so the Test button
    # beside the editor answers about the row being typed, not the row
    # last saved -- and a password the operator just typed is used as
    # given, because it has not been sealed yet.
    auth_state = request.app.state.auth_state
    master_key = auth_state.master_key if auth_state.has_master_key() else None
    saved = share_credentials.unseal_entries(state.get_config(SHARE_CREDENTIALS_KEY), master_key)
    credential_entries = (
        share_credentials.overlay_typed(overrides[SHARE_CREDENTIALS_KEY], saved)
        if SHARE_CREDENTIALS_KEY in overrides
        else saved
    )
    if credential_entries:
        results = await asyncio.to_thread(share_credentials.connect_all, credential_entries)
        for outcome in results:
            (notes if outcome.ok else problems).append(outcome.summary)

    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return ConfigTestResult(
        ok=not problems,
        component="agent",
        latencyMs=elapsed_ms,
        summary=" ".join(notes) or None,
        error="; ".join(problems) or None,
    )


@router.patch("/v1/config", response_model=ConfigUpdateResult)
async def patch_config(request: Request, body: ConfigUpdateRequest) -> ConfigUpdateResult:
    state: AgentState = request.app.state.agent_state

    # Snapshot the prior securityMode so we can react to a transition.
    # The keyring side-effects (write on flip to os_keyring, delete on
    # flip away) belong at this layer — `state` is a YAML serializer
    # and shouldn't know about OS secret stores.
    prior_mode = state.get_config("securityMode")
    prior_advertise = state.get_config("advertiseUrl")
    body, folder_rejection = await _check_overrides_name_folders(request, body)
    body, copy_dir_rejection = await _check_copy_dir_outside_library(request, body)
    body, credential_rejection = _seal_share_credentials(request, body)
    body, compiler_rejection = _check_vllm_compiler(body)
    result = state.apply_config_patch(body)
    if compiler_rejection is not None:
        result.rejected.append(compiler_rejection)
    if vllm_managed.CONFIG_KEEP_PREVIOUS in result.applied:
        _tidy_vllm(request)
    if folder_rejection is not None:
        result.rejected.append(folder_rejection)
    if copy_dir_rejection is not None:
        result.rejected.append(copy_dir_rejection)
    if credential_rejection is not None:
        result.rejected.append(credential_rejection)
    new_mode = state.get_config("securityMode")

    # Log in to whatever the new list names, now, rather than at the next
    # restart. An operator who has just typed a password is watching, and
    # the model that would not open is the reason they typed it.
    if SHARE_CREDENTIALS_KEY in result.applied:
        await connect_shares(request)

    # An operator who changes where this host is reachable has to reach
    # the control root with it, or the root keeps routing to the old
    # address. The other half of the same fix announces on every boot;
    # this is the half that does not wait for one.
    if state.get_config("advertiseUrl") != prior_advertise:
        await _announce_advertise_url(request)

    # A new channel is checked now, so Versions says what the new channel
    # holds rather than nothing until the next six-hourly check. A result
    # for the old channel is already set aside (`UpdateChecker.current`).
    if "updateChannel" in result.applied and state.get_config("updateChecks") is not False:
        _check_updates_soon(request)

    if prior_mode == "os_keyring" and new_mode != "os_keyring":
        # Operator moved to the stronger boundary. The stored auto-
        # unlock secret must go — otherwise the install would still
        # auto-recover, contradicting the promise of the new mode.
        if keyring_store.delete_master_key(_install_id(state)):
            log.info(
                "securityMode changed from os_keyring to %s; deleted stored "
                "master key from OS keyring",
                new_mode,
            )
    elif prior_mode != "os_keyring" and new_mode == "os_keyring":
        # Operator opted into auto-unlock. If we already have the
        # master key in memory (logged in), persist it now so the
        # next restart actually auto-recovers. If we don't have it
        # in memory, the next /v1/auth/login will save it instead —
        # both paths converge to "next restart works".
        auth = request.app.state.auth_state
        if auth.has_master_key() and keyring_store.set_master_key(
            auth.master_key, _install_id(state)
        ):
            log.info("securityMode changed to os_keyring; persisted master key for auto-unlock")

    return result


SHARE_CREDENTIALS_KEY = "shareCredentials"


def _check_updates_soon(request: Request) -> None:
    from .. import install_info
    from .updates import checker_for

    app = request.app

    async def run() -> None:
        try:
            install = await asyncio.to_thread(install_info.describe)
            await checker_for(app).check(install)
        except Exception:  # pragma: no cover - a background check never fails a PATCH
            log.exception("update check after a channel change failed")

    tasks = getattr(app.state, "background_checks", None)
    if tasks is None:
        tasks = set()
        app.state.background_checks = tasks
    task = asyncio.get_running_loop().create_task(run(), name="update-check-after-channel")
    tasks.add(task)
    task.add_done_callback(tasks.discard)


def _seal_share_credentials(
    request: Request, body: ConfigUpdateRequest
) -> tuple[ConfigUpdateRequest, ConfigFieldError | None]:
    """Seal the passwords in a `shareCredentials` patch before it lands.

    **At this layer and not in `AgentState`, for the reason the
    securityMode side-effects are here**: the state object owns a YAML
    file and a lock and has deliberately never known about the master
    key. It is also the only layer that can merge — `GET` redacts, so an
    entry arriving with no password is a UI writing back a row it was
    shown, not an operator clearing one, and the stored secret has to
    survive that round trip or it is lost at the next reboot with
    nothing saying so.
    """
    patch = body.model_dump(exclude_unset=True)
    if SHARE_CREDENTIALS_KEY not in patch:
        return body, None
    if patch[SHARE_CREDENTIALS_KEY] is None:
        # `null` is the contract's "back to the default", and the default is
        # no logins. It used to be refused ("expected a list"), so the UI's
        # Reset to default could not reset this field at all.
        patch[SHARE_CREDENTIALS_KEY] = []
    state: AgentState = request.app.state.agent_state
    auth = request.app.state.auth_state
    sealed, error = share_credentials.merge_and_seal(
        patch[SHARE_CREDENTIALS_KEY],
        state.get_config(SHARE_CREDENTIALS_KEY),
        auth.master_key if auth.has_master_key() else None,
    )
    if error is not None:
        del patch[SHARE_CREDENTIALS_KEY]
        return ConfigUpdateRequest.model_validate(patch), ConfigFieldError(
            key=SHARE_CREDENTIALS_KEY, message=error
        )
    patch[SHARE_CREDENTIALS_KEY] = sealed
    return ConfigUpdateRequest.model_validate(patch), None


async def connect_shares(request: Request) -> list[share_credentials.ConnectResult]:
    """Ask the OS to log this host in to every configured file server.

    Off the event loop: `WNetAddConnection2W` against an unreachable
    server blocks for as long as the network stack allows, and this runs
    inside a config PATCH the browser is waiting on.
    """
    state: AgentState = request.app.state.agent_state
    auth = request.app.state.auth_state
    entries = share_credentials.unseal_entries(
        state.get_config(SHARE_CREDENTIALS_KEY),
        auth.master_key if auth.has_master_key() else None,
    )
    if not entries:
        return []
    return await asyncio.to_thread(share_credentials.connect_all, entries)


def _install_id(state: AgentState) -> str:
    """The keyring scope for this install — see `keyring_store.install_id_for`.

    Every caller here runs behind auth, so a passphrase and therefore a
    salt exist; the empty fallback only keeps a corrupt state file from
    raising inside a config write.
    """
    salt_b64 = state.get_master_salt_b64()
    return keyring_store.install_id_for(salt_b64) if salt_b64 else ""


async def _check_overrides_name_folders(
    request: Request, body: ConfigUpdateRequest
) -> tuple[ConfigUpdateRequest, ConfigFieldError | None]:
    """`pathMappings` is this node's overrides of Library folders, so a
    `from` that is no Library folder is rejected -- when the folder list
    is known. Never fetched means accepted with a warning: refusing an
    edit because the library is down would be the wrong kind of strict.
    The rest of the patch still applies."""
    patch = body.model_dump(exclude_unset=True)
    raw = patch.get(model_paths.CONFIG_KEY)
    if raw is None:
        return body, None
    await refresh_library_folders(request)
    cache = folder_cache_for(request)
    if cache is None or not cache.known:
        log.warning(
            "pathMappings saved without checking against the Library's folders: this node "
            "has never read them"
        )
        return body, None
    known = {library_folders.identity(f.path) for f in cache.folders or []}
    for index, rule in enumerate(model_paths.parse_rules(raw)):
        if library_folders.identity(rule.source) not in known:
            del patch[model_paths.CONFIG_KEY]
            return ConfigUpdateRequest.model_validate(patch), ConfigFieldError(
                key=model_paths.CONFIG_KEY,
                message=(
                    f"entry {index}: {rule.source!r} is not a Library folder. An override says "
                    f"where THIS machine mounts a Library folder; add the directory to the "
                    f"Library first (Library -> Folders), then say where it is here."
                ),
            )
    return body, None


def _library_roots_here(request: Request, overrides: list[model_paths.PathRule]) -> list[str]:
    """Every Library folder as this machine opens it: a folder's own path
    when it has this machine's shape, its mounts of that shape, and the
    targets of the effective overrides (`overrides`, then the inherited
    mounts). Read from the folder cache; nothing is fetched or opened."""
    cache = folder_cache_for(request)
    windows = library_folders.host_is_windows()
    roots: list[str] = []
    for folder in (cache.folders if cache is not None else None) or []:
        roots.extend(
            path
            for path in (folder.path, *folder.mounts)
            if model_paths.is_windows_shaped(path) == windows
        )
    inherited = cache.inherited_rules() if cache is not None else ()
    roots.extend(
        rule.target
        for rule in library_folders.effective_rules(overrides, inherited)
        if model_paths.is_windows_shaped(rule.target) == windows
    )
    return list(dict.fromkeys(roots))


def _copy_dir_overlap(request: Request, directory: str) -> str | None:
    """How the saved copy folder overlaps a Library folder, by the rule the
    supervisor's `plan_for` applies, so a status that says copying is off
    is true (review S4)."""
    cache = folder_cache_for(request)
    settings = model_copies.CopySettings(
        enabled=True,
        directory=os.path.expanduser(directory),
        min_free_bytes=0,
        folder_roots=tuple(f.path for f in (cache.folders if cache is not None else None) or []),
    )
    return model_copies.copy_dir_overlap(settings, effective_rules_for(request))


def _check_vllm_compiler(
    body: ConfigUpdateRequest,
) -> tuple[ConfigUpdateRequest, ConfigFieldError | None]:
    """Row 73: every vLLM start runs `vllmCCompiler` as CC, so a path that is
    not a compiler Eugene may run is refused, not stored (settings never
    lie). Clearing it is always allowed. The rest of the patch applies."""
    patch = body.model_dump(exclude_unset=True)
    raw = patch.get(vllm_managed.CONFIG_COMPILER)
    if not isinstance(raw, str) or not raw.strip():
        return body, None
    problem = vllm_managed.compiler_problem(raw.strip())
    if problem is None:
        return body, None
    del patch[vllm_managed.CONFIG_COMPILER]
    return ConfigUpdateRequest.model_validate(patch), ConfigFieldError(
        key=vllm_managed.CONFIG_COMPILER, message=problem
    )


def _tidy_vllm(request: Request) -> None:
    """Row 73: `vllmKeepPrevious` turned off removes the previous vLLM now,
    unless a runtime runs from it, so the setting says what is on disk."""
    from ..runtimes import running_vllm_versions

    state: AgentState = request.app.state.agent_state
    if not vllm_managed.keeps_previous(state.get_config):
        store = ManagedStore(engine_root(), EngineKind.vllm)
        vllm_managed.tidy(store, state.get_config, running_vllm_versions(request.app))


async def _check_copy_dir_outside_library(
    request: Request, body: ConfigUpdateRequest
) -> tuple[ConfigUpdateRequest, ConfigFieldError | None]:
    """agent#54: a copy folder is never a Library folder, inside one, or
    above one. Copies would land in the Library, and the folder would mix
    the person's models with Eugene's copies. Checked against every Library
    folder this machine knows (the folder cache, which a Library that cannot
    be reached leaves as last read, and the overrides, the patched ones when
    the patch carries them). The rest of the patch still applies."""
    patch = body.model_dump(exclude_unset=True)
    raw = patch.get(model_copies.DIR_KEY)
    if not isinstance(raw, str) or not raw.strip():
        return body, None
    await refresh_library_folders(request)
    state: AgentState = request.app.state.agent_state
    overrides = model_paths.parse_rules(
        patch[model_paths.CONFIG_KEY]
        if model_paths.CONFIG_KEY in patch
        else state.get_config(model_paths.CONFIG_KEY)
    )
    chosen = raw.strip()
    why = model_copies.library_overlap(chosen, _library_roots_here(request, overrides))
    if why is None:
        return body, None
    del patch[model_copies.DIR_KEY]
    return ConfigUpdateRequest.model_validate(patch), ConfigFieldError(
        key=model_copies.DIR_KEY,
        message=(
            f"{chosen} {why}. Choose a folder outside every Library folder: Eugene never "
            "writes model copies into the Library."
        ),
    )


@router.post("/v1/library/folders/check", response_model=LibraryFolderReach)
async def check_library_folders(
    request: Request, body: LibraryFolderCheckRequest | None = None
) -> LibraryFolderReach:
    """Where each Library folder is on this host, and whether it is there.

    One row per folder: the path this node would open, which rule said
    so (the folder's own mount, this node's override, or none), whether
    it exists here, and how many of the library's models under it are
    reachable. `pathMappings` in the body stands in for the saved
    overrides -- the Test beside an unsaved edit. Refreshes this node's
    copy of the folder list on the way when the library can be reached.
    """
    state: AgentState = request.app.state.agent_state
    cache = folder_cache_for(request)
    if cache is None:
        return LibraryFolderReach(libraryConsulted=False, folders=[])
    consulted = await refresh_library_folders(request)
    if body is not None and body.pathMappings is not None:
        overrides = model_paths.parse_rules(
            [m.model_dump(by_alias=True) for m in body.pathMappings]
        )
    else:
        overrides = model_paths.parse_rules(state.get_config(model_paths.CONFIG_KEY))
    library = await library_client_for(request)
    models = await library.list_models() if library is not None else None
    # Real filesystem calls, off the event loop: a dead share blocks for
    # as long as the OS allows.
    return await asyncio.to_thread(
        library_folders.check_reach,
        cache,
        overrides,
        models,
        library_consulted=consulted,
    )


async def _announce_advertise_url(request: Request) -> None:
    """Tell the control root this node moved, after a config edit.

    Never raises and never fails the edit: the config change is already
    persisted and correct locally, and a management-plane call that
    could undo an operator's save would be worse than one that logs.
    """
    identity = getattr(request.app.state, "node_identity", None)
    if identity is None or not identity.record.enrolled:
        return
    state: AgentState = request.app.state.agent_state
    settings = request.app.state.settings
    url = await enrollment.resolve_advertise_url(
        configured=state.get_config("advertiseUrl"),
        control_url=identity.record.control_url,
        bind_port=int(settings.bind_port),
        persisted=identity.record.advertise_url,
    )
    if url is None:
        return
    identity.record_advertise_url(url)
    await enrollment.announce_address(
        store=identity,
        url=url,
        transport=getattr(request.app.state, "control_transport", None),
    )
