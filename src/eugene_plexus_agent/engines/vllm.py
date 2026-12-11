"""vLLM adapter — drives the operator's own `vllm serve`, its official image,
or (row 73, Linux) the vLLM Eugene installed in a private environment.

**Row 73:** on Linux Eugene does install vLLM's Python environment
(`vllm_managed.py`): a pinned, checked `uv` makes it with uv's own Python and
installs the vLLM version this release pins. What follows about not
installing it is still true everywhere else, and of "My own vLLM".

**Row 42:** the agent does pull vLLM's official container image (by
digest, as an install with progress) and runs it with Docker or Podman
(`vllm_container.py`, `container_images.py`); the same `serve` arguments
(`_serve_args`) go to both. What follows is about the Python environment.

Before row 73 we never installed vLLM's Python environment. Its unit of
installation is a Python environment (an interpreter of a version we do
not control, several GB per copy, three of six targets on a non-default
package index, Apple silicon on a separate project entirely, and no single
digest that verifies the result), so `install_policy` was `manual` on
every host; it still is off Linux.
What this adapter adds is the half that makes *driving* it respectable
rather than a shrug: discovery that finds the operator's venv through an
install-wide config path, a refusal that names the exact install command
for the detected host, and an environment readout that says which
PyTorch build is actually in there.

Every claim about vLLM's behaviour below is read off upstream source at
**v0.29.0** (tagged 2026-09-09), file named at each one. **No vLLM
process has run for this project** — the dev box is Windows and vLLM
has no Windows build — so the readiness *timing* here is designed, not
measured. The state machine is unit-tested against a fake process handle
and a fake HTTP probe; the wall-clock budget is not, and the first Linux
acceptance run should treat `startup_budget_seconds` as the number most
likely to be wrong.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import httpx

from .._generated.models import (
    Accelerator,
    Arch,
    ConfigField,
    ConfigSchema,
    ConfigValueType,
    EngineFitModel,
    EngineKind,
    FitModelKind,
    FrameworkAccelerator,
    HostAccelerator,
    ManualInstall,
    MlxQuantizationRule,
    ModelFormat,
    ModelRequirement,
    ModelRequirementAuthority,
    Origin,
    Os,
    Policy,
    PythonEngine,
    RuntimeCapabilities,
    RuntimePromptCache,
    RuntimeSpec,
    RuntimeSpeculation,
)
from ..child_env import child_environment
from . import prompt_cache, same_answer, speculation, vllm_container
from .base import (
    DiscoveredBinary,
    EngineAdapter,
    NotAnswering,
    Readiness,
    Ready,
    default_model_alias,
)
from .base import (
    probe_client as _probe_client,
)

log = logging.getLogger(__name__)

# Readiness probes run on the supervisor's poll cadence. Short on purpose:
# during a load vLLM's port is bound but not listening (`launcher.py`
# `create_server_socket` calls `bind()` and returns with no `listen()`),
# so connections are refused instantly and a long timeout would only make
# each poll slow. The budget for the load is a different knob — below.
_PROBE_TIMEOUT_SECONDS = 2.0

# How long a silent load may run before the supervisor flags it. vLLM's
# startup is dominated by `torch.compile` and CUDA graph capture, which
# for a large model is minutes rather than seconds. Ten is a design
# estimate, not a measurement — see the module docstring. `enforceEager`
# is the curated flag that trades throughput for a much shorter start.
STARTUP_BUDGET_SECONDS = 600.0

# Interpreter probe: reads distribution metadata through the environment's
# own Python. Cheap — `importlib.metadata` reads `METADATA` files and
# imports nothing of vLLM's — and layout-agnostic, which a glob over
# `site-packages` is not (venv, uv, conda and `--user` all differ).
_ENV_PROBE_TIMEOUT_SECONDS = 10.0
_ENV_PROBE_SCRIPT = """
import importlib.metadata as m, json, sys
def v(name):
    try:
        return m.version(name)
    except m.PackageNotFoundError:
        return None
py = "%d.%d.%d" % sys.version_info[:3]
print(json.dumps({"python": py, "vllm": v("vllm"), "torch": v("torch")}))
""".strip()

# Upstream's own install pages. `docsUrl` is the one field of a
# `ManualInstall` that always exists, because upstream's instructions are
# correct for longer than any copy we make of them.
INSTALL_DOCS_URL = "https://docs.vllm.ai/en/latest/getting_started/installation/"
GPU_INSTALL_DOCS_URL = INSTALL_DOCS_URL + "gpu/"
CPU_INSTALL_DOCS_URL = INSTALL_DOCS_URL + "cpu/"
VLLM_METAL_URL = "https://github.com/vllm-project/vllm-metal"

# The step every install path ends with, and the reason `vllmBinary`
# exists at all.
_THEN_CONFIGURE = (
    "Then set `vllmBinary` in the agent's config to that environment's `bin/vllm` "
    "console script — its shebang binds its own interpreter, so nothing needs "
    "activating."
)
_VENV_FIRST = (
    "Run inside the environment that will hold vLLM: "
    "`uv venv --python 3.12 --seed && source .venv/bin/activate`. "
)


def model_length(flags: dict[str, object]) -> int | None:
    """The context this launch asks vLLM for (`maxModelLen`), or None: then
    vLLM takes the model's own, and admission measures that (LS6)."""
    value = flags.get("maxModelLen")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None


#: vLLM's own `CacheConfig.gpu_memory_utilization` default (upstream main,
#: 2026-10-09; 0.9 in releases before it): the share of each card it takes
#: when a launch sets none.
DEFAULT_GPU_MEMORY_UTILIZATION = 0.92


class VllmAdapter(EngineAdapter):
    kind = EngineKind.vllm
    binary_name = "vllm"

    # safetensors only. Upstream's GGUF path exists and is documented as
    # "highly experimental and under-optimized", needing a second
    # `--tokenizer` model because converting a GGUF tokenizer is unstable.
    # Listing `gguf` here would light up a launch button across the whole
    # GGUF population llama.cpp already serves properly.
    model_formats = (ModelFormat.safetensors,)
    #: Not an MLX-quantized folder (integer-packed weights only MLX reads);
    #: whether it knows the architecture, only vLLM's registry says, at load.
    accepts = (
        ModelRequirement(
            format=ModelFormat.safetensors,
            mlxQuantization=MlxQuantizationRule.forbidden,
            authority=ModelRequirementAuthority.engine,
            preference=20,
            note="vLLM checks the architecture when it loads",
        ),
    )
    #: Its share of each card's total memory, taken at start; it refuses to
    #: start with less free, splits the model evenly across the cards it
    #: uses and moves nothing to system memory (LS6; vLLM's own
    #: `request_memory`). The share when a launch sets none is vLLM's
    #: default, 0.92 on upstream main (0.9 before).
    fit_model = EngineFitModel(
        kind=FitModelKind.reserved_share, gpuMemoryUtilization=DEFAULT_GPU_MEMORY_UTILIZATION
    )

    # The load-bearing difference from llama-server. vLLM binds its
    # listening socket before the engine initialises (upstream issue
    # #8204, to avoid a Ray race) and does not `listen()` until the model
    # is resident: `launchers/api_server/entry.py` orders it socket →
    # engine load → `build_and_serve`. So a TCP probe cannot tell
    # `loading` from `crashed` for minutes, and the supervisor — which
    # holds the pid — is the only thing that can. `interpret_readiness`
    # in `base.py` is where "alive and refusing connections" becomes
    # `Loading`.
    answers_while_loading = False
    startup_budget_seconds = STARTUP_BUDGET_SECONDS

    configured_binary_key = "vllmBinary"

    @property
    def install_policy(self) -> Policy:  # type: ignore[override]
        """Row 73: managed on Linux, where Eugene installs vLLM into a private
        Python environment; manual everywhere else."""
        from . import vllm_managed

        return Policy.managed if vllm_managed.offered_here() else Policy.manual

    # --- discovery --------------------------------------------------------

    def describe(self, path: Path, origin: Origin) -> DiscoveredBinary:
        """Inspect the console script's environment once, for both the
        version and the `python` block on the descriptor."""
        path = self.trusted(path)
        env = inspect_python_environment(path)
        return DiscoveredBinary(
            path=path,
            origin=origin,
            version=env.packageVersion if env is not None else None,
            python=env,
        )

    def probe_version(self, binary: Path) -> str | None:
        """The package version, from distribution metadata.

        Never `vllm --version`: upstream registers it as an argparse
        `action="version"` behind a module chain that imports vLLM and
        therefore PyTorch (`entrypoints/cli/main.py`), and paying a torch
        import to render a settings panel is not acceptable. Same trade
        the managed store makes for llama.cpp, for a different reason.
        """
        env = inspect_python_environment(binary)
        return env.packageVersion if env is not None else None

    def default_env(self, spec: RuntimeSpec, binary: DiscoveredBinary) -> dict[str, str]:
        """The two variables vLLM 0.29.0 cannot start without here.

        Both were found by running the engine on a host nobody had
        prepared, and both killed it 20-40s into a load from inside a
        subprocess, with a traceback that named neither the cause nor the
        cure. Neither is a preference: without them there is no engine.

        `VLLM_WSL2_ENABLE_PIN_MEMORY` — on WSL2 vLLM disables pinned
        memory by default (a small performance regression on that
        kernel), and 0.29.0's model runner then hard-requires it anyway
        via a UVA buffer, because `is_uva_available()` *is*
        `is_pin_memory_available()`. The result is
        `RuntimeError: UVA is not available`. Upstream owns the switch
        and gates it on a kernel floor of 4.19.121, so setting it on an
        older kernel changes nothing — upstream still refuses, and that
        refusal is not ours to override.

        `VLLM_USE_FLASHINFER_SAMPLER` — FlashInfer JIT-compiles its
        *sampling* kernels and wants a full CUDA toolkit; with no `nvcc`
        the engine dies with
        `Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist`.
        Note it is the sampler and not attention: attention picked
        prebuilt FlashAttention 2 and was never the problem. Turning it
        off falls back to PyTorch-native sampling, which is *correct* and
        slightly slower on large batches — so this one does trade a
        little throughput, and it is still the right default, because the
        thing it is traded against is not starting. An operator who
        installs a toolkit gets the fast path back automatically, and one
        who wants it without a toolkit can set the variable to `1` and
        watch it fail on purpose.
        """
        env: dict[str, str] = {}
        if same_answer.KEY in (spec.flags or {}):
            env[same_answer.VLLM_ENV] = str(int((spec.flags or {}).get(same_answer.KEY) is True))
        if _is_wsl():
            env["VLLM_WSL2_ENABLE_PIN_MEMORY"] = "1"
        if not _cuda_toolkit_present():
            env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        return env

    def explain_exit(self, return_code: int, output_tail: str) -> str | None:
        """Name the host prerequisite behind a known startup death.

        vLLM compiles at *first use* rather than at install, so a
        perfectly good `pip install` leaves three ways for the engine to
        die on a clean host. The traceback is forty frames of someone
        else's code and mentions the fix in none of them.
        """
        short = _SHM_SPACE_RE.search(output_tail)
        if short:
            needed, free = int(short.group(1)), int(short.group(2))
            return (
                f"vLLM could not keep {needed / 1024:g} GiB of prompt cache in system memory: "
                f"it holds that buffer in /dev/shm, which has {free} MiB free. Lower Prompt "
                "cache in system memory on this profile, or give /dev/shm more room: in the "
                "container, raise Shared memory (GiB) on this profile (--shm-size)."
            )
        container = _explain_container(output_tail)
        if container is not None:
            return container
        for signature, explanation in _EXIT_EXPLANATIONS:
            if signature in output_tail:
                return explanation
        return None

    def prompt_cache_view(self, spec: RuntimeSpec, argv: list[str]) -> RuntimePromptCache | None:
        """CPU KV offload as this runtime was started with it (PC7), from its command line."""
        return prompt_cache.vllm_view(spec, argv)

    def declaration_problem(self, spec: RuntimeSpec) -> str | None:
        flags = spec.flags or {}
        source = flags.get(vllm_container.KEY_SOURCE)
        if source not in (None, *SOURCES):
            return (
                f"Run vLLM from (source) is {', '.join(repr(s) for s in SOURCES)}, not {source!r}"
            )
        shm = flags.get(vllm_container.KEY_SHM)
        if shm is not None and (
            isinstance(shm, bool) or not isinstance(shm, int | float) or not 1 <= shm <= 1024
        ):
            return f"Shared memory (shmSizeGiB) is a number of GiB from 1 to 1024, not {shm!r}"
        return speculation.declaration_problem(spec.modelPath, spec.flags)

    def companion_files(self, spec: RuntimeSpec) -> tuple[str, ...]:
        found = speculation.companion(spec.flags)
        return (found,) if found else ()

    def speculation_view(self, spec: RuntimeSpec, argv: list[str]) -> RuntimeSpeculation | None:
        """Read what was launched without probing an executable on the event loop."""
        if not argv:
            return None
        manual = speculation.vllm_by_hand(spec.extraArgs)
        ran = speculation.vllm_in_argv(argv)
        if ran is not None:
            types, draft = ran
            note = speculation.VLLM_BY_HAND if manual else None
            if (
                not manual
                and types != ["ngram"]
                and (spec.flags or {}).get(speculation.REUSE_TEXT_KEY) is not False
            ):
                note = speculation.VLLM_MODEL_WINS
            return RuntimeSpeculation(types=types, draftModelPath=draft, note=note)
        if manual:
            return RuntimeSpeculation(types=[], note=speculation.VLLM_BY_HAND)
        try:
            planned = speculation.vllm_plan(spec.flags or {}, extra_args=None, offered=None)
        except ValueError as exc:
            return RuntimeSpeculation(types=[], note=str(exc))
        return RuntimeSpeculation(types=[], note=planned.note) if planned.note else None

    async def read_speculation(self, base_url: str) -> tuple[int | None, int | None] | None:
        """`(drafted, accepted)` from vLLM's default Prometheus endpoint."""
        try:
            response = await _probe_client().get(
                f"{base_url.rstrip('/')}/metrics", timeout=_PROBE_TIMEOUT_SECONDS
            )
        except httpx.HTTPError as exc:
            log.debug("speculation counters from %s: %s", base_url, exc)
            return None
        if not response.is_success:
            return None
        return speculation.vllm_parse_metrics(response.text)

    async def read_load(self, base_url: str) -> int | None:
        """vLLM's `GET /load`: `{"server_load": n}`, the requests occupying the
        engine now from every client. Open without `--api-key`, as `/health` is.
        Anything that is not a count of at least 0 is unknown."""
        try:
            response = await _probe_client().get(
                f"{base_url.rstrip('/')}/load", timeout=_PROBE_TIMEOUT_SECONDS
            )
            body = response.json() if response.is_success else None
        except (httpx.HTTPError, ValueError) as exc:
            log.debug("engine load from %s: %s", base_url, exc)
            return None
        load = body.get("server_load") if isinstance(body, dict) else None
        if isinstance(load, int) and not isinstance(load, bool) and load >= 0:
            return load
        return None

    def manual_install(self, host: HostAccelerator) -> ManualInstall:
        """The install command for this host, copied from upstream's
        v0.29.0 install pages — never composed. A command that does not
        work is worse than no command, because the operator will believe
        it; where upstream names none, `command` is absent and `notes`
        says why."""
        return manual_install_for(host)

    # --- launching --------------------------------------------------------

    def build_argv(self, spec: RuntimeSpec, binary: DiscoveredBinary, port: int) -> list[str]:
        """`<vllm> serve <model> ...` for the owner's own vLLM."""
        return [
            str(binary.path),
            *self._serve_args(spec, port, offered=lambda: _supported_long_flags(binary.path)),
        ]

    def build_container_launch(
        self, spec: RuntimeSpec, port: int, context: vllm_container.Context
    ) -> vllm_container.ContainerLaunch:
        """The same `serve` arguments inside `docker run` (row 42): the image's
        `vllm` entrypoint, the model's folder read only, the port on loopback
        unless the profile names a host. `spec` carries this machine's paths."""
        return vllm_container.plan_launch(
            spec,
            port,
            context,
            lambda inside: self._serve_args(inside, inside.port or port, offered=context.offered),
        )

    def _serve_args(
        self,
        spec: RuntimeSpec,
        port: int,
        *,
        offered: Callable[[], frozenset[str] | None],
    ) -> list[str]:
        """Everything after the program: what the native path and the container
        share. `offered` lists the flags this build's help names, asked only
        when a setting needs it (it imports PyTorch)."""
        # The model is positional: `vllm serve [model_tag] [options]`
        # (`entrypoints/cli/serve.py`, which copies `model_tag` onto
        # `args.model` and hides `--model` from `vllm serve --help`).
        argv = [
            "serve",
            spec.modelPath,
            "--host",
            spec.host or "127.0.0.1",
            "--port",
            str(port),
        ]

        # Always. vLLM's `served_model_name` defaults to the `--model`
        # argument verbatim (`config/model.py`), and we launch by
        # absolute path — so leaving it unset would publish
        # `/home/you/models/Qwen3-8B` as an OpenAI model id: the
        # operator's directory layout leaked to every client, and a
        # routing key that differs per host for the same model.
        alias = spec.modelAlias or default_model_alias(spec.modelPath)
        argv += ["--served-model-name", alias]

        # Always, too (PC5, 2026-10-02). vLLM caches prompt prefixes by
        # default but says how much it reused, on chat completions, only
        # with this flag: measured on 0.29.0, two requests sharing a 5,136-
        # token prefix reported `prompt_tokens_details: None` without it and
        # `cached_tokens: 5136` with it. The driver speaks chat completions,
        # so without it Eugene could show no vLLM cache at all. It changes
        # what is reported, never what is computed.
        argv.append("--enable-prompt-tokens-details")

        flags = spec.flags or {}
        for field in self.flag_schema().fields:
            if field.key == "missingCard":
                continue
            if (
                field.key in (prompt_cache.KV_OFFLOAD_KEY, same_answer.KEY)
                or field.key in speculation.KEYS
                or field.key in (vllm_container.KEY_SOURCE, vllm_container.KEY_SHM)
            ):
                continue
            if field.key not in flags:
                continue
            value = flags[field.key]
            if value is None:
                continue
            cli = _FLAG_CLI_NAMES[field.key]
            if field.valueType == ConfigValueType.boolean:
                # vLLM's booleans are `argparse.BooleanOptionalAction`
                # (`engine/arg_utils.py` `_compute_kwargs`): `--enforce-eager`
                # turns it on, `--no-enforce-eager` off, and neither takes
                # a value. Every curated boolean defaults to off upstream,
                # so absent is the same as false.
                if value:
                    argv.append(cli)
            else:
                argv += [cli, str(value)]

        # CPU KV offload (row 9, PC7), only when the profile asks for it and this build's
        # own `--help` lists it: a flag it does not know ends the engine on an argument
        # error, and a build whose help could not be read is not guessed at.
        offload = prompt_cache.kv_offload_gib(flags)
        if offload is not None:
            listed = offered()
            if listed is not None and prompt_cache.KV_OFFLOAD_FLAG in listed:
                argv += [
                    prompt_cache.KV_OFFLOAD_BACKEND_FLAG,
                    "native",
                    prompt_cache.KV_OFFLOAD_FLAG,
                    f"{offload:g}",
                ]
            else:
                log.warning(
                    "%s: this vLLM does not list %s (or its help could not be read), so Prompt "
                    "cache in system memory is not passed",
                    spec.name,
                    prompt_cache.KV_OFFLOAD_FLAG,
                )

        # SD2: one JSON config. Do not probe when off or set by hand. Use the same
        # cached build-help probe as KV offload, and omit an unsupported flag.
        if not speculation.vllm_by_hand(spec.extraArgs) and (
            flags.get(speculation.DRAFT_WITH_KEY) not in (None, "off")
            or flags.get(speculation.REUSE_TEXT_KEY) is not False
        ):
            planned = speculation.vllm_plan(flags, extra_args=spec.extraArgs, offered=offered())
            argv += list(planned.argv)
            if planned.note and not planned.argv:
                log.warning("%s: %s The profile's setting is not passed", spec.name, planned.note)

        # Row 61: LoRA adapters beside the model, each served under its own
        # name, which the companion sends as `model` to apply it.
        argv += lora_argv(spec)

        # Verbatim, last, so an operator can always override something the
        # curated surface generated above.
        if spec.extraArgs:
            argv += list(spec.extraArgs)
        return argv

    loads_adapters = True

    def working_directory(self, spec: RuntimeSpec, binary: DiscoveredBinary) -> str | None:
        """Inherit the agent's cwd unless told otherwise.

        The base default — the binary's own directory — exists for
        prebuilt llama.cpp releases that keep shared libraries beside the
        executable. A console script has no such need, and running from
        the venv's `bin/` would be a strange place to leave any
        relative-path output.
        """
        return spec.workingDirectory or None

    # --- observing --------------------------------------------------------

    async def probe_readiness(
        self,
        base_url: str,
        *,
        established: bool = False,
        headers: dict[str, str] | None = None,
    ) -> Readiness:
        """Read vLLM's `/health`.

        Thinner than llama-server's (`serve/instrumentator/health.py`):
        **200 with an empty body**, or 503 only on `EngineDeadError`.
        There is no loading status to read back, and no capabilities.
        Unguarded by `--api-key` (`serve/middleware/authenticate.py`
        guards only `/v1`, `/v2`, `/inference`, `/cohere`), so the probe
        needs no credential.

        During the load this call gets connection refused, and that is
        reported as `NotAnswering(reached=False)` — *not* as loading.
        This probe sees only the network; the supervisor, which knows
        whether the pid is alive, makes the call. See `base.py`.
        """
        url = base_url.rstrip("/")
        try:
            response = await _probe_client().get(f"{url}/health", timeout=_PROBE_TIMEOUT_SECONDS)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            return NotAnswering(detail=str(e), reached=False)
        except httpx.HTTPError as e:
            # Connected, then nothing usable came back. Not silence.
            return NotAnswering(detail=str(e), reached=True)

        if response.status_code == 503:
            # Not loading. A 503 here is `EngineDeadError`: the API
            # server is up and the engine core behind it has died. Expect
            # the process to exit shortly and the supervisor to report it.
            return NotAnswering(
                detail=(
                    "/health returned 503: vLLM's engine core is dead (EngineDeadError). "
                    "The API server is up but nothing behind it can serve; check the "
                    "captured engine output."
                ),
                reached=True,
            )
        if not response.is_success:
            return NotAnswering(detail=f"/health returned {response.status_code}", reached=True)

        version, capabilities = await self._read_back(url)
        return Ready(capabilities=capabilities, version=version)

    async def _read_back(self, url: str) -> tuple[str | None, RuntimeCapabilities | None]:
        """What a serving vLLM will tell us about itself. Best-effort.

        `/version` is `{"version": "0.29.0"}` (`serve/instrumentator/basic.py`).
        `GET /v1/models` carries `max_model_len` on each card
        (`entrypoints/openai/models/serving.py`), which is the effective
        context as the engine resolved it — read rather than inferred
        from `maxModelLen`, because `auto` and a too-large request both
        get resolved by the engine, and the resolved number is the true
        one. Nothing reports the sequence budget back, so `parallelSlots`
        stays unknown rather than being copied off the spec.

        `/v1/models` is behind `--api-key` if the operator set one via
        `extraArgs`; a 401 there just leaves capabilities empty. A runtime
        that is serving but will not describe itself is still ready.
        """
        version: str | None = None
        capabilities: RuntimeCapabilities | None = None
        try:
            client = _probe_client()
            v = await client.get(f"{url}/version", timeout=_PROBE_TIMEOUT_SECONDS)
            if v.is_success:
                body = v.json()
                if isinstance(body, dict) and isinstance(body.get("version"), str):
                    version = body["version"]
            models = await client.get(f"{url}/v1/models", timeout=_PROBE_TIMEOUT_SECONDS)
            if models.is_success:
                capabilities = _capabilities_from_models(models.json())
        except (httpx.HTTPError, json.JSONDecodeError, ValueError) as e:
            log.debug("read-back from %s failed: %s", url, e)
        return version, capabilities

    # --- configuring ------------------------------------------------------

    def flag_schema(self) -> ConfigSchema:
        from ..card_launch import missing_card_field

        return ConfigSchema(
            component="engine:vllm",
            categories=_CATEGORIES,
            fields=[*_FLAG_FIELDS, missing_card_field()],
        )


# --------------------------------------------------------------------------- #
# Environment inspection
# --------------------------------------------------------------------------- #


def inspect_python_environment(binary: Path) -> PythonEngine | None:
    """Describe the environment a `vllm` console script belongs to.

    The script's shebang names the interpreter; the interpreter's own
    `importlib.metadata` names the versions. Nothing of vLLM is imported.
    None when the file has no readable shebang (a Windows console-script
    launcher is a PE binary, and vLLM does not run there anyway) — the
    descriptor then carries no `python` block rather than a made-up one.
    """
    interpreter = interpreter_from_shebang(binary)
    if interpreter is None:
        return None
    probed = _probe_interpreter(interpreter)
    torch_version = probed.get("torch") if probed else None
    return PythonEngine(
        interpreter=interpreter,
        pythonVersion=probed.get("python") if probed else None,
        packageVersion=probed.get("vllm") if probed else None,
        torchVersion=torch_version,
        accelerator=accelerator_from_torch_version(torch_version),
    )


def interpreter_from_shebang(script: Path) -> str | None:
    """The interpreter a console script runs under, from its first line.

    Handles both forms setuptools and uv write — an absolute path, or
    `/usr/bin/env python3` resolved through PATH. A binary or an
    unreadable file yields None.

    Returned as the string the shebang wrote rather than a `Path`, so
    the descriptor reports exactly what the script will execute — and
    so a POSIX shebang read on a Windows dev box is not rewritten with
    backslashes on the way out.
    """
    try:
        with script.open("rb") as f:
            first = f.readline(4096)
    except OSError:
        return None
    if not first.startswith(b"#!"):
        return None
    line = first[2:].decode("utf-8", errors="replace").strip()
    if not line:
        return None
    parts = line.split()
    from .. import exec_trust

    if exec_trust.own_account():
        # Run as Eugene's own account (row 8c), only the absolute
        # interpreter the check walked: never a bare name PATH or the
        # folder the probe starts in would choose, never `env`.
        if not parts[0].startswith("/") or PurePosixPath(parts[0]).name == "env":
            return None
        return parts[0]
    if parts[0].endswith("/env") and len(parts) > 1:
        return shutil.which(parts[1])
    return parts[0]


def _probe_interpreter(interpreter: str) -> dict[str, str | None] | None:
    try:
        proc = subprocess.run(
            [interpreter, "-I", "-c", _ENV_PROBE_SCRIPT],
            capture_output=True,
            env=child_environment(),
            text=True,
            timeout=_ENV_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("environment probe via %s failed: %s", interpreter, e)
        return None
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        parsed = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return {
        key: (str(value) if isinstance(value, str) else None)
        for key, value in parsed.items()
        if key in {"python", "vllm", "torch"}
    }


def accelerator_from_torch_version(version: str | None) -> FrameworkAccelerator | None:
    """What the installed PyTorch was built for, from its local version tag.

    `2.9.0+cu129` is CUDA, `+rocm7.0` is ROCm, `+xpu` is Intel, `+cpu` is
    a CPU-only build. A version with **no tag** is `unknown`, not `none`:
    PyPI forbids local version tags, so PyPI's own Linux wheel — which
    *is* a CUDA build — reports a bare `2.9.0`, and so does the CPU-only
    macOS wheel. Reporting `none` there would claim a definite absence
    of acceleration that the data does not support.
    """
    if version is None:
        return None
    _, plus, tag = version.partition("+")
    if not plus or not tag:
        return FrameworkAccelerator.unknown
    tag = tag.lower()
    if tag.startswith("cu"):
        return FrameworkAccelerator.cuda
    if tag.startswith("rocm"):
        return FrameworkAccelerator.rocm
    if tag.startswith("xpu"):
        return FrameworkAccelerator.xpu
    if tag.startswith("cpu"):
        return FrameworkAccelerator.none
    return FrameworkAccelerator.unknown


def _capabilities_from_models(body: object) -> RuntimeCapabilities | None:
    if not isinstance(body, dict):
        return None
    data = body.get("data")
    if not isinstance(data, list) or not data:
        return None
    first = data[0]
    if not isinstance(first, dict):
        return None
    context = first.get("max_model_len")
    return RuntimeCapabilities(
        contextLength=int(context) if isinstance(context, int) and context > 0 else None,
        parallelSlots=None,
        embeddings=None,
        multimodal=None,
    )


# --------------------------------------------------------------------------- #
# Manual install
# --------------------------------------------------------------------------- #


#: The release the recipes below name wherever one has to be named (a wheel
#: or a versioned index). The curated flags were checked against 0.29.0 and
#: re-read at 0.30.0 by the drift audit of 2026-10-03, which is also the day
#: every URL here was HEAD-requested and every command resolved with
#: `uv pip compile` for Linux and Python 3.12.
RECIPE_VERSION = "0.30.0"
_ROCM_VARIANT = "rocm723"
_CPU_TAG = "2_39"
_RELEASES = "https://github.com/vllm-project/vllm/releases/download"


def _cpu_wheel(version: str, tag: str, machine: str) -> str:
    return f"{_RELEASES}/v{version}/vllm-{version}+cpu-cp38-abi3-manylinux_{tag}_{machine}.whl"


def _cuda_install(driver: str | None, machine: str) -> ManualInstall:
    """PyPI's wheel for a CUDA 13 driver, the `+cu129` wheel for a CUDA 12 one.

    **PyPI's wheel is CUDA 13.0** (`VLLM_MAIN_CUDA_VERSION = "13.0"` in
    `vllm/envs.py` at v0.30.0, with `[cu13]` extras; the release's
    alternative wheel is `+cu129`), so it needs a driver from the R580
    branch. This said 12.9, which is what upstream's install page still
    says. For the `+cu129` wheel upstream documents `--extra-index-url
    https://download.pytorch.org/whl/cu129`, which does NOT resolve under
    uv's default index strategy (that index's `packaging` is older than
    flashinfer needs; measured 2026-10-03); `--torch-backend=cu129` sends
    only PyTorch there, and resolved.
    """
    major: int | None = None
    if driver:
        try:
            major = int(driver.partition(".")[0])
        except ValueError:
            major = None
    cu129 = (
        f'uv pip install "{_RELEASES}/v{RECIPE_VERSION}/vllm-{RECIPE_VERSION}+cu129-cp38-abi3-'
        f'manylinux_2_28_{machine}.whl" --torch-backend=cu129'
    )
    if major is not None and major < 12:
        return ManualInstall(
            docsUrl=GPU_INSTALL_DOCS_URL,
            notes=(
                f"This machine's NVIDIA driver supports CUDA up to {driver}, and vLLM's "
                "wheels are built for CUDA 12.9 and 13.0. Update the NVIDIA driver, then "
                "install vLLM. " + _THEN_CONFIGURE
            ),
        )
    if major == 12:
        return ManualInstall(
            command=cu129,
            docsUrl=GPU_INSTALL_DOCS_URL,
            notes=(
                _VENV_FIRST + f"This machine's driver supports CUDA {driver}, and the wheel "
                "on PyPI is built for CUDA 13.0, so this is vLLM "
                f"{RECIPE_VERSION}'s CUDA 12.9 wheel from its GitHub release, with the "
                "matching PyTorch. Blackwell GPUs need CUDA 12.8 or newer. A driver from "
                "the R580 branch or newer can take PyPI's wheel instead: "
                "`uv pip install vllm --torch-backend=auto`. " + _THEN_CONFIGURE
            ),
        )
    return ManualInstall(
        command="uv pip install vllm --torch-backend=auto",
        docsUrl=GPU_INSTALL_DOCS_URL,
        notes=(
            _VENV_FIRST + "The wheel on PyPI is built against CUDA 13.0 and bundles "
            "PyTorch, so it needs an NVIDIA driver from the R580 branch or newer (one "
            "whose nvidia-smi reports CUDA 13.0 or above); `--torch-backend=auto` picks "
            "the PyTorch build matching the installed driver. "
            + (
                ""
                if major is not None
                else "This machine's driver did not report its CUDA version. "
            )
            + f"For a CUDA 12 driver use the +cu129 wheel instead: `{cu129}`. "
            + _THEN_CONFIGURE
        ),
    )


def manual_install_for(host: HostAccelerator) -> ManualInstall:
    """Upstream's install command for this host, verbatim.

    Commands and constraints come from
    `docs/getting_started/installation/{gpu.cuda,gpu.rocm,gpu.xpu,gpu.apple,cpu.*}.inc.md`
    at v0.29.0, **corrected 2026-10-03 against what v0.30.0 actually
    publishes**, where the page and the release disagree (CUDA 13.0 on
    PyPI, ROCm 7.2.3 and glibc 2.39, the XPU wheel's triton shim, the CPU
    wheel's glibc tag): every URL was HEAD-requested and every command
    resolved with `uv pip compile` that day. Where upstream names no
    single command — Windows, Apple silicon, an unrecognised host, a
    driver too old for any wheel — `command` is omitted and `notes`
    carries the way in.
    """
    if host.os is Os.windows:
        return ManualInstall(
            docsUrl=INSTALL_DOCS_URL,
            notes=(
                "vLLM has no Windows build and upstream's answer is WSL. Install a "
                "Linux distribution under WSL2, install vLLM inside it, and run this "
                "agent there too — a runtime has to be supervised from the host it "
                "runs on."
            ),
        )
    if host.os is Os.macos:
        return ManualInstall(
            docsUrl=GPU_INSTALL_DOCS_URL,
            notes=(
                f"Apple silicon is served by vLLM-Metal ({VLLM_METAL_URL}), a separate "
                "community project with its own wheels and an MLX compute backend. "
                "This agent does not drive it: whether it is the same adapter is an "
                "open question with nothing to answer it yet."
            ),
        )
    if host.os is None:
        return ManualInstall(
            docsUrl=INSTALL_DOCS_URL,
            notes=(
                "Could not identify this operating system, so there is no way to name "
                "the right wheel. Upstream's install index lists every target."
            ),
        )

    # Linux.
    accelerator = host.accelerator or Accelerator.none
    machine = "aarch64" if host.arch is Arch.arm64 else "x86_64"
    if accelerator is Accelerator.cuda:
        return _cuda_install(host.acceleratorVersion, machine)
    if accelerator is Accelerator.rocm:
        return ManualInstall(
            command=(
                f"uv pip install vllm=={RECIPE_VERSION} --extra-index-url "
                f"https://wheels.vllm.ai/rocm/{RECIPE_VERSION}/{_ROCM_VARIANT}"
            ),
            docsUrl=GPU_INSTALL_DOCS_URL,
            notes=(
                _VENV_FIRST + f"That index holds vLLM {RECIPE_VERSION} built for ROCm 7.2.3 "
                f"(`+{_ROCM_VARIANT}`), for Python 3.12 only and x86_64 manylinux_2_39, so "
                "glibc 2.39 or newer (Ubuntu 24.04 or newer). With uv, another Python stops "
                "with *no wheels with a matching Python* and an older glibc with *no wheels "
                "with a matching platform tag*; pip instead merges the index with PyPI and "
                "installs the CUDA wheel, which fails on AMD GPUs with a missing libcudart, so "
                "use uv. The unversioned index, "
                "https://wheels.vllm.ai/rocm/vllm, serves whichever release is newest, which "
                f"can be ahead of the {RECIPE_VERSION} this adapter was checked against. "
                + _THEN_CONFIGURE
            ),
        )
    if accelerator is Accelerator.sycl:
        return ManualInstall(
            command=(
                f'uv pip install "vllm=={RECIPE_VERSION}+xpu" '
                f"--extra-index-url https://wheels.vllm.ai/{RECIPE_VERSION}/xpu "
                "--extra-index-url https://wheels.vllm.ai/xpu "
                "--extra-index-url https://download.pytorch.org/whl/xpu "
                "--index-strategy unsafe-best-match"
            ),
            docsUrl=GPU_INSTALL_DOCS_URL,
            notes=(
                _VENV_FIRST + f"vLLM {RECIPE_VERSION}'s Intel XPU wheel, from that release's "
                "own index, for Python 3.12 and x86_64 only. The second index carries the "
                "`triton==3.7.2+xpu` shim the wheel requires (the release's index has only "
                "3.8.0); without it the resolver falls back to the CUDA wheel, which is why "
                "the command names `+xpu`: a missing shim fails here instead. The third is "
                "PyTorch's XPU build. " + _THEN_CONFIGURE
            ),
        )
    if accelerator is Accelerator.none:
        return ManualInstall(
            command=f'uv pip install "{_cpu_wheel(RECIPE_VERSION, _CPU_TAG, machine)}" '
            "--torch-backend cpu",
            docsUrl=CPU_INSTALL_DOCS_URL,
            notes=(
                _VENV_FIRST + f"vLLM {RECIPE_VERSION}'s CPU wheel is manylinux_2_39, so it "
                "needs glibc 2.39 or newer (Ubuntu 24.04 or newer). On an older glibc use "
                f"0.29.0's, which is manylinux_2_34: "
                f"{_cpu_wheel('0.29.0', '2_34', machine)} (same command). The tag changes "
                "between releases -- 2_34 at 0.29.0, 2_39 at 0.30.0 (vllm#58270), and 2_34 "
                "again in 0.31.0, tagged but not published on 2026-10-03 (vllm#58515) -- so "
                "read a release's assets before naming another version. CPU wheels exist "
                "since 0.17.0 for x86 with AVX512/AVX2 and since "
                "0.11.2 for Arm. On x86, upstream says to add Intel OpenMP to LD_PRELOAD "
                "before running. No GPU was detected on this host, so this is the CPU build "
                "- expect it to be slow. " + _THEN_CONFIGURE
            ),
        )
    # An accelerator this adapter has no upstream command for (`metal` on
    # Linux cannot happen; anything new lands here).
    return ManualInstall(
        docsUrl=GPU_INSTALL_DOCS_URL,
        notes=(
            f"No upstream install command is known for accelerator {accelerator.value!r} "
            "on Linux. Upstream's GPU install page lists every supported target."
        ),
    )


# --------------------------------------------------------------------------- #
# Curated flags
# --------------------------------------------------------------------------- #

#: Row 73: where a vLLM runtime runs from (`source`).
SOURCE_MANAGED = "managed"
SOURCES = (SOURCE_MANAGED, vllm_container.SOURCE_CONTAINER, vllm_container.SOURCE_BINARY)

_CATEGORIES = {
    "speculation": "Speculative decoding",
    "memory": "Memory and context",
    "parallelism": "Parallelism",
    "performance": "Performance",
    "model": "Model loading",
    "container": "Container",
}

# Curated flags -> `vllm serve` CLI names. Every name checked against
# `vllm/engine/arg_utils.py` `add_cli_args` at v0.29.0, where each is an
# `add_argument` over the matching config dataclass field. Kept as a
# separate mapping from the schema so the UI-facing key never has to look
# like a CLI flag, and so an upstream rename touches one line.
_FLAG_CLI_NAMES: dict[str, str] = {
    "maxModelLen": "--max-model-len",  # ModelConfig.max_model_len
    "gpuMemoryUtilization": "--gpu-memory-utilization",  # CacheConfig.gpu_memory_utilization
    "tensorParallelSize": "--tensor-parallel-size",  # ParallelConfig.tensor_parallel_size
    "pipelineParallelSize": "--pipeline-parallel-size",  # ParallelConfig.pipeline_parallel_size
    "maxNumSeqs": "--max-num-seqs",  # SchedulerConfig.max_num_seqs
    "maxNumBatchedTokens": "--max-num-batched-tokens",  # SchedulerConfig.max_num_batched_tokens
    "dtype": "--dtype",  # ModelConfig.dtype
    "quantization": "--quantization",  # ModelConfig.quantization
    "kvCacheDtype": "--kv-cache-dtype",  # CacheConfig.cache_dtype
    "enforceEager": "--enforce-eager",  # ModelConfig.enforce_eager
    "trustRemoteCode": "--trust-remote-code",  # ModelConfig.trust_remote_code
    "tokenizer": "--tokenizer",  # ModelConfig.tokenizer
    # CacheConfig.kv_offloading_size, GiB; passed with `--kv-offloading-backend native` and
    # only to a build whose help lists it (`build_argv`).
    prompt_cache.KV_OFFLOAD_KEY: prompt_cache.KV_OFFLOAD_FLAG,
}


def refit_parallelism(
    flags: dict[str, object], cards: int, model_path: str
) -> tuple[dict[str, object], list[str]]:
    """Largest measured head-dividing tensor group that fits the cards left.

    Missing metadata is untested, so leave the engine to check it rather
    than inventing a head count or blocking the launch.
    """
    out = dict(flags)
    pipeline = int(str(flags.get("pipelineParallelSize", 1)))
    requested = int(str(flags.get("tensorParallelSize", 1)))
    upper = min(requested, cards // pipeline)
    tried = list(range(upper, 0, -1))
    if not tried:
        raise ValueError(
            f"vLLM has {cards} cards left; tried tensor sizes {tried} "
            f"with pipeline size {pipeline}."
        )
    try:
        config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        config = config.get("text_config", config)
        heads = int(config["num_attention_heads"])
    except (OSError, ValueError, KeyError, TypeError):
        log.warning(
            "vLLM attention heads could not be read from %s; the engine will check tensor size %s",
            model_path,
            upper,
        )
        heads = None
    chosen = next((n for n in tried if heads is None or heads % n == 0), None)
    if chosen is None:
        raise ValueError(
            f"vLLM has {heads} attention heads; no valid tensor size "
            f"among {tried} for {cards} cards left."
        )
    out["tensorParallelSize"] = chosen
    return out, [f"Tensor parallel size {requested} → {chosen}."] if chosen != requested else []


_FLAG_FIELDS: list[ConfigField] = [
    same_answer.field(EngineKind.vllm),
    ConfigField(
        key=vllm_container.KEY_SOURCE,
        label="Run vLLM from",
        description=(
            "Choose the vLLM Eugene installed, the official container image or your own "
            "vLLM.\n\n"
            "Installed by Eugene is the vLLM installed on this machine's Engines page "
            "(Linux), in its own Python environment. The container image is pulled on "
            "the Engines page and runs with Docker or Podman. The container gets the "
            "model's folder, read only, and a cache of its own; nothing else on this "
            "machine. Your own vLLM is the program in `vllmBinary`, or this runtime's "
            "`binary`."
        ),
        category="container",
        valueType=ConfigValueType.enum,
        enumValues=list(SOURCES),
        enumLabels=["Installed by Eugene", "Official container image", "My own vLLM"],
        unsetMeans=(
            "Your own vLLM when a vLLM program is set (`vllmBinary`, or this runtime's "
            "`binary`); otherwise the vLLM Eugene installed, when there is one; otherwise "
            "the container image when it is pulled on this machine; otherwise your own vLLM."
        ),
        requiresRestart=True,
    ),
    ConfigField(
        key=vllm_container.KEY_SHM,
        label="Shared memory (GiB)",
        description=(
            "Shared memory for the container (`--shm-size`).\n\n"
            "vLLM keeps buffers in `/dev/shm`, and Prompt cache in system memory needs "
            "room there too. Used only when vLLM runs from its container."
        ),
        category="container",
        valueType=ConfigValueType.number,
        minimum=1,
        maximum=1024,
        unsetMeans=f"{vllm_container.DEFAULT_SHM_GIB} GiB.",
        requiresRestart=True,
    ),
    ConfigField(
        key=speculation.REUSE_TEXT_KEY,
        label="Reuse repeated text",
        description=(
            "Propose tokens from text already in the conversation.\n\n"
            "This uses vLLM's ngram method without an extra model. It is used only "
            "when Draft with is Off: vLLM takes one method, so a chosen model wins. "
            "The running model shows how many proposed tokens it kept."
        ),
        category="speculation",
        valueType=ConfigValueType.boolean,
        default=True,
        unsetMeans="On when Draft with is Off and this vLLM build offers speculative decoding.",
        requiresRestart=True,
    ),
    ConfigField(
        key=speculation.DRAFT_WITH_KEY,
        label="Draft with",
        description=(
            "Choose what drafts tokens ahead for the model to check.\n\n"
            "Model's own prediction head uses its multi-token prediction (MTP) head. "
            "Companion file uses a draft model from the model's folder, with memory "
            "for its weights and cache. vLLM checks model support when it loads. "
            "The settings builder currently times drafting only on llama.cpp."
        ),
        category="speculation",
        valueType=ConfigValueType.enum,
        enumValues=list(speculation.DRAFT_WITH_CHOICES),
        enumLabels=["Off", "Model's own prediction head (MTP)", "Companion file"],
        unsetMeans="Off: no model drafts. Reuse repeated text is a separate setting.",
        requiresRestart=True,
    ),
    ConfigField(
        key=speculation.DRAFT_MODEL_KEY,
        label="Companion file",
        description=(
            "The companion draft model path in the same Library folder as the model. "
            "Used when Draft with is Companion file. vLLM must be able to load this path."
        ),
        category="speculation",
        valueType=ConfigValueType.string,
        requiresRestart=True,
    ),
    ConfigField(
        key=speculation.DRAFT_TOKENS_KEY,
        label="Tokens drafted per step",
        description=(
            "Tokens proposed before the model checks them. Used for the selected model "
            "or for repeated text. More helps only when most proposed tokens are kept."
        ),
        category="speculation",
        valueType=ConfigValueType.integer,
        minimum=1,
        maximum=16,
        unsetMeans="3, Eugene's default; vLLM requires a token count.",
        requiresRestart=True,
    ),
    ConfigField(
        key="maxModelLen",
        label="Max model length",
        description=(
            "The context window in tokens, prompt plus output; the Library "
            "computes every fit verdict against it.\n\n"
            "The equivalent of llama.cpp's context size. Leave it unset to take the "
            "model's own configured length. vLLM also accepts `auto`, through "
            "extraArgs (`--max-model-len auto`), to pick the largest length that fits "
            "in GPU memory. The value the engine resolved is read back onto the "
            "runtime."
        ),
        category="memory",
        valueType=ConfigValueType.integer,
        minimum=1,
        requiresRestart=True,
    ),
    ConfigField(
        key="gpuMemoryUtilization",
        label="GPU memory utilization",
        description=(
            "Fraction of each GPU vLLM preallocates for this instance, 0 to 1. "
            "The engine default is 0.92. vLLM reserves a *fraction of the card* "
            "rather than counting layers, so this is the flag that decides "
            "whether a second runtime fits on the same GPU: two instances on one "
            "card want roughly 0.45 each. No llama.cpp counterpart."
        ),
        category="memory",
        valueType=ConfigValueType.number,
        minimum=0.01,
        maximum=1.0,
        requiresRestart=True,
    ),
    ConfigField(
        key="kvCacheDtype",
        label="KV cache dtype",
        description=(
            "Storage type for the KV cache. `auto` matches the model dtype; "
            "`fp8` roughly halves KV memory at long context, which is the "
            "single biggest fit lever vLLM has. `fp8_e4m3` and `fp8_e5m2` name "
            "the two FP8 formats explicitly. Hardware-specific variants "
            "(`fp8_inc` on Gaudi, and others) go through extraArgs."
        ),
        category="memory",
        valueType=ConfigValueType.enum,
        enumValues=["auto", "float16", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"],
        requiresRestart=True,
    ),
    ConfigField(
        key="tensorParallelSize",
        label="Tensor parallel size",
        description=(
            "Shard one model across this many GPUs in a single process. This "
            "is one runtime, one model, N cards — it is *not* replication. Two "
            "replicas on two cards is two runtimes, each pinned with "
            "CUDA_VISIBLE_DEVICES in its environment, and the gateway balances "
            "across those; a tensor-parallel runtime reports as one backend "
            "because it is one."
        ),
        category="parallelism",
        valueType=ConfigValueType.integer,
        minimum=1,
        requiresRestart=True,
    ),
    ConfigField(
        key="pipelineParallelSize",
        label="Pipeline parallel size",
        description=(
            "Split the model's layers across this many GPUs in sequence. The "
            "other parallelism axis, for a model too large for tensor "
            "parallelism alone; the two multiply."
        ),
        category="parallelism",
        valueType=ConfigValueType.integer,
        minimum=1,
        requiresRestart=True,
    ),
    ConfigField(
        key="maxNumSeqs",
        label="Max concurrent sequences",
        description=(
            "How many sequences one scheduling step may hold; the gateway divides "
            "work by this capacity.\n\n"
            "This is vLLM's name for what llama.cpp calls parallel slots. Raising it "
            "raises throughput and KV cache pressure together."
        ),
        category="performance",
        valueType=ConfigValueType.integer,
        minimum=1,
        requiresRestart=True,
    ),
    ConfigField(
        key="maxNumBatchedTokens",
        label="Max batched tokens",
        description=(
            "Token budget per scheduling step across all sequences. The "
            "throughput-versus-latency knob operators reach for after the "
            "sequence count; larger favours prefill throughput at the cost of "
            "decode latency."
        ),
        category="performance",
        valueType=ConfigValueType.integer,
        minimum=1,
        requiresRestart=True,
    ),
    ConfigField(
        key="dtype",
        label="Compute dtype",
        description=(
            "Data type for weights and activations. `auto` is usually right "
            "(bf16 where the model was trained in it). `float16` is the standard "
            "workaround for a card without bf16 support; `float32` is for "
            "debugging a numerical problem, not for serving."
        ),
        category="performance",
        valueType=ConfigValueType.enum,
        enumValues=["auto", "half", "float16", "bfloat16", "float", "float32"],
        requiresRestart=True,
    ),
    ConfigField(
        key="enforceEager",
        label="Enforce eager mode",
        description=(
            "Skip CUDA graph capture and torch.compile. Costs steady-state "
            "throughput and buys a much shorter start — for a large model the "
            "compile and capture phases are most of the minutes a runtime sits "
            "at `loading`. The first thing to try when startup itself is the "
            "problem."
        ),
        category="performance",
        valueType=ConfigValueType.boolean,
        default=False,
        requiresRestart=True,
    ),
    ConfigField(
        key="quantization",
        label="Quantization method",
        description=(
            "The quantization method; normally left unset, so vLLM picks it from "
            "the model's config.\n\n"
            "vLLM reads `quantization_config` from the model's `config.json` (AWQ, "
            "GPTQ, FP8, compressed-tensors and the rest). Set it only for a checkpoint "
            "that does not declare its own, or to force an on-the-fly method such as "
            "`fp8`. The engine validates the name at spawn."
        ),
        category="model",
        valueType=ConfigValueType.string,
        requiresRestart=True,
    ),
    ConfigField(
        key="trustRemoteCode",
        label="Trust remote code",
        description=(
            "Lets code shipped in the model folder run with the engine's privileges.\n\n"
            "Allow the model directory's own Python modelling code to run. Required by "
            "a real share of HuggingFace architectures. Enable it only for a model you "
            "would run as a script."
        ),
        category="model",
        valueType=ConfigValueType.boolean,
        default=False,
        requiresRestart=True,
    ),
    ConfigField(
        key=prompt_cache.KV_OFFLOAD_KEY,
        label="Prompt cache in system memory",
        description=(
            "Keeps recent conversations in system memory, so their next turn is not read "
            "again.\n\n"
            "The size is in GiB; 0 or empty turns it off. It holds the KV cache that no "
            "longer fits on the card. vLLM sets the buffer aside when it starts (a file in "
            "`/dev/shm`) and refuses to "
            "start if it does not fit. Eugene counts the whole size against the memory a "
            "second model needs. It needs a vLLM that lists `--kv-offloading-size` (0.29 and "
            "0.30 do) and a CUDA-like or Intel XPU card; the running model shows whether it "
            "was passed."
        ),
        category="memory",
        valueType=ConfigValueType.number,
        minimum=0,
        unsetMeans="Not set: off, vLLM's own default. Nothing is kept in system memory.",
        requiresRestart=True,
    ),
    ConfigField(
        key="tokenizer",
        label="Tokenizer path",
        description=(
            "Path to a tokenizer when it does not live in the model directory. "
            "Defaults to the model's own."
        ),
        category="model",
        valueType=ConfigValueType.file_path,
        requiresRestart=True,
    ),
]


# Startup deaths worth explaining, newest-first in the order they were
# met on the first Linux run. Matched against a tail of the engine's own
# output, so each signature is a string upstream actually prints.
_EXIT_EXPLANATIONS: tuple[tuple[str, str], ...] = (
    (
        "Failed to find C compiler",
        "vLLM died because it found no C compiler. Triton compiles a small "
        "CPython extension the first time it runs, so vLLM needs one at run "
        "time. Install a C compiler with this machine's package manager, then "
        "set C compiler for vLLM (`vllmCCompiler`) on this machine's Engines "
        "page or in its Config: Eugene passes it as CC.",
    ),
    (
        "Python.h: No such file or directory",
        "vLLM died because the Python it runs on has no development headers "
        "(`Python.h`). Triton compiles a CPython extension at first use and "
        "needs them. The vLLM Eugene installs brings its own Python with "
        "headers; for your own vLLM, install the headers for the Python "
        "version it runs on.",
    ),
    (
        "Could not find nvcc",
        "vLLM died looking for a CUDA toolkit, which FlashInfer needs to "
        "JIT-compile its sampling kernels. Either install a toolkit, or "
        "set `VLLM_USE_FLASHINFER_SAMPLER=0` in the runtime's `env` for "
        "native sampling — the agent sets that automatically when no "
        "`nvcc` is visible, so seeing this means something overrode it.",
    ),
    (
        "UVA is not available",
        "vLLM died because pinned memory is unavailable. On WSL2 it is "
        "disabled by default and this version requires it: set "
        "`VLLM_WSL2_ENABLE_PIN_MEMORY=1` in the runtime's `env` — the "
        "agent sets it automatically on WSL2, so seeing this means either "
        "something overrode it or the WSL2 kernel is below upstream's "
        "4.19.121 floor, which `wsl --update` fixes.",
    ),
)


def _explain_container(tail: str) -> str | None:
    """What `docker run` (or `podman run`) said when it could not start the
    container (row 42), in its own words where we have no better ones."""
    from .. import container_runtime

    lowered = tail.lower()
    if "could not select device driver" in lowered:
        return (
            "Docker cannot give this container the GPU: the NVIDIA Container Toolkit is not "
            f"installed or not set up for Docker. Install it ({container_runtime.TOOLKIT_GUIDE}), "
            "restart Docker, then start this model again."
        )
    if (
        "unable to find image" in lowered
        or "no such image" in lowered
        or "image not known" in lowered
    ):
        return (
            "The vLLM container image is not on this machine. Pull it on this machine's "
            "Engines page (vLLM, Install container), then start this model again."
        )
    if "is already in use by container" in lowered:
        return (
            "A container from an earlier start of this model is still there. Start the model "
            "again: Eugene removes it first."
        )
    if "permission denied" in lowered and "docker" in lowered and "sock" in lowered:
        return (
            "Eugene's account may not use Docker, so vLLM cannot run from its container "
            "here. " + container_runtime.group_note()
        )
    if "cannot connect to the docker daemon" in lowered or "error during connect" in lowered:
        return "Docker is not running. Start Docker, then start this model again."
    daemon = _DAEMON_ERROR_RE.search(tail)
    if daemon:
        return f"Docker could not start the container: {daemon.group(1).strip()}"
    return None


_DAEMON_ERROR_RE = re.compile(r"Error response from daemon: (.+)")


# vLLM 0.30.0's own words when the offload buffer does not fit in `/dev/shm`
# (`vllm/distributed/device_communicators/shm_broadcast.py`, `check_shm_free_space`).
_SHM_SPACE_RE = re.compile(r"Insufficient space in /dev/shm: (\d+) MiB required, (\d+) MiB free")

_HELP_TIMEOUT_SECONDS = 60.0
_LONG_FLAG_RE = re.compile(r"--[a-z0-9][a-z0-9-]*")

# `vllm serve --help=all` imports PyTorch: seconds, not milliseconds. Read once per
# binary (path, mtime, size) and only from `build_argv`, which runs off the event loop.
_help_flags_cache: dict[tuple[str, float, int], frozenset[str]] = {}


def _supported_long_flags(binary: Path) -> frozenset[str] | None:
    """Every `--long-flag` this build's `vllm serve --help=all` lists, or None when it
    could not be asked (which is not "it lists nothing")."""
    try:
        stat = binary.stat()
        key = (str(binary), stat.st_mtime, stat.st_size)
    except OSError:
        return None
    cached = _help_flags_cache.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [str(binary), "serve", "--help=all"],
            capture_output=True,
            env=child_environment(),
            text=True,
            timeout=_HELP_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("help probe for %s failed: %s", binary, e)
        return None
    found = frozenset(_LONG_FLAG_RE.findall((proc.stdout or "") + (proc.stderr or "")))
    if not found:
        return None
    _help_flags_cache[key] = found
    return found


#: Row 42: the same help, read once per image from a container that has no
#: network and no mounts.
_container_help_cache: dict[tuple[str, str], frozenset[str]] = {}
_CONTAINER_HELP_TIMEOUT_SECONDS = 180.0


def container_long_flags(
    cli: str, image: str, *, agent: str | None = None
) -> frozenset[str] | None:
    """Every `--long-flag` the image's `vllm serve --help=all` lists, or None
    when it could not be asked. Its container carries this agent's label, so
    one left behind is removed at the next start, and no new privileges."""
    key = (cli, image)
    cached = _container_help_cache.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [
                cli,
                "run",
                "--rm",
                *(["--label", f"eugene-plexus.agent={agent}"] if agent else []),
                "--label",
                "eugene-plexus.probe=help",
                "--security-opt",
                "no-new-privileges",
                "--pull",
                "never",
                "--network",
                "none",
                "--entrypoint",
                "vllm",
                image,
                "serve",
                "--help=all",
            ],
            capture_output=True,
            env=child_environment(),
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_CONTAINER_HELP_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("help probe in %s failed: %s", image, e)
        return None
    found = frozenset(_LONG_FLAG_RE.findall((proc.stdout or "") + (proc.stderr or "")))
    if not found or proc.returncode != 0:
        return None
    _container_help_cache[key] = found
    return found


def _is_wsl() -> bool:
    """True on a WSL kernel.

    Read from `/proc/version` rather than inferred from the environment:
    `WSL_DISTRO_NAME` is set for interactive shells and an agent started
    by a service manager may not have it, while the kernel string is
    always there. Absent or unreadable means not WSL, which is the safe
    answer — the default this gates is inert off WSL anyway.
    """
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8").lower()
    except OSError:
        return False


def _cuda_toolkit_present() -> bool:
    """True when something in this host looks like a CUDA toolkit with
    `nvcc` in it.

    Mirrors FlashInfer's own `get_cuda_path`: the `CUDA_HOME` /
    `CUDA_PATH` environment variables first, then `/usr/local/cuda`, and
    additionally `nvcc` on PATH, which FlashInfer finds via `which` too.
    Deliberately generous — a false *positive* here leaves FlashInfer
    enabled and lets upstream produce its own error, while a false
    negative silently downgrades sampling on a host that did not need it.
    """
    for var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(var)
        if root and (Path(root) / "bin" / "nvcc").exists():
            return True
    if (Path("/usr/local/cuda") / "bin" / "nvcc").exists():
        return True
    return shutil.which("nvcc") is not None


__all__ = [
    "STARTUP_BUDGET_SECONDS",
    "VllmAdapter",
    "_cuda_toolkit_present",
    "_is_wsl",
    "accelerator_from_torch_version",
    "inspect_python_environment",
    "interpreter_from_shebang",
    "manual_install_for",
]


#: The ranks vLLM's `LoRAConfig` accepts for `--max-lora-rank` (row 61).
_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)


def lora_argv(spec: RuntimeSpec) -> list[str]:
    """`--enable-lora`, one `--lora-modules <name>=<path>` per adapter,
    `--max-loras` the count, and `--max-lora-rank` the smallest rank vLLM
    takes that holds the largest given (row 61). Nothing without adapters."""
    if not spec.adapters:
        return []
    argv = ["--enable-lora"]
    for entry in spec.adapters:
        argv += ["--lora-modules", f"{entry.name}={entry.path}"]
    argv += ["--max-loras", str(len(spec.adapters))]
    ranks = [entry.rank for entry in spec.adapters if entry.rank]
    if ranks:
        largest = max(ranks)
        rank = next((r for r in _LORA_RANKS if r >= largest), largest)
        argv += ["--max-lora-rank", str(rank)]
    return argv
