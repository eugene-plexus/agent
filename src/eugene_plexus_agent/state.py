"""File-backed state for the agent: UI prefs + topology, one YAML file.

Owns the persistent contents of `agent.yaml`. Two facades read through
this — `ConfigStore` (the standard config trio for UI prefs +
firstRunComplete) and `TopologyStore` (the components list under
`/v1/components`). Both share one lock and one on-disk file so concurrent
PATCH operations from different routes can't corrupt each other.

The on-disk shape (`stateVersion` is the format this release writes on every write;
a file without it is read as it is, since a v0.2 file that was never rewritten may
lack it. What v0.1 wrote and v0.3.0 converted is no longer converted: a checkbox
flash attention in a saved runtime is refused when the runtime starts, naming v0.1):

    stateVersion: 2
    firstRunComplete: false
    components:
      - name: gateway
        kind: gateway
        url: http://127.0.0.1:8080
        spawn:
          configFile: ~/.eugene-plexus/gateway/config.yaml
        safeMode: false
      - name: qwen3-30b
        kind: inference-driver
        url: http://127.0.0.1:8081
        spawn:
          configFile: ~/.eugene-plexus/drivers/qwen3-30b.yaml
        safeMode: false
      - ...

Config fields are flat keys (`firstRunComplete`, `securityMode`, ...) because
the ConfigField machinery is flat; `category` is the UI's grouping hint.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from . import disk_prompt_cache, model_copies, model_paths, ports, share_credentials
from ._generated.common_models import (
    ConfigDocument,
    ConfigField,
    ConfigFieldError,
    ConfigSchema,
    ConfigUpdateRequest,
    ConfigUpdateResult,
    ConfigValueType,
)
from ._generated.models import (
    Component,
    ComponentEntry,
    ComponentKind,
    ComponentStatus,
    RuntimeSpec,
)
from ._private_files import write_private
from .trust import DEFAULT_MAX_AGE_HOURS, MAX_AGE_HOURS_KEY, MOST_MAX_AGE_HOURS

#: Written to `agent.yaml` by every write: the format this release writes.
#: 3 (row 5): the `auth` block may hold `kekSalt` and `wrappedMasterKey`
#: after a passphrase change, and the master key then comes from those.
STATE_VERSION = 3

# Port range the agent assigns engine runtimes from when the operator
# doesn't pick one. Above the component ports (8079-8083) and clear of the
# usual ephemeral range, so an assigned port doesn't collide with an
# outbound socket the OS handed out.
_RUNTIME_PORT_BASE = 8090
_RUNTIME_PORT_SPAN = 100

log = logging.getLogger(__name__)

#: Where a config file that would not load is kept, so coming up on
#: defaults is never the same thing as losing the operator's topology.
#: One fixed name rather than a timestamped series: the next degraded
#: boot has the same file to preserve, and a directory that fills with
#: `agent.yaml.broken-17897...` is litter nobody reads.
UNREADABLE_SUFFIX = ".unreadable"

#: Signs, in the RAW TEXT of a file that would not parse, that this
#: install held a passphrase. The structured read is the thing that
#: failed, so this is deliberately a text scan.
#:
#: **`firstRunComplete` is deliberately NOT one of these.** It is also
#: the flag that means *skip onboarding*: every multi-host acceptance
#: script since M0 pre-writes it and then sets a passphrase, and an
#: enrolled node carries it with no passphrase of its own by design. Only
#: the auth keys themselves are evidence that a master salt existed, and
#: this predicate exists to refuse minting a second one.
#:
#: Truncation is why the scan finds them: `yaml.safe_dump` sorts keys, so
#: `auth` is written first and a half-finished file keeps it and loses
#: the tail — which is exactly the shape the old non-atomic write left
#: behind.
#: `setupHereOnly` in a file that will not load (agent#22): kept, so a damaged
#: file does not open the first-run wizard to the network.
_SETUP_HERE_MARKER = re.compile(r"^\s+setupHereOnly\s*:", re.MULTILINE)

_AUTH_MARKERS = (
    re.compile(r"^\s+masterSalt\s*:", re.MULTILINE),
    re.compile(r"^\s+passphraseHash\s*:", re.MULTILINE),
)

CONFIG_FIELDS: list[ConfigField] = [
    ConfigField(
        key="reportOllama",
        label="Report this machine's Ollama models",
        description=(
            "List this machine's Ollama models in the Library. "
            "No file is sent until you choose Keep in the Library."
        ),
        category="modelStorage",
        valueType=ConfigValueType.boolean,
        default=True,
    ),
    ConfigField(
        key="firstRunComplete",
        label="First-run setup complete",
        description=(
            "Set to true by the first-run wizard's final Start step. "
            "While false the UI routes operators to /setup; flipping it "
            "back to false re-enters the wizard on the next reload. "
            "Safe to leave alone unless you want to re-do setup."
        ),
        category="setup",
        valueType=ConfigValueType.boolean,
        default=False,
    ),
    ConfigField(
        key="securityMode",
        label="Security mode",
        description=(
            "How this agent keeps its master encryption key between restarts.\n\n"
            "- **Prompt on startup**: every restart asks for the passphrase.\n"
            "- **OS keyring**: unlocks from your Credential Manager, Keychain or "
            "Secret Service. More convenient, a weaker boundary.\n"
            "- **Passphrase file**: for an agent running under its own account, "
            "which has no keyring. The passphrase is kept in a file only that "
            "account can read (`EUGENE_PLEXUS_AGENT_PASSPHRASE_FILE`, which the "
            "Linux system install sets), written when you set it or sign in.\n\n"
            "A change applies at the next start."
        ),
        category="security",
        valueType=ConfigValueType.enum,
        default="prompt_on_startup",
        enumValues=["prompt_on_startup", "os_keyring", "passphrase_file"],
        enumLabels=["Prompt on startup", "OS keyring auto-unlock", "Passphrase file auto-unlock"],
        # Not `requiresRestart` (2026-09-30, Troy): nothing in the running
        # process changes -- the keyring entry is written or deleted at
        # PATCH time (`routes/config.py`), and the mode is read at the next
        # start. The flag put "restart required" on a field no restart was
        # for.
    ),
    ConfigField(
        # Row 46: a limit on frozen trust. Read at every request, so a
        # change applies at once (`dependencies.refuse_when_frozen`).
        key=MAX_AGE_HOURS_KEY,
        label="Refuse other machines' changes after the root is silent for (hours)",
        description=(
            "After this long without word from the control root, this machine refuses "
            "changes that other machines send.\n\n"
            "Starting, stopping and adding runtimes, and other changes another machine "
            "sends, are refused. Answers and console sign-ins are not affected. A machine "
            "cut off from the root still trusts machines removed since then; this limits "
            "how long. 0: no limit."
        ),
        category="security",
        valueType=ConfigValueType.integer,
        default=DEFAULT_MAX_AGE_HOURS,
        minimum=0,
        maximum=MOST_MAX_AGE_HOURS,
    ),
    ConfigField(
        key="engineBinaryRoots",
        label="Trusted engine directories",
        description=(
            "Allow runtime binaries in these directories, in addition to managed builds, "
            "the engine found on PATH, and vllmBinary. Symlinks must resolve inside a trusted "
            "directory. Changes apply on the next launch."
        ),
        category="engines",
        valueType=ConfigValueType.path_list,
        default=[],
    ),
    ConfigField(
        key="allowUnrestrictedEngineLaunch",
        label="Allow unrestricted engine launch",
        description=(
            "Lets a runtime use any binary and raw extra arguments, which can run code "
            "as the agent's OS user.\n\n"
            "Expert override: allow arbitrary runtime binary paths and raw extraArgs. "
            "Plexus credentials are still removed from the child environment. Changes "
            "apply on the next launch."
        ),
        category="engines",
        valueType=ConfigValueType.boolean,
        default=False,
    ),
    ConfigField(
        key="vllmBinary",
        label="vLLM binary",
        description=(
            "Path to the `vllm` console script, for every vLLM runtime on this "
            "machine.\n\n"
            "Use the script inside the virtual environment where you installed vLLM, "
            "for example `/home/you/vllm/.venv/bin/vllm`, not a Python interpreter or "
            "a venv folder; nothing needs activating. Without it, vLLM is found only "
            "on PATH or through a `binary` set on each runtime, which wins over this. "
            "Applies at the next spawn."
        ),
        category="engines",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        # Row 42: read at each pull and shown on the Engines page.
        key="vllmContainerImage",
        label="vLLM container image",
        description=(
            "The container image vLLM runs from on this machine, named by digest.\n\n"
            "Expert override. Leave it empty for the image this release pins for this "
            "machine's GPUs. Name another image by digest "
            "(`name@sha256:<64 hex digits>`), never by a tag that can move; it is pulled "
            "on the Engines page and runs from the next start."
        ),
        category="engines",
        valueType=ConfigValueType.string,
        unsetMeans="The image this release pins for this machine's GPUs.",
    ),
    ConfigField(
        # Row 73, call 73-C1 (Troy, 2026-12-11): a program of the person's,
        # which Eugene installs none of. Read at each vLLM start.
        key="vllmCCompiler",
        label="C compiler for vLLM",
        description=(
            "The C compiler vLLM uses on this machine, as a full path.\n\n"
            "vLLM compiles small parts of itself the first time it runs, so it needs a C "
            "compiler. Install one with this machine's package manager, then name it here. "
            "Eugene passes it to each vLLM it starts as `CC`. Installing vLLM on the Engines "
            "page fills this in from `cc`, `gcc` or `clang` on the agent's PATH when it is "
            "empty."
        ),
        category="engines",
        valueType=ConfigValueType.file_path,
        unsetMeans=(
            "No compiler is passed: vLLM looks for one itself. Installing vLLM fills this in."
        ),
    ),
    ConfigField(
        # Row 73: the expert's package index for the vLLM Eugene installs.
        key="vllmPackageIndex",
        label="vLLM package index",
        description=(
            "A Python package index to install vLLM from on this machine, such as a "
            "company mirror.\n\n"
            "Expert override. Eugene asks this index first and PyPI after it, and installs "
            "whatever vLLM this index offers for the version asked, on any graphics card; "
            "nothing about it is checked by Eugene. Leave it empty for PyPI (NVIDIA) or "
            "AMD's own index."
        ),
        category="engines",
        valueType=ConfigValueType.string,
        unsetMeans="PyPI for NVIDIA cards, AMD's index for AMD cards.",
    ),
    ConfigField(
        # Row 73: retention of the vLLM Eugene installs (10 to 15 GB a copy).
        key="vllmKeepPrevious",
        label="Keep the previous vLLM",
        description=(
            "After an update, keep the vLLM version used before it.\n\n"
            "A model can then go back to it without a download. Each vLLM Eugene "
            "installs takes 10 to 15 GB. Off, only the version in use is kept once an "
            "update moves to a new one. A new install always removes the "
            "previous version first."
        ),
        category="engines",
        valueType=ConfigValueType.boolean,
        default=True,
    ),
    ConfigField(
        key="uvBinary",
        label="uv binary",
        description=(
            "The `uv` this agent builds apps' Python environments with. Leave empty to use "
            "the copy the Eugene Plexus installer put beside this install, or `uv` on PATH. "
            "Set it only on a developer install that has neither."
        ),
        category="apps",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        key="allowCustomApps",
        label="Allow apps not in the catalogue",
        description=(
            "Expert override: apps from any archive or folder run their own code as the "
            "agent's OS user.\n\n"
            "Add an app from an archive URL or a folder, not only the apps this release "
            "ships. A custom app holds the client key minted for it. Hub credentials "
            "are still removed from its environment."
        ),
        category="apps",
        valueType=ConfigValueType.boolean,
        default=False,
    ),
    ConfigField(
        key="mlxBinary",
        label="MLX binary",
        description=(
            "Path to the `mlx_lm.server` console script, for every MLX runtime on "
            "this machine.\n\n"
            "Use the script inside the virtual environment where you installed mlx-lm, "
            "for example `/Users/you/eugene-mlx/bin/mlx_lm.server`, not a Python "
            "interpreter or a venv folder. Apple silicon only. Without it, mlx-lm is "
            "found only on PATH or through a `binary` set on each runtime, which wins "
            "over this. Applies at the next spawn."
        ),
        category="engines",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        key="strataServer",
        label="Strata server (experimental)",
        description=(
            "Optional path to serve/server.py in your own Strata installation. "
            "It needs an isolated .venv and engine/strata.exe alongside it. "
            "Leave empty to use Eugene's managed build. Borrowed installations "
            "are never removed by Uninstall engine."
        ),
        category="engines",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        key="kevPython",
        label="Kev interpreter",
        description=(
            "Path to the Python interpreter in the Kev checkout's own virtual "
            "environment, for every Kev runtime on this machine.\n\n"
            "For example `/home/you/eugene-kev/.venv/bin/python`. Kev runs as `python "
            "-m kev.serve`, so the interpreter must be able to import it; `uv sync "
            "--extra serve` in the checkout does that. A bare `python` on PATH is "
            "never used: without this, or a `binary` on the runtime, Kev reads as not "
            "installed. Applies at the next spawn."
        ),
        category="engines",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        key="advertiseUrl",
        label="Advertise address",
        description=(
            "The address other machines use to reach this agent, for example "
            "`http://100.64.0.7:8079` on a tailnet.\n\n"
            "Include the port the outside uses, which in a container is often not the "
            "port the agent binds. Leave it empty on a single machine; enrollment then "
            "derives it from the interface used to reach the control root. A "
            "non-loopback address makes the components this agent starts listen on all "
            "interfaces; engines stay local. A change is announced to the control root "
            "at once. Components already running keep the old address until they restart."
        ),
        category="node",
        valueType=ConfigValueType.url,
    ),
    ConfigField(
        key="machineUrl",
        label="Machine port address",
        description=(
            "The address other machines use to reach this one over TLS, for example "
            "`https://192.168.1.20:8083`.\n\n"
            "Leave it empty: it is the advertise address's host on port 8083, shifted "
            "by the same amount as the advertise address's port when a container "
            "publishes its ports on others (8279 and 8283 for 8079 and 8083). Set it "
            "only when another machine reaches port 8083 here through something "
            "else. It is announced to the control root, under this machine's "
            "signature, when it changes."
        ),
        category="node",
        valueType=ConfigValueType.url,
    ),
    ConfigField(
        key="machineKeyChangeDays",
        label="Change this machine's key every (days)",
        description=(
            "This machine makes a new machine key by itself when its key is older than "
            "this. The other machines take the new key first, so nothing stops.\n\n"
            "0 changes it only when you ask (Machines, Change this machine's key now). "
            "A change you stop starts again a day later while the key is older than this."
        ),
        category="node",
        valueType=ConfigValueType.integer,
        default=365,
        minimum=0,
        maximum=3650,
    ),
    ConfigField(
        key="clientCertificateFile",
        label="Your own certificate",
        description=(
            "A certificate for your own domain, PEM, that the console, the gateway and "
            "apps present instead of the install's own.\n\n"
            "Set it with your own key below, for example the files certbot, acme.sh or a "
            "reverse proxy keeps renewed: a new file is taken within a minute, with no "
            "restart. Devices then need no trust step, but must open Eugene by the names "
            "the certificate holds. Leave it empty to use the install's certificate "
            "authority."
        ),
        category="node",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        key="clientKeyFile",
        label="Your certificate's key",
        description=(
            "The private key of your own certificate, PEM. Readable by the account Eugene "
            "runs as; never sent anywhere."
        ),
        category="node",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        key="allowedHosts",
        label="Allowed host names",
        description=(
            "Extra names a browser may use to reach Eugene; `*` allows every name and "
            "switches off DNS-rebinding protection.\n\n"
            "Leave it empty unless you reach Eugene through a reverse proxy or "
            "your own domain; then add that name, for example `llm.example.com`. "
            "Already allowed: any IP address, `localhost`, a plain machine name "
            "such as `tower`, names ending `.local`, `.lan`, `.home.arpa`, "
            "`.internal` or `.ts.net`, this computer's own name and the advertise "
            "address's host. Separate names with commas.\n\n"
            "Other names are refused to stop DNS rebinding, where a web page points "
            "its own name at this machine. `*` allows any name and turns that "
            "protection off."
        ),
        category="node",
        valueType=ConfigValueType.string,
        default="",
    ),
    ConfigField(
        key="pathMappings",
        label="Library folder overrides",
        description=(
            "Overrides where this machine mounts a Library folder, when it differs "
            "from the mounts the folder itself lists.\n\n"
            "Leave it empty unless this machine is the odd one out: a Library folder "
            "carries one mount for Linux and macOS and one for Windows, and this "
            "machine uses the one for its kind. Add a row from the folder as the "
            "Library spells it (`/models`) to where this machine mounted it "
            "(`Z:\\models`); the rest of the path carries over, and the most specific "
            "rule wins. Test checks a rule against the Library's files before you "
            "save. Applies at the next launch."
        ),
        category="storage",
        valueType=ConfigValueType.path_mappings,
        default=[],
    ),
    ConfigField(
        key="shareCredentials",
        label="Logins for file servers",
        description=(
            "The login this machine uses for a server that holds a Library folder "
            "and asks for one.\n\n"
            "One row per server, such as `192.168.16.252`, not a whole path; it covers "
            "every folder on that server, because Windows allows one login per server. "
            "Leave it empty if models open fine today. You will need a row once Eugene "
            "starts at boot, before anyone signs in: a password saved in File Explorer "
            "is not available then. Test tries the login before you save."
        ),
        category="storage",
        valueType=ConfigValueType.share_credentials,
        default=[],
    ),
    ConfigField(
        key="modelCopyEnabled",
        label="Keep a local copy of the models this machine runs",
        description=(
            "Copies each model this machine runs onto its own disk, and opens the "
            "copy from then on.\n\n"
            "Reading a 25 GB model over a gigabit share takes about four minutes every "
            "start; from a local SSD, seconds. The copy is made at the model's first "
            "start. Only models this machine's runtimes use are copied, and deleting a "
            "runtime deletes its copy. The source folder is never written to."
        ),
        category="modelStorage",
        valueType=ConfigValueType.boolean,
        default=False,
    ),
    ConfigField(
        key="modelCopyDir",
        label="Where to keep them",
        description=(
            "The folder on this machine's own disk where model copies go; pick the "
            "fastest drive with room to spare.\n\n"
            "Copies keep the model's name and folder structure, so they stay readable "
            "without Eugene. Eugene deletes only the copies it made here and leaves "
            "every other file alone. The folder cannot be in or above a Library folder. "
            # Remove this sentence when specs#136 lands: the uninstaller's purge
            # option still deletes the whole copy folder.
            + model_copies.UNINSTALL_PURGE_WARNING
        ),
        category="modelStorage",
        valueType=ConfigValueType.file_path,
    ),
    ConfigField(
        key="modelCopyMinFreeGb",
        label="Always leave at least this much free (GB)",
        description=(
            "The free space, in GB, to keep on the copy drive; a copy that would "
            "leave less is skipped.\n\n"
            "The model is then read over the network as usual, so this never stops a "
            "model starting. If free space falls below it for any other reason, the "
            "oldest copies are deleted until it is back."
        ),
        category="modelStorage",
        valueType=ConfigValueType.integer,
        default=model_copies.DEFAULT_MIN_FREE_GB,
    ),
    # Row 15 (DI2, call DI-C4): on for llama.cpp, kept 3 days, a 20 GiB cap that is a setting.
    ConfigField(
        key=disk_prompt_cache.ENABLED_KEY,
        label="Keep the prompt cache on disk across restarts",
        description=(
            "Saves what a llama.cpp model holds of each chat when Eugene stops it, and reads "
            "it back when it starts.\n\n"
            "The next turn then does not reread the whole chat. The files are copies of the "
            "chats, in this machine's private Eugene folder, and are never shown as text. A "
            "crash saves nothing. Turning this off deletes them."
        ),
        category=disk_prompt_cache.CATEGORY,
        valueType=ConfigValueType.boolean,
        default=disk_prompt_cache.DEFAULT_ENABLED,
    ),
    ConfigField(
        key=disk_prompt_cache.DAYS_KEY,
        label="Delete a saved conversation after (days)",
        description=(
            "Counted from when it was saved. A conversation that goes on is saved again at "
            "the next stop; one that was only read back is not."
        ),
        category=disk_prompt_cache.CATEGORY,
        valueType=ConfigValueType.integer,
        default=disk_prompt_cache.DEFAULT_DAYS,
        minimum=1,
        maximum=365,
    ),
    ConfigField(
        key=disk_prompt_cache.CAP_KEY,
        label="Use at most (GiB)",
        description=(
            "Above this size, the saved conversations used least recently are deleted first."
        ),
        category=disk_prompt_cache.CATEGORY,
        valueType=ConfigValueType.integer,
        default=disk_prompt_cache.DEFAULT_CAP_GIB,
        minimum=1,
        maximum=100000,
    ),
    ConfigField(
        key=disk_prompt_cache.MIN_FREE_KEY,
        label="Always leave at least this much free (GB)",
        description=(
            "A save that would leave less free space on this disk is skipped, and the model "
            "says why.\n\n"
            "The files are kept beside this machine's own settings, so a full disk would stop "
            "Eugene saving them."
        ),
        category=disk_prompt_cache.CATEGORY,
        valueType=ConfigValueType.integer,
        default=disk_prompt_cache.DEFAULT_MIN_FREE_GB,
        minimum=0,
        maximum=100000,
    ),
]
CONFIG_FIELDS += [
    ConfigField(
        key="updateChecks",
        label="Check for updates",
        description=(
            "Checks for a newer version of Eugene a minute after it starts and "
            "every six hours.\n\n"
            "Nothing is installed until you press Update. Off, this machine asks "
            "GitHub only when you press Check now."
        ),
        category="updates",
        valueType=ConfigValueType.boolean,
        default=True,
    ),
    ConfigField(
        key="updateChannel",
        label="Update channel",
        description=(
            "Where updates come from. Releases is the newest published release. Edge is "
            "the newest version that has passed every check, the same one the edge "
            "container image is built from. Only a newer version is ever offered: a "
            "machine that already runs something newer than its channel's newest is told "
            "so, and nothing is installed."
        ),
        category="updates",
        valueType=ConfigValueType.enum,
        # The effective default is filled in per install by `as_config_schema`:
        # `releases`, or what the environment names. Deliberately None here, so
        # `_config_defaults` never writes it into `agent.yaml` -- an unsaved
        # channel must stay unsaved, or a container's default would be pinned
        # into the file it outlives.
        enumValues=["edge", "releases"],
        enumLabels=["Edge", "Releases"],
    ),
]

CONFIG_FIELDS += [
    ConfigField(
        key="hostHistoryEnabled",
        label="Record this machine's hardware",
        description=(
            "Keeps a history of this machine's hardware for the Hosts page.\n\n"
            "GPU memory, utilization, temperature and power; CPU, RAM and swap; free "
            "space where models and engines live. History only helps when it was already "
            "recording before something went wrong. Off, nothing new is recorded and "
            "nothing recorded is deleted."
        ),
        category="hostHistory",
        valueType=ConfigValueType.boolean,
        default=True,
    ),
    ConfigField(
        key="hostHistorySampleSeconds",
        label="Read the hardware every (seconds)",
        description=(
            "How often a reading is taken. Each one costs about 2 ms of CPU on a machine "
            "with one NVIDIA card."
        ),
        category="hostHistory",
        valueType=ConfigValueType.integer,
        default=10,
        minimum=2,
        maximum=3600,
    ),
    ConfigField(
        key="hostHistoryRawHours",
        label="Keep every reading for (hours)",
        description="Every single reading, for the 1-hour view.",
        category="hostHistory",
        valueType=ConfigValueType.integer,
        default=6,
        minimum=1,
        maximum=720,
    ),
    ConfigField(
        key="hostHistoryMinuteDays",
        label="Keep minute averages for (days)",
        description="The lowest, average and highest of each minute, for views up to a week.",
        category="hostHistory",
        valueType=ConfigValueType.integer,
        default=7,
        minimum=1,
        maximum=365,
    ),
    ConfigField(
        key="hostHistoryHourDays",
        label="Keep hour averages for (days)",
        description="The lowest, average and highest of each hour, for the 30-day view.",
        category="hostHistory",
        valueType=ConfigValueType.integer,
        default=90,
        minimum=1,
        maximum=3650,
    ),
]

#: The update channel's default comes from here when it is set and valid,
#: the way the library's roots do: shown in the UI, never written to the
#: file. The `:edge` container image sets `edge`.
DEFAULT_UPDATE_CHANNEL_VARIABLE = "EUGENE_PLEXUS_AGENT_DEFAULT_UPDATE_CHANNEL"
UPDATE_CHANNELS = ("edge", "releases")


def default_update_channel() -> str:
    """`releases`, or the channel this install's environment names."""
    raw = os.environ.get(DEFAULT_UPDATE_CHANNEL_VARIABLE, "").strip().lower()
    return raw if raw in UPDATE_CHANNELS else "releases"


def _update_channel_default_source() -> str | None:
    raw = os.environ.get(DEFAULT_UPDATE_CHANNEL_VARIABLE, "").strip().lower()
    if raw not in UPDATE_CHANNELS:
        return None
    image = os.environ.get("EUGENE_PLEXUS_CONTAINER_IMAGE", "").strip()
    where = f"this container image ({image})" if image else "this machine's environment"
    return f"Set by {where}, through {DEFAULT_UPDATE_CHANNEL_VARIABLE}."


CATEGORY_LABELS: dict[str, str] = {
    "setup": "Setup",
    "updates": "Updates",
    "security": "Security",
    "engines": "Engines",
    "node": "Node",
    "storage": "Library",
    "modelStorage": "Model storage",
    "promptCache": "Prompt cache on disk",
    "apps": "Apps",
    "hostHistory": "Host history",
}

_CONFIG_FIELDS_BY_KEY: dict[str, ConfigField] = {f.key: f for f in CONFIG_FIELDS}

#: Settings that no longer exist, and why. A PATCH of one is refused with this
#: message and not "unknown field"; a file that still holds one loads, and the
#: next write leaves it out (`load` reads only the fields that exist).
RETIRED: dict[str, str] = {
    key: "retired: nothing read it; the console's look is set in the console"
    for key in ("uiTheme", "uiFontSize")
}


def _config_defaults() -> dict[str, Any]:
    return {f.key: f.default for f in CONFIG_FIELDS if f.default is not None}


def _held_elsewhere(port: int) -> bool:
    """Something outside this install's records holds `port` on this machine now.

    A seam as well as a probe: tests pin it, because whether 8090 is free
    depends on the machine the suite happens to run on.
    """
    return not ports.is_free(port)


class AgentState:
    """Threadsafe owner of `agent.yaml`. Single lock, single file write.

    Holds three things:
      * The flat config dict exposed via `/v1/config` (`firstRunComplete`,
        `securityMode`, UI prefs).
      * The component topology under `/v1/components`.
      * (v0.2) An `auth` block (`passphraseHash`, `masterSalt`) which is
        persisted but NOT exposed via the config endpoints — it's
        internal trust-root state read by the login endpoint only.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._config: dict[str, Any] = _config_defaults()
        self._components: dict[str, ComponentEntry] = {}
        # Engine runtimes, persisted under `runtimes:`. Kept separate from
        # `components` because a third-party binary shares none of a
        # component's declarative shape — see the agent spec's
        # components-vs-runtimes table.
        self._runtimes: dict[str, RuntimeSpec] = {}
        # Runtimes a person stopped, persisted under `stoppedRuntimes:` so
        # the stop outlives the agent (agent#11). Not part of a declaration:
        # `autoStart` is what the person asked for at boot, and this is what
        # they did since.
        self._stopped: set[str] = set()
        # Row 35: the models on this machine are paused, persisted under
        # `pausedModels:` as `{since, by, runtimes}` so a pause outlives a
        # reboot. None when they are not. `runtimes` is what Resume starts.
        self._paused: dict[str, Any] | None = None
        # Row 4: the standby copy this agent runs was promoted and is the
        # install's root (`standby.promoted`). Persisted under
        # `standbyPromoted:` beside the components it is about.
        self._standby_promoted = False
        # v0.2 auth block. Persisted to disk under `auth:` in agent.yaml.
        # passphraseHash: Argon2id-PHC string (verifiable, not reversible)
        # masterSalt:     base64-encoded 16-byte salt used to derive the
        #                 master key from the passphrase via Argon2id raw.
        # Row 5, after a passphrase change:
        # kekSalt:          the salt of the key that wraps the master key
        # wrappedMasterKey: the master key, sealed under that key
        self._auth: dict[str, Any] = {}
        # Why this agent is running on defaults, when it is (R1.5,
        # review §6.1 #6). None on the ordinary path.
        self._degraded_reason: str | None = None
        # Whether the file we could not read carried auth keys. Decides
        # whether first-run setup is offered or refused.
        self._lost_passphrase = False
        self._lost_setup_here = False

    @property
    def path(self) -> Path:
        """Where this state lives. Companion driver configs are written
        beside it, under `drivers/`."""
        return self._path

    # ----- lifecycle --------------------------------------------------

    def load(self) -> None:
        with self._lock:
            if self._path.exists():
                raw = yaml.safe_load(self._path.read_bytes().decode("utf-8")) or {}
                if not isinstance(raw, dict):
                    raise ValueError(f"{self._path} must be a YAML mapping at the root")
                merged = _config_defaults()
                for k, v in raw.items():
                    field = _CONFIG_FIELDS_BY_KEY.get(k)
                    if field is None:
                        continue
                    # A `null` in the file for a field with a default is the
                    # default, as a PATCH of null is: otherwise GET reports
                    # null while every reader falls back to the default.
                    merged[k] = field.default if v is None and field.default is not None else v
                self._config = merged
                comps_raw = raw.get("components") or []
                self._components = {}
                for entry in comps_raw:
                    parsed = ComponentEntry.model_validate(entry)
                    self._components[parsed.name] = parsed
                runtimes_raw = raw.get("runtimes") or []
                self._runtimes = {}
                for entry in runtimes_raw:
                    spec = RuntimeSpec.model_validate(entry)
                    self._runtimes[spec.name] = spec
                self._stopped = {
                    name
                    for name in raw.get("stoppedRuntimes") or []
                    if isinstance(name, str) and name in self._runtimes
                }
                self._paused = _pause_from_file(raw.get("pausedModels"), self._runtimes)
                self._auth = dict(raw.get("auth") or {})
                self._standby_promoted = raw.get("standbyPromoted") is True
                self._drop_invalid_update_channel_locked()
                self._drop_invalid_trust_limit_locked()
            else:
                self._config = _config_defaults()
                self._components = {}
                self._runtimes = {}
                self._stopped = set()
                self._paused = None
                self._auth = {}
                self._standby_promoted = False
                self._write_locked()

    def load_or_degrade(self) -> str | None:
        """Load, or come up on defaults and return why.

        **`degraded-mode-required`, applied at last to the file that
        rule's own component owns** (review §6.1 #6). `load()` raised
        into an uncaught lifespan, so a half-written `agent.yaml` was an
        install that would not boot and could not be repaired from the
        UI; the only escape was an environment variable a
        scheduled-task user cannot know or set, and the Windows task
        gives up after three restarts.

        Three things happen on a failure, and the pair of the last two
        is what makes coming up on defaults safe:

        * **The in-memory state is reset.** `load()` mutates as it
          parses, so a raise part-way leaves a half-built topology — and
          the next `PATCH /v1/config` would persist that, turning a
          damaged file into a damaged install.
        * **The file is preserved** beside itself, so the first repair
          write cannot be the thing that loses the operator's topology.
        * **Whether the file carried auth keys is remembered**, because
          they went with the rest and `POST /v1/auth/initialize` must
          refuse rather than mint a second master salt.

        Deliberately one method rather than a try/except at each of the
        two call sites: `app.py` and `__main__.py` both load, and a rule
        enforced by remembering to write the same four lines twice is a
        rule that will be half-applied.
        """
        try:
            self.load()
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            raw_text = ""
            with contextlib.suppress(OSError):
                raw_text = self._path.read_text(encoding="utf-8", errors="replace")
            with self._lock:
                self._config = _config_defaults()
                self._components = {}
                self._runtimes = {}
                self._stopped = set()
                self._paused = None
                self._auth = {}
                self._degraded_reason = reason
                self._lost_passphrase = any(m.search(raw_text) for m in _AUTH_MARKERS)
                self._lost_setup_here = bool(_SETUP_HERE_MARKER.search(raw_text))
            self._preserve_unreadable()
            log.error(
                "%s could not be read (%s); running on defaults with no topology. A copy is "
                "at %s. Repair it from Config in the web UI, or restore that copy and "
                "restart.",
                self._path,
                reason,
                self._path.with_suffix(self._path.suffix + UNREADABLE_SUFFIX),
            )
            return reason
        with self._lock:
            self._degraded_reason = None
            self._lost_passphrase = False
            self._lost_setup_here = False
        return None

    def _preserve_unreadable(self) -> None:
        """Keep the file we could not read, beside itself.

        Best-effort and never raises: this runs while explaining a
        failure, and an exception here would turn one fault into two.
        A copy rather than a move, so an operator who fixes the original
        by hand is not surprised to find it gone. Owner-only like the
        original: a file that would not parse still carries its `auth`
        block verbatim, and a copy is only as private as its own mode.
        """
        target = self._path.with_suffix(self._path.suffix + UNREADABLE_SUFFIX)
        try:
            write_private(target, self._path.read_bytes())
        except OSError as exc:  # pragma: no cover - defensive
            log.warning("could not preserve %s as %s: %s", self._path, target, exc)

    @property
    def degraded_reason(self) -> str | None:
        """Why this agent is on defaults, or None. Reported by `/healthz`."""
        with self._lock:
            return self._degraded_reason

    def lost_its_passphrase(self) -> bool:
        """Did this install hold a passphrase that we can no longer read?

        True only in the narrow case that is actually reachable: the file
        would not load, and its raw text carries the auth keys. The one
        caller is the refusal in `POST /v1/auth/initialize`, where
        answering *no* here mints a second master salt and orphans
        every secret the first one sealed — every provider API key, and
        the install signing key on every enrolled node — with nothing
        saying that had happened.

        Deliberately narrower than "has this install been set up".
        `firstRunComplete` is not evidence: see `_AUTH_MARKERS`.
        """
        with self._lock:
            return self._lost_passphrase

    def _drop_invalid_trust_limit_locked(self) -> None:
        """A saved `maxTrustBundleAgeHours` that is not a whole number of
        hours in range is ignored, so `GET /v1/config` shows the default
        that is in effect (row 46). A bad value never stops a start."""
        field = _CONFIG_FIELDS_BY_KEY[MAX_AGE_HOURS_KEY]
        saved = self._config.get(MAX_AGE_HOURS_KEY)
        error = _validate(field, saved)
        if error is None:
            return
        log.warning(
            "%s %r in %s is ignored (%s); the default, %d hours, applies",
            MAX_AGE_HOURS_KEY,
            saved,
            self._path,
            error,
            DEFAULT_MAX_AGE_HOURS,
        )
        self._config[MAX_AGE_HOURS_KEY] = DEFAULT_MAX_AGE_HOURS

    def _drop_invalid_update_channel_locked(self) -> None:
        """An unsaved channel is the default; a saved one that is not a
        channel is ignored, so the default applies."""
        saved = self._config.get("updateChannel")
        if saved in UPDATE_CHANNELS:
            return
        if saved is not None:
            log.warning(
                "updateChannel %r in %s is not a channel (edge or releases); it is ignored",
                saved,
                self._path,
            )
        self._config.pop("updateChannel", None)

    # ----- config trio ------------------------------------------------

    def as_config_document(self) -> ConfigDocument:
        with self._lock:
            doc = dict(self._config)
            if doc.get("updateChannel") not in UPDATE_CHANNELS:
                # The value in effect: the default.
                doc["updateChannel"] = default_update_channel()
            return ConfigDocument.model_validate(doc)

    def apply_config_patch(self, request: ConfigUpdateRequest) -> ConfigUpdateResult:
        applied: list[str] = []
        rejected: list[ConfigFieldError] = []

        patch: dict[str, Any] = request.model_dump()

        with self._lock:
            for key, new_value in patch.items():
                field = _CONFIG_FIELDS_BY_KEY.get(key)
                if field is None:
                    rejected.append(
                        ConfigFieldError(key=key, message=RETIRED.get(key, "unknown field"))
                    )
                    continue
                err = _validate(field, new_value)
                if err is not None:
                    rejected.append(ConfigFieldError(key=key, message=err))
                    continue
                if key == "updateChannel":
                    # Saved, or back to the default -- which is never
                    # written, so it follows the environment.
                    if new_value is None:
                        self._config.pop(key, None)
                    else:
                        self._config[key] = new_value
                elif new_value is None and field.default is not None:
                    self._config[key] = field.default
                else:
                    self._config[key] = new_value
                applied.append(key)

            if applied:
                self._write_locked()

            return ConfigUpdateResult(
                applied=applied,
                rejected=rejected,
                requiresRestart=False,
                pendingRestart=[],
            )

    def as_config_schema(self) -> ConfigSchema:
        fields = [self._channel_field() if f.key == "updateChannel" else f for f in CONFIG_FIELDS]
        return ConfigSchema(component="agent", fields=fields, categories=CATEGORY_LABELS)

    def _channel_field(self) -> ConfigField:
        """`updateChannel` with this install's default."""
        field = _CONFIG_FIELDS_BY_KEY["updateChannel"]
        update: dict[str, Any] = {"default": default_update_channel()}
        source = _update_channel_default_source()
        if source is not None:
            update["defaultSource"] = source
        return field.model_copy(update=update)

    def get_config(self, key: str) -> Any:
        with self._lock:
            return self._config.get(key)

    # ----- topology ---------------------------------------------------
    #
    # `list_topology_entries` returns the declarative half — what the
    # operator wrote in `agent.yaml`. The routes layer combines this
    # with live state from the Supervisor (status, pid, lastRestart,
    # lastError) to produce the full `Component` view.

    def list_topology_entries(self) -> list[ComponentEntry]:
        with self._lock:
            return list(self._components.values())

    def get_topology_entry(self, name: str) -> ComponentEntry | None:
        with self._lock:
            return self._components.get(name)

    def add_topology_entry(self, entry: ComponentEntry) -> ComponentEntry:
        with self._lock:
            if entry.name in self._components:
                raise KeyError(f"component {entry.name!r} already exists")
            self._components[entry.name] = entry
            self._write_locked()
            return entry

    def update_topology_entry(self, name: str, entry: ComponentEntry) -> ComponentEntry | None:
        with self._lock:
            if name not in self._components:
                return None
            # Allow rename: replace under the new key, drop the old.
            if entry.name != name:
                if entry.name in self._components:
                    raise KeyError(f"component {entry.name!r} already exists")
                del self._components[name]
            self._components[entry.name] = entry
            self._write_locked()
            return entry

    def remove_topology_entry(self, name: str) -> bool:
        with self._lock:
            if name not in self._components:
                return False
            del self._components[name]
            self._write_locked()
            return True

    # ----- backwards-compatible Component composition -----------------
    #
    # Tests built against the skeleton's `list_components` etc. continue
    # to work — they just see `unreachable` status when no supervisor is
    # injected. Production code (routes layer) goes through the
    # Supervisor for live status.

    def list_components(self) -> list[Component]:
        return [_to_component(e) for e in self.list_topology_entries()]

    def get_component(self, name: str) -> Component | None:
        entry = self.get_topology_entry(name)
        return _to_component(entry) if entry is not None else None

    def add_component(self, entry: ComponentEntry) -> Component:
        return _to_component(self.add_topology_entry(entry))

    def update_component(self, name: str, entry: ComponentEntry) -> Component | None:
        updated = self.update_topology_entry(name, entry)
        return _to_component(updated) if updated is not None else None

    def remove_component(self, name: str) -> bool:
        return self.remove_topology_entry(name)

    # ----- runtimes (engine processes) --------------------------------

    def list_runtime_specs(self) -> list[RuntimeSpec]:
        with self._lock:
            return list(self._runtimes.values())

    def get_runtime_spec(self, name: str) -> RuntimeSpec | None:
        with self._lock:
            return self._runtimes.get(name)

    def add_runtime(self, spec: RuntimeSpec) -> RuntimeSpec:
        with self._lock:
            if spec.name in self._runtimes:
                raise KeyError(f"runtime {spec.name!r} already exists")
            resolved = self._resolve_ports_locked(spec)
            self._runtimes[resolved.name] = resolved
            self._write_locked()
            return resolved

    def update_runtime(self, name: str, spec: RuntimeSpec) -> RuntimeSpec | None:
        with self._lock:
            if name not in self._runtimes:
                return None
            if spec.name != name:
                if spec.name in self._runtimes:
                    raise KeyError(f"runtime {spec.name!r} already exists")
                del self._runtimes[name]
                self._stopped.discard(name)
                if self._paused is not None:
                    self._paused["runtimes"] = [
                        spec.name if held == name else held for held in self._paused["runtimes"]
                    ]
            resolved = self._resolve_ports_locked(spec)
            self._runtimes[resolved.name] = resolved
            self._write_locked()
            return resolved

    def remove_runtime(self, name: str) -> bool:
        with self._lock:
            if name not in self._runtimes:
                return False
            del self._runtimes[name]
            self._stopped.discard(name)
            # A runtime removed during a pause leaves its list (row 35).
            if self._paused is not None:
                self._paused["runtimes"] = [n for n in self._paused["runtimes"] if n != name]
            self._write_locked()
            return True

    def set_runtime_auto_start(self, name: str, auto_start: bool) -> RuntimeSpec | None:
        """Change `autoStart` alone. No port is re-resolved: nothing else moved."""
        with self._lock:
            spec = self._runtimes.get(name)
            if spec is None:
                return None
            updated = spec.model_copy(update={"autoStart": auto_start})
            self._runtimes[name] = updated
            self._write_locked()
            return updated

    # Row 4: the promoted standby copy (`standby.promoted`).

    def standby_promoted(self) -> bool:
        with self._lock:
            return self._standby_promoted

    def set_standby_promoted(self, value: bool) -> None:
        with self._lock:
            if self._standby_promoted != value:
                self._standby_promoted = value
                self._write_locked()

    # The supervisor's `StopMemory` (agent#11).

    def remembered_stops(self) -> set[str]:
        """A person's stops, and while paused what the pause holds (row 35):
        the supervisor starts neither at boot."""
        with self._lock:
            held = set(self._paused["runtimes"]) if self._paused is not None else set()
            return set(self._stopped) | held

    # Row 35: the pause (`pause.py`).

    def pause_record(self) -> dict[str, Any] | None:
        """`{since, by, runtimes}` while the models here are paused, else None."""
        with self._lock:
            if self._paused is None:
                return None
            return {**self._paused, "runtimes": list(self._paused["runtimes"])}

    def set_pause(self, record: dict[str, Any] | None) -> None:
        """Record a pause, change its list, or end it (None)."""
        with self._lock:
            if record is None:
                self._paused = None
            else:
                self._paused = {
                    "since": str(record["since"]),
                    "by": str(record["by"]),
                    "runtimes": _declared_once(record.get("runtimes") or [], self._runtimes),
                }
            self._write_locked()

    def hold_paused_at_boot(self) -> list[str]:
        """While paused, add to the pause every runtime a boot would start.

        A runtime the gateway had unloaded before the pause (`idle`) is not
        in its list, and at boot `autoStart` would start it. The pause holds
        it instead, and Resume starts it, as the boot would have. Returns
        the names added."""
        with self._lock:
            if self._paused is None:
                return []
            listed = self._paused["runtimes"]
            added = [
                name
                for name, spec in self._runtimes.items()
                if spec.autoStart is not False and name not in self._stopped and name not in listed
            ]
            if added:
                self._paused["runtimes"] = [*listed, *added]
                self._write_locked()
            return added

    def remember_stop(self, name: str) -> None:
        with self._lock:
            if name in self._runtimes and name not in self._stopped:
                self._stopped.add(name)
                self._write_locked()

    def forget_stop(self, name: str) -> None:
        with self._lock:
            if name in self._stopped:
                self._stopped.discard(name)
                self._write_locked()

    def _component_ports_locked(self) -> set[int]:
        """Ports the components' URLs claim — companion drivers live in
        the same range as runtimes, so both have to be checked."""
        taken: set[int] = set()
        for entry in self._components.values():
            port = urlparse(str(entry.url)).port
            if port is not None:
                taken.add(port)
        return taken

    def allocate_component_port(self) -> int:
        """A free port for a component the agent declares itself — the
        companion driver. Same range as runtimes, checked against both,
        so a companion never lands on a port a later runtime gets, and
        against the machine, so it never lands on one something else holds."""
        with self._lock:
            taken = self._component_ports_locked() | {
                other.port for other in self._runtimes.values() if other.port is not None
            }
            for candidate in range(_RUNTIME_PORT_BASE, _RUNTIME_PORT_BASE + _RUNTIME_PORT_SPAN):
                if candidate not in taken and not _held_elsewhere(candidate):
                    return candidate
        raise ValueError(
            f"no free port in {_RUNTIME_PORT_BASE}-{_RUNTIME_PORT_BASE + _RUNTIME_PORT_SPAN - 1} "
            f"for a companion driver"
        )

    def _resolve_ports_locked(self, spec: RuntimeSpec) -> RuntimeSpec:
        """Assign a port when the operator did not pick one, and reject a
        collision when they did.

        Assignment happens here, at write time, rather than at spawn time
        so the port is *persisted*: an engine's port ends up in a driver's
        config, and a value that changed on every restart would be
        useless there. With N runtimes nobody should be handing out port
        numbers by hand. Component URL ports count as taken too, since
        companion drivers are allocated from the same range.

        **And so does a port something else on the machine holds.** The
        install's own records say nothing about another Eugene install, a
        second agent, or the operator's own llama-server on 8090 -- and on
        Windows a second bind can share a port rather than fail. The same
        socket probe first-boot seeding uses (`ports.is_free`). A port the
        operator picks is kept even when held: an explicit value wins, and
        the engine's own failure then says what holds it.
        """
        taken = {
            other.port
            for name, other in self._runtimes.items()
            if name != spec.name and other.port is not None
        } | self._component_ports_locked()
        if spec.port is not None:
            if spec.port in taken:
                raise ValueError(f"port {spec.port} is already claimed by another runtime")
            return spec

        for candidate in range(_RUNTIME_PORT_BASE, _RUNTIME_PORT_BASE + _RUNTIME_PORT_SPAN):
            if candidate not in taken and not _held_elsewhere(candidate):
                return spec.model_copy(update={"port": candidate})
        raise ValueError(
            f"no free port in {_RUNTIME_PORT_BASE}-"
            f"{_RUNTIME_PORT_BASE + _RUNTIME_PORT_SPAN - 1} for runtime {spec.name!r}"
        )

    # ----- auth (v0.2) -----------------------------------------------
    #
    # NOT exposed via /v1/config. These are internal trust-root state:
    # the passphrase hash + master-key salt. Login reads them; the
    # wizard sets them; nothing else touches them.

    def has_passphrase(self) -> bool:
        """True once the wizard has set a passphrase."""
        with self._lock:
            return bool(self._auth.get("passphraseHash"))

    def get_passphrase_hash(self) -> str | None:
        with self._lock:
            value = self._auth.get("passphraseHash")
            return value if isinstance(value, str) else None

    def get_master_salt_b64(self) -> str | None:
        with self._lock:
            value = self._auth.get("masterSalt")
            return value if isinstance(value, str) else None

    def get_wrapped_master_key(self) -> tuple[str, str] | None:
        """(`kekSalt`, `wrappedMasterKey`) after a passphrase change (row 5),
        or None while the master key is still derived from the passphrase."""
        with self._lock:
            salt, wrapped = self._auth.get("kekSalt"), self._auth.get("wrappedMasterKey")
        if isinstance(salt, str) and isinstance(wrapped, str) and salt and wrapped:
            return salt, wrapped
        return None

    def master_key_for(self, passphrase: str) -> bytes:
        """This install's master key, from its passphrase: unwrapped after a
        passphrase change (row 5), else Argon2id(passphrase, masterSalt).
        The one place that says which; raises ValueError when it cannot
        (no salt, or a wrap the passphrase does not open)."""
        from . import security

        wrapped = self.get_wrapped_master_key()
        if wrapped is not None:
            return security.unwrap_master_key(wrapped[1], passphrase, wrapped[0])
        salt_b64 = self.get_master_salt_b64()
        if salt_b64 is None:
            raise ValueError("this install has no master-key salt")
        return security.derive_master_key(passphrase, base64.b64decode(salt_b64))

    def change_passphrase(
        self, *, passphrase_hash: str, kek_salt_b64: str, wrapped_master_key: str
    ) -> None:
        """Row 5: a new passphrase over the same master key. `masterSalt`
        stays, so the keyring entry's install id stays too."""
        if not passphrase_hash or not kek_salt_b64 or not wrapped_master_key:
            raise ValueError("a passphrase change needs a hash and a wrapped key")
        with self._lock:
            if not self._auth.get("masterSalt"):
                raise ValueError("this install has no master-key salt")
            self._auth = {
                **self._auth,
                "passphraseHash": passphrase_hash,
                "kekSalt": kek_salt_b64,
                "wrappedMasterKey": wrapped_master_key,
            }
            self._write_locked()

    def require_setup_here(self) -> None:
        """Accept the first-run passphrase only from this machine (agent#22).

        Set when a machine with no passphrase of its own leaves an install
        that removed it. It still listens where other machines reached it,
        and the wizard sets the passphrase that owns it, so the first
        person on the network to open it would own it. `set_passphrase`
        clears this."""
        with self._lock:
            self._auth = {**self._auth, "setupHereOnly": True}
            self._write_locked()

    def setup_here_only(self) -> bool:
        with self._lock:
            return bool(self._auth.get("setupHereOnly")) or self._lost_setup_here

    def set_passphrase(self, *, passphrase_hash: str, master_salt_b64: str) -> None:
        """Persist the wizard's passphrase hash + master-key salt.

        Idempotent — calling again overwrites prior values (used by
        the "change passphrase" flow in v0.3+; v0.2 only sets at
        first run).
        """
        if not passphrase_hash:
            raise ValueError("passphraseHash must not be empty")
        if not master_salt_b64:
            raise ValueError("masterSalt must not be empty")
        with self._lock:
            self._auth = {
                "passphraseHash": passphrase_hash,
                "masterSalt": master_salt_b64,
            }
            self._lost_setup_here = False
            self._write_locked()

    # ----- internals --------------------------------------------------

    def _write_locked(self) -> None:
        """Persist the whole file, atomically (review §6.1 #6).

        **A bare `open("w")` truncates before the first byte is
        written**, so anything failing between the truncate and the
        flush — a power cut, a full disk, a process killed by the
        supervisor's escalation deadline — left a zero-length or
        half-written `agent.yaml`, which until R1.5's other half was an
        install that would not boot at all. Temp + `fsync` +
        `os.replace` cannot do that: the target is only ever swapped for
        a file already complete on disk, and `os.replace` is atomic on
        both platforms within one directory.

        **The write frequency is higher than it looks**, which is what
        makes the window reachable rather than theoretical: every config
        PATCH and every companion declaration rewrites this file, and
        M6 declares one companion per runtime.

        **And owner-only from its first byte** (2026-09-22): the `auth`
        block is the passphrase's hash and the master-key salt, which is
        an offline guessing attack for anyone who can read the file, and
        `tmp.open("w")` created it with the umask -- 0644 on a stock
        Linux. `_private_files.write_private` is the same temp + `fsync`
        + `os.replace`, with the mode given at creation.
        """
        out: dict[str, Any] = dict(self._config)
        out["stateVersion"] = STATE_VERSION
        out["components"] = [
            entry.model_dump(exclude_none=True, mode="json") for entry in self._components.values()
        ]
        out["runtimes"] = [
            spec.model_dump(exclude_none=True, mode="json") for spec in self._runtimes.values()
        ]
        if self._stopped:
            out["stoppedRuntimes"] = sorted(self._stopped)
        if self._paused is not None:
            out["pausedModels"] = {
                "since": self._paused["since"],
                "by": self._paused["by"],
                "runtimes": list(self._paused["runtimes"]),
            }
        if self._standby_promoted:
            out["standbyPromoted"] = True
        if self._auth:
            out["auth"] = dict(self._auth)

        # Rendered before anything is opened, so a failure to render
        # (a value `safe_dump` refuses) touches no file at all.
        write_private(self._path, yaml.safe_dump(out, sort_keys=True, default_flow_style=False))


_PAUSE_SOURCES = ("tray", "console")


def _declared_once(names: Any, runtimes: dict[str, RuntimeSpec]) -> list[str]:
    """`names`, in order, each declared here and listed once."""
    kept: list[str] = []
    for name in names if isinstance(names, list) else []:
        if isinstance(name, str) and name in runtimes and name not in kept:
            kept.append(name)
    return kept


def _pause_from_file(raw: Any, runtimes: dict[str, RuntimeSpec]) -> dict[str, Any] | None:
    """The pause `agent.yaml` holds (row 35), or None.

    **A damaged record keeps the machine paused**: the person asked for
    the graphics card, and a hand edit or a half-understood file must not
    load it again. What cannot be read is replaced, and the log says so;
    the boot then holds every runtime it would start (`hold_paused_at_boot`).
    """
    from datetime import UTC, datetime

    if raw is None or raw is False:
        return None
    record = raw if isinstance(raw, dict) else {}
    since = record.get("since")
    if isinstance(since, datetime):
        # An unquoted time in a hand-edited file reaches us parsed.
        since = since.isoformat()
    problem: str | None = None
    try:
        # A time with no zone is damaged too: `NodePause.since` must be
        # aware, and a naive one would fail GET /v1/node and the tray.
        if datetime.fromisoformat(str(since)).tzinfo is None:
            problem = "since"
    except ValueError:
        problem = "since"
    if not isinstance(since, str):
        problem = "since"
    by = record.get("by")
    if by not in _PAUSE_SOURCES:
        problem = problem or "by"
    if not isinstance(record.get("runtimes"), list):
        problem = problem or "runtimes"
    if problem is not None:
        log.warning(
            "pausedModels in agent.yaml has an unreadable %s; the models on this machine "
            "stay paused. Resume them from the console or the tray icon.",
            problem,
        )
    return {
        "since": since if problem != "since" else datetime.now(UTC).isoformat(),
        "by": by if by in _PAUSE_SOURCES else "console",
        "runtimes": _declared_once(record.get("runtimes"), runtimes),
    }


def _to_component(entry: ComponentEntry) -> Component:
    """Compose a Component from a topology entry, with placeholder status.

    Used by the legacy `AgentState.list_components` etc. methods —
    when no Supervisor is available the status is hard-coded to
    `unreachable`. The routes layer overrides this with live state from
    the Supervisor when one is wired up."""
    return Component(
        name=entry.name,
        kind=ComponentKind(entry.kind.value),
        url=entry.url,
        spawn=entry.spawn,
        safeMode=entry.safeMode,
        status=ComponentStatus.unreachable,
    )


def _validate(field: ConfigField, value: Any) -> str | None:
    if value is None:
        return None
    vt = field.valueType
    if vt == ConfigValueType.path_list:
        if not isinstance(value, list) or any(
            not isinstance(path, str) or not path.strip() for path in value
        ):
            return "expected a list of non-empty directory paths"
        return None
    if vt == ConfigValueType.boolean:
        if not isinstance(value, bool):
            return f"expected boolean, got {type(value).__name__}"
        return None
    if vt == ConfigValueType.enum:
        if not isinstance(value, str):
            return f"expected string, got {type(value).__name__}"
        allowed = field.enumValues or []
        if value not in allowed:
            return f"must be one of {allowed}"
        return None
    if vt in (ConfigValueType.file_path, ConfigValueType.string, ConfigValueType.url):
        # Existence is deliberately not checked here: the path is read
        # at spawn and at discovery, both of which report a missing file
        # with the path named. Rejecting it at PATCH time would stop an
        # operator from pointing at an environment they are about to
        # create.
        if not isinstance(value, str):
            return f"expected string, got {type(value).__name__}"
        return None
    if vt == ConfigValueType.integer:
        # `isinstance(True, int)` is True in Python, and a boolean here
        # is a client sending the wrong field rather than a number it
        # meant. Floats are refused rather than truncated for the same
        # reason: 49.5 GB of headroom is a value someone typed, and
        # silently storing 49 is worse than saying no.
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected a whole number, got {type(value).__name__}"
        if value < 0:
            return "must not be negative"
        if field.minimum is not None and value < field.minimum:
            return f"must be at least {int(field.minimum)}"
        if field.maximum is not None and value > field.maximum:
            return f"must be at most {int(field.maximum)}"
        return None
    if vt == ConfigValueType.path_mappings:
        # Shape only. Existence is checked by `POST /v1/config/test`, for
        # the reason `file_path` gives above: a share about to be mounted
        # is an environment the operator is about to create.
        return model_paths.validate_rules(value)
    if vt == ConfigValueType.share_credentials:
        # Shape only, same argument one step further: whether a server
        # accepts a login is a fact about a machine that may not be
        # switched on yet, and refusing to SAVE it would leave an
        # operator unable to prepare an install before the NAS arrives.
        return share_credentials.validate_entries(value)
    return f"unsupported valueType for agent config: {vt}"
