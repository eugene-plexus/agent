> [!IMPORTANT]
> **This repository has been consolidated into the unified monorepo [`eugene-plexus/eugene-plexus`](https://github.com/eugene-plexus/eugene-plexus)** (now under [`packages/agent/`](https://github.com/eugene-plexus/eugene-plexus/tree/main/packages/agent)), with full commit history preserved.
> All active development, issues, pull requests, and releases happen in **[`eugene-plexus/eugene-plexus`](https://github.com/eugene-plexus/eugene-plexus)**.

# Eugene Plexus - `agent`

The per-host node agent for [Eugene Plexus](https://github.com/eugene-plexus/specs#readme),
a self-hosted control plane for local LLM inference. One agent runs on each host.
It supervises processes; it does not perform inference or route model requests.

## Responsibilities

- **Component supervision:** starts and monitors `gateway`, `inference-driver`,
	`library`, and `control` processes. Safe mode keeps configuration repair reachable.
- **Engine lifecycle:** constructs argv, probes readiness, and captures logs for
	llama.cpp, vLLM, MLX, Kev, and experimental Strata. A live engine loading weights is
	reported as `loading`, not confused with a crashed process.
- **Engine acquisition:** verifies supported llama.cpp binaries and a pinned
  Strata Windows NVIDIA recipe with isolated Python/CUDA dependencies. Managed
  builds can be uninstalled without deleting models or borrowed installations.
  vLLM, MLX and Kev installations remain operator-managed. Strata uses prepared
  model configurations; see the [experimental engine guide](https://github.com/eugene-plexus/specs/blob/main/docs/deployment/experimental-engines.md).
- **Runtime admission:** estimates memory demand against live hardware and refuses
	an oversized launch with the arithmetic. A dry run and explicit force override
	are available; unknown capacity does not refuse a launch.
- **Companion drivers:** declares an inference-driver for each runtime so a launch
	can become routable when the runtime is ready.
- **Node identity and enrollment:** adopts the install's signing key, reports local
	runtimes and devices, advertises peer-reachable addresses, and accepts signed
	rekeying from the control root with epoch fencing.
- **UI hosting:** currently serves configured UI assets. Moving UI ownership to
	the control root remains undecided; the first-run wizard still needs a rewrite.

The [`control`](https://github.com/eugene-plexus/control) component owns install-wide
trust, topology and replicated control state. The agent supervises it but does not
inject the normal child auth credentials into it. The
[`gateway`](https://github.com/eugene-plexus/gateway) decides idle unload and wake on
demand; the owning agent executes those actions. This data path survives a control
root outage.

## API Overview

| Surface                                           | Purpose                                                    |
| ------------------------------------------------- | ---------------------------------------------------------- |
| `/v1/components`                                  | Local component declarations and status                    |
| `/v1/runtimes`                                    | Engine runtime declarations, status and lifecycle actions  |
| `POST /v1/runtimes/admission`                     | Memory admission dry run                                   |
| `/v1/engines`                                     | Adapter capabilities, flag schemas and engine installation |
| `GET /v1/node`                                    | Node identity, enrollment state and devices                |
| `POST /v1/node/enroll`                            | Enroll this host with the control root                     |
| `POST /v1/node/rekey`                             | Control-identity-signed key/epoch update, not bearer auth  |
| `GET`/`PATCH /v1/config`, `GET /v1/config/schema` | Configuration and UI metadata                              |
| `/v1/auth/*`                                      | Agent authentication/bootstrap surface                     |
| `GET /healthz`                                    | Liveness and degraded-mode signal                          |

The full contract is
[`specs/openapi/agent.yaml`](https://github.com/eugene-plexus/specs/blob/main/openapi/agent.yaml).
The agent itself is not a `ComponentKind`; engines are runtimes, not components.

## Running From Source

Use Python 3.12 to match CI:

```bash
pip install -e ".[dev]"
python -m eugene_plexus_agent
```

The default port is **8079**, configurable with `EUGENE_PLEXUS_AGENT_BIND_PORT`.
`EUGENE_PLEXUS_AGENT_CONFIG_FILE` selects the topology/config file. Install the
Python components the agent will supervise into **the agent's environment**: its
children run with its own interpreter, not each sibling repo's virtualenv.
Engine binaries are separate upstream installations.

Initialize authentication before network exposure. For a multi-host install,
enroll every node, including the control host, and configure reachable advertised
URLs over a Tailscale/WireGuard network. Enrollment replaces the local signing key
and invalidates the session that requested it. The install signing key is stored
locally in `node.yaml`; protect that file and never commit runtime configs or keys.
See the [M7 design](https://github.com/eugene-plexus/specs/blob/main/docs/design/m7-second-host-readiness.md)
for enrollment and rekey semantics.

## Verification Status

### Engine launch boundaries (R7 step 1)

Runtime binaries must resolve inside the managed engine store, an agent Config
**Trusted engine directories** (`engineBinaryRoots`) entry, or match the engine
found on PATH or the configured `vllmBinary`. Symlinks are checked after resolution.
For an existing custom build, add its directory before its next launch. Raw
`extraArgs` and unrestricted binary paths require the explicit **Allow unrestricted
engine launch** (`allowUnrestrictedEngineLaunch`) switch in the agent's Config.
Both settings apply to subsequent launches, including restarts of saved runtimes.

Engine processes and their version/help probes receive no `EUGENE_PLEXUS_*`
environment variables. Component children receive their own deliberate credentials;
only library and inference-driver receive the master encryption key. `spawn.env`
cannot override credential wiring, and runtime `env` cannot reintroduce Plexus
variables even with the expert switch enabled. Backend credentials, proxy settings,
and accelerator variables are preserved. This is an inheritance boundary, not an
OS sandbox: executables still run as the agent's user.

New installs and signing-key rotations use Ed25519. Agent and control retain
private signing material; gateway, library and driver receive public verification
PEM through `AUTH_VERIFY_KEY`. Existing installs keep HS256 until an explicit
control-root key rotation. Update all components and standby roots before rotating;
then log in again and replace client keys. Enrollment survives the switch.
See the [migration contract](https://github.com/eugene-plexus/specs/blob/main/docs/design/r7-asymmetric-signing.md).

As of **2026-09-11**: llama.cpp lifecycle and admission passed the M6 live run;
**vLLM ran for real** in WSL2 on an RTX 5090 with no change to the adapter
([record](https://github.com/eugene-plexus/specs/blob/main/docs/acceptance/m4-vllm-run.md)); and enrollment, advertised
addressing and signed rekeying passed M7 **on two real machines** across NAT and
a host firewall ([record](https://github.com/eugene-plexus/specs/blob/main/docs/acceptance/m7-two-host-run.md)). M9 added
un-enrollment, address re-advertisement, and onboarding from a terminal
(`eugene-plexus-agent join`), verified by
[its own run](https://github.com/eugene-plexus/specs/blob/main/docs/acceptance/m9-onboarding-run.md).

Still unverified: a rotation with a genuinely offline node, clock skew between
hosts, two-GPU placement, and AMD/Intel/Apple hardware detection. M7 also exposed
a short post-unload routing window in the gateway that remains open and
undiagnosed.

The [project overview](https://github.com/eugene-plexus/specs#current-status) links
the acceptance records and current limitations. The former consciousness and
training architectures are retired, not the purpose of this agent.

## Codegen

Pydantic models for the agent and shared schemas are generated from the pinned `eugene-plexus/specs` commit:

```bash
python scripts/codegen.py
```

`SPECS_REF` records the commit SHA. Bump it to track a newer specs release; CI re-runs codegen and fails if the working tree drifts.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`CONTRIBUTING.md`](CONTRIBUTING.md) (DCO sign-off required).
