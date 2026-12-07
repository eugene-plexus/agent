"""Opt-in container HTTPS ingress. Caddy owns HTTP/TLS; destinations are local.

Configuration is startup-only. A file that exists and is invalid stops the
agent; a variable naming a file that does not exist falls back to the direct
ports with a warning (`resolve`). No URL or forwarding header from a request can
select an upstream. See specs/docs/design/single-port-entrypoint.md.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlsplit

import certifi
import httpx
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ._http import internal_client
from ._private_files import write_private

log = logging.getLogger(__name__)
TOKEN_HEADER = "x-eugene-entry-token"
CLIENT_HEADER = "x-eugene-entry-client"
ENTRY_HEADER = "X-Eugene-Plexus-Entry"
PUBLIC_SITES = "public-sites"
"""Set on a request the public route for Job Sites carries to the control
root, and stripped from every other request: the root then lets no node join
that way, and gives the trust bundle to nobody without a member's token
(J3, J31)."""
PUBLIC_SITE_PATHS: dict[str, list[str]] = {
    # A Job Site's seven paths, and nothing else (job-sites-own-enrollment.md
    # §2.3, §3.2, J31; J7a's signed TLS list; J36's check of a person typed
    # at the machine). No trust bundle: no site needs one.
    "POST": [
        "/v1/sites/enroll",
        "/v1/sites/poll",
        "/v1/sites/operations/*/claim",
        "/v1/sites/operations/*/result",
        "/v1/sites/leave",
        "/v1/sites/links/check",
    ],
    "GET": ["/v1/trust/tls"],
}
STRIP_HEADERS = [
    "Forwarded",
    "X-Forwarded-For",
    "X-Forwarded-Host",
    "X-Forwarded-Port",
    "X-Forwarded-Prefix",
    "X-Forwarded-Proto",
    "X-Real-IP",
    "X-Eugene-Plexus-Peer",
    "X-Eugene-Plexus-Forwarded-Host",
    "X-Eugene-Plexus-Forwarded-Proto",
    "X-Eugene-Plexus-Forwarded-For",
    TOKEN_HEADER,
    CLIENT_HEADER,
    ENTRY_HEADER,
]
_HOST = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,62}$")
_INFERENCE_PATHS = [
    "/v1/models",
    "/v1/models/*",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
    "/v1/responses/*",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/rerank",
    "/v1/moderations",
    "/v1/audio/speech",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/variations",
    "/v1/videos",
    "/v1/videos/*",
    "/v1/systemone",
]


class Service(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    origin: str
    # Required for every name that serves something; only a console kept on
    # its own port may leave it empty (`EntryConfig.console_direct`).
    networks: list[str] = Field(default_factory=list)

    @field_validator("origin")
    @classmethod
    def valid_origin(cls, value: str) -> str:
        if any(char.isspace() for char in value):
            raise ValueError("origin cannot contain whitespace")
        parsed = urlsplit(value)
        hostname = parsed.hostname or ""
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
            or not (_HOST.fullmatch(hostname) or _address(hostname))
            or parsed.netloc != parsed.netloc.lower()
            or "\\" in value
        ):
            raise ValueError("use an exact lowercase HTTPS hostname origin, without a path")
        port = parsed.port if parsed.port is not None else 443
        if port == 0:
            raise ValueError("origin must name a nonzero port")
        host = f"[{hostname}]" if ":" in hostname else hostname
        return f"https://{host}" + (f":{port}" if port != 443 else "")

    @field_validator("networks")
    @classmethod
    def valid_networks(cls, values: list[str]) -> list[str]:
        return [str(ipaddress.ip_network(value, strict=True)) for value in values]

    @property
    def host(self) -> str:
        return str(urlsplit(self.origin).hostname)

    @property
    def is_address(self) -> bool:
        """A bare address rather than a name (J7: the nodes name may be one)."""
        return _address(self.host)


def _address(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not (address.is_unspecified or address.is_multicast or address.is_loopback)


class InferencePath(BaseModel):
    """An opt-in API path on the console name, with its own network policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    networks: list[str] = Field(min_length=1)

    @field_validator("networks")
    @classmethod
    def valid_networks(cls, values: list[str]) -> list[str]:
        return Service.valid_networks(values)


class AutomaticCertificates(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    email: str
    accept_terms: bool
    staging: bool = False

    @field_validator("email")
    @classmethod
    def valid_email(cls, value: str) -> str:
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("provide a contact email for certificate management")
        return value


class TrustedProxy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    addresses: list[str] = Field(min_length=1, max_length=32)
    transport: Literal["http", "https"] = "http"

    @field_validator("addresses")
    @classmethod
    def exact_addresses(cls, values: list[str]) -> list[str]:
        result = []
        for value in values:
            network = ipaddress.ip_network(value, strict=True)
            if network.num_addresses != 1:
                raise ValueError("trust individual proxy IPs, not an entire network")
            address = network.network_address
            if address.is_unspecified or address.is_multicast:
                raise ValueError("use a unicast proxy address")
            result.append(str(network))
        return list(dict.fromkeys(result))


class EntryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    listen_port: int = Field(default=8443, ge=1024, le=65535)
    console: Service
    workbench: Service
    inference: Service | None = None
    inference_on_console: InferencePath | None = None
    nodes: Service | None = None
    certificate: Path | None = None
    private_key: Path | None = None
    trusted_ca: Path | None = None
    internal_ca: bool = False
    acme: AutomaticCertificates | None = None
    proxy: TrustedProxy | None = None
    public_console: bool = False
    public_sites: bool = Field(
        default=False, validation_alias=AliasChoices("public_sites", "public_nodes")
    )
    """The nodes name also answers any network, for a Job Site's six paths
    only (`PUBLIC_SITE_PATHS`), with the risks read (J3, J31): job sites join
    and poll through it from anywhere, and nothing else does. The networks
    listed for the name keep the whole control API. Read as `public_nodes`
    from a file written before slice 2b.1."""
    console_direct: bool = False
    """The console stays on its own port, as before; this setup serves Workbench,
    and the console's name only Workbench's sign-in (Troy, 2026-10-05: the safest
    setup, Workbench through the proxy and the console at home, should not need a
    hosts-file entry). Workbench's sign-in still needs an HTTPS name that every
    browser can reach, so the console's name stays, for `/oidc` alone."""
    """The owner chose to let the console answer any network, risks read
    (Troy, 2026-10-05: behind Cloudflare every visitor is a Cloudflare
    address, so a home-only console refuses its owner at home). Without it a
    console network covering everything is refused, as it always was."""

    @property
    def private_http(self) -> bool:
        return self.proxy is not None and self.proxy.transport == "http"

    @model_validator(mode="after")
    def distinct_services(self) -> EntryConfig:
        services = self.services()
        if len({s.host for s in services}) != len(services):
            raise ValueError("each service needs a different hostname")
        if len({urlsplit(s.origin).port or 443 for s in services}) != 1:
            raise ValueError("all public origins must share one HTTPS port")
        everything = lambda service: any(  # noqa: E731
            ipaddress.ip_network(n).prefixlen == 0 for n in service.networks
        )
        for service in services:
            if not service.networks and not (service is self.console and self.console_direct):
                raise ValueError(f"{service.host} needs at least one source network")
        if self.console_direct and self.public_console:
            raise ValueError(
                "a console on its own port is not served by this setup, so it cannot be "
                "opened to any network through it"
            )
        if self.nodes and everything(self.nodes):
            raise ValueError(
                "node connections require specific source networks; to let job sites join "
                "from anywhere, set public_sites (Settings, Container access setup)"
            )
        if self.public_sites and not self.nodes:
            raise ValueError("public_sites needs a nodes name")
        for service in services:
            if service.is_address and service is not self.nodes:
                raise ValueError(
                    f"{service.host} is an address: only the nodes name may be one, because "
                    "browsers need a name for the console and Workbench"
                )
        if everything(self.console) and not self.public_console:
            raise ValueError(
                "the console answers any network only with public_console: true "
                "(Settings, Container access setup: allow the console from any network)"
            )
        if self.private_http:
            if self.internal_ca or self.certificate or self.private_key or self.acme:
                raise ValueError("private HTTP uses the trusted proxy's certificates only")
        elif self.acme:
            if (
                self.proxy
                or self.internal_ca
                or self.certificate
                or self.private_key
                or self.trusted_ca
            ):
                raise ValueError("automatic public certificates require direct HTTPS mode")
            if not self.acme.accept_terms:
                raise ValueError("accept the Let's Encrypt subscriber agreement to enable ACME")
            for service in services:
                if urlsplit(service.origin).port not in (None, 443):
                    raise ValueError("automatic certificates require public HTTPS port 443")
                if service.is_address:
                    raise ValueError("automatic public certificates need names, not addresses")
                if service.host.endswith(
                    (
                        ".local",
                        ".internal",
                        ".home.arpa",
                        ".localhost",
                        ".test",
                        ".invalid",
                        ".example",
                    )
                ):
                    raise ValueError(
                        "automatic public certificates need names in a domain you control"
                    )
        elif self.internal_ca:
            if self.certificate or self.private_key:
                raise ValueError("choose either internal_ca or certificate/private_key")
        elif not self.certificate or not self.private_key:
            raise ValueError(
                "choose automatic certificates, a trusted HTTP proxy, "
                "internal_ca, or certificate/private_key"
            )
        for item in (self.certificate, self.private_key, self.trusted_ca):
            if item and not (item.is_absolute() or PurePosixPath(item.as_posix()).is_absolute()):
                raise ValueError("certificate paths must be absolute container paths")
        return self

    def services(self) -> list[Service]:
        return [s for s in (self.console, self.workbench, self.inference, self.nodes) if s]

    def public_urls(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "consoleUrl": self.console.origin,
            "workbenchUrl": self.workbench.origin,
        }
        if self.inference_on_console:
            result["inferenceUrl"] = self.console.origin + "/inference"
        elif self.inference:
            result["inferenceUrl"] = self.inference.origin
        if self.nodes:
            result["nodesUrl"] = self.nodes.origin
            result["publicSites"] = self.public_sites
        return result

    @classmethod
    def load(cls, path: Path) -> EntryConfig:
        config = cls.model_validate_json(path.read_text(encoding="utf-8"))
        for item in (config.certificate, config.private_key, config.trusted_ca):
            if item and (not item.is_absolute() or not item.is_file()):
                raise ValueError(f"TLS file must exist at an absolute path: {item}")
        return config


ENV_VARIABLE = "EUGENE_PLEXUS_AGENT_ENTRYPOINT_CONFIG"


class EntryPointConfigError(ValueError):
    """The configuration file exists and cannot be used. Stops the agent."""


def _explain(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            (".".join(str(part) for part in error["loc"]) + ": " if error["loc"] else "")
            + error["msg"]
            for error in exc.errors(include_input=False, include_context=False)
        )
    return str(exc)


def resolve(settings: Any) -> EntryConfig | None:
    """The configuration to run with, and what a missing file means.

    **Which file.** `EUGENE_PLEXUS_AGENT_ENTRYPOINT_CONFIG` when it is set;
    otherwise `entrypoint.json` beside `agent.yaml`, read only where the
    bundled proxy exists (2026-10-05: Settings writes that file, so the
    variable is no longer a step). Its presence is the opt-in.

    **A missing file falls back to the direct ports** (Troy, 2026-10-04,
    on the first live NAS migration). The variable set and the file absent
    crashed the agent with a traceback on every restart, which left the
    owner with no console to fix it from. Now the variable is cleared for
    this process, the reason is kept on `settings._entrypoint_fallback` for
    the log and `/healthz`, and the install runs exactly as it did before
    the variable was set. Nothing is opened that the old mode did not open:
    the direct ports are only reachable where the owner still publishes them.

    **A file that exists and cannot be used still stops the agent**, with one
    sentence instead of a traceback. Someone is part-way through configuring
    it, and quietly running the old mode would hide a mistake in a file that
    decides who can reach the console. (One applied from Settings and not
    yet confirmed goes back instead: `prepare`.)
    """
    from . import entrypoint_setup

    if not settings._entrypoint_seen:
        settings._entrypoint_seen = True
        settings._entrypoint_named = settings.entrypoint_config
    path = settings._entrypoint_named
    if path is None:
        candidate = entrypoint_setup.default_path(settings)
        if not candidate.is_file() or entrypoint_setup.unavailable_reason(settings):
            settings.entrypoint_config = None
            return None
        path = candidate
    settings.entrypoint_config = path
    try:
        return EntryConfig.load(path)
    except FileNotFoundError:
        settings.entrypoint_config = None
        settings._entrypoint_fallback = entrypoint_setup.missing_file_sentence(settings, path) or (
            f"{ENV_VARIABLE} names {path}, which does not exist, so the HTTPS entry "
            "point is off and Eugene is serving on its direct ports, as it did before "
            "the variable was set. To use one HTTPS port, save the configuration from "
            f"Settings, Container access setup, as {path} and restart the container. "
            "To stay on the direct ports, remove the variable."
        )
        return None
    except (OSError, ValueError) as exc:
        reason = _explain(exc)
    raise EntryPointConfigError(
        f"the HTTPS entry point configuration at {path} cannot be used: {reason}. "
        "Eugene does not start with a broken file, so it never opens ports you meant "
        "to close. Fix the file (Settings, Container access setup prepares a valid one) "
        f"and restart the container, or remove {ENV_VARIABLE} to go back to the direct "
        "ports."
    )


def validate_with_proxy(settings: Any, config: EntryConfig, directory: Path) -> None:
    """Have the bundled proxy check `config`, the way it will run it.

    Also how the local CA is provisioned before children build their SSL
    contexts: `caddy validate` provisions without opening listeners.
    """
    from .child_env import child_environment

    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    path = directory / "caddy.json"
    write_private(
        path,
        json.dumps(
            caddy_config(config, directory, "validate-" + "0" * 32, {"agent": settings.bind_port})
        ),
    )
    try:
        checked = subprocess.run(
            [settings.entrypoint_binary, "validate", "--config", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            env=child_environment(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"the bundled proxy could not check it: {exc}") from exc
    if checked.returncode:
        raise ValueError("the bundled proxy refused it: " + checked.stderr[-2000:].strip())


def prepare(settings: Any) -> EntryConfig | None:
    """`resolve`, checked by the proxy, and going back if a just-applied file fails.

    Once per process: `build_server` calls it before deciding the bind host,
    and `install` again when the app is built.
    """
    from . import entrypoint_setup

    if settings._entrypoint_prepared:
        ready: EntryConfig | None = settings._entrypoint_ready
        return ready
    deadline = entrypoint_setup.pending_deadline(settings)
    if deadline is not None and deadline <= entrypoint_setup._now():
        # agent#29: a pending setup whose recorded confirmation window already
        # elapsed (for example across a crash/restart loop) reverts immediately
        # on startup rather than granting a fresh window.
        entrypoint_setup.revert(settings, f"not confirmed before {deadline.isoformat()}")
        settings.entrypoint_config = settings._entrypoint_named
        return prepare(settings)
    try:
        config = resolve(settings)
        if config is not None:
            reason = entrypoint_setup.unavailable_reason(settings)
            if reason:
                raise EntryPointConfigError(
                    f"the HTTPS entry point at {settings.entrypoint_config} cannot run here: "
                    f"{reason} Remove {ENV_VARIABLE}."
                )
            try:
                validate_with_proxy(settings, config, entrypoint_setup.state_dir(settings))
            except ValueError as exc:
                raise EntryPointConfigError(
                    f"the HTTPS entry point configuration at {settings.entrypoint_config} "
                    f"cannot be used: {exc}. Fix it in Settings, Container access setup, or "
                    f"remove {ENV_VARIABLE} to go back to the direct ports."
                ) from exc
    except EntryPointConfigError as exc:
        if entrypoint_setup.pending(settings) is None:
            raise
        entrypoint_setup.revert(
            settings, f"the configuration applied from Settings did not start: {exc}"
        )
        settings.entrypoint_config = settings._entrypoint_named
        return prepare(settings)
    settings._entrypoint_prepared = True
    settings._entrypoint_ready = config
    if config is not None:
        settings._entrypoint_console_origin = config.console.origin
        settings._entrypoint_nodes = config.nodes is not None
        if config.nodes is not None:
            settings._entrypoint_nodes_origin = config.nodes.origin
            # Where the root reads the key its nodes name presents (J7a):
            # the proxy here, on loopback, unless an outside one holds it.
            settings._entrypoint_nodes_probe = (
                None if config.private_http else f"127.0.0.1:{config.listen_port}"
            )
        settings._entrypoint_console_direct = config.console_direct
    return config


_SETUP = "Settings, Container access setup"
_PLAIN = {
    "Content-Type": ["text/plain; charset=utf-8"],
    "X-Content-Type-Options": ["nosniff"],
    "Cache-Control": ["no-store"],
}


def _refusal(status: int, body: str) -> dict[str, Any]:
    """A refusal that says which check failed and what Eugene saw (agent #7).

    Plain text, never HTML: the host named in it is the caller's own header.
    It names only what the caller sent or is: never a trusted address, an
    allowed network or another hostname.
    """
    return {"handler": "static_response", "status_code": status, "headers": _PLAIN, "body": body}


def caddy_config(
    config: EntryConfig,
    directory: Path,
    token: str,
    ports: dict[str, int | None],
    install_leaf: tuple[Path, Path] | None = None,
) -> dict[str, Any]:
    """Generate structured configuration; never interpolate a Caddyfile or shell.

    `install_leaf` (LT2): with `internal_ca`, this node's leaf from the
    install CA, once it holds every name this setup answers for. Caddy then
    loads it as files instead of making its own CA, so a person trusts one
    CA, not two (`tls-for-clients.md` §5)."""
    routes: list[dict[str, Any]] = []
    address = config.nodes.host if config.nodes is not None and config.nodes.is_address else None
    if address and not config.private_http:
        # **Strict SNI, by route** (J7: a bare address for the nodes name).
        # A client sends no SNI for an address, and Caddy's server-wide check
        # would answer every such request 421. So the server check is off and
        # this route makes the same one, except for requests to that address
        # with no SNI: a TLS session made for one name is never used for
        # another, which is what the server check is for.
        routes.append(
            {
                "match": [
                    {
                        "expression": (
                            "{http.request.tls.server_name} != {http.request.host} && "
                            "!({http.request.tls.server_name} == '' && "
                            f"{{http.request.host}} == '{address}')"
                        )
                    }
                ],
                "handle": [
                    _refusal(
                        421,
                        "Eugene refused this request: the name its TLS connection was made "
                        "for is not the name it asks for.\n",
                    )
                ],
                "terminal": True,
            }
        )
    peer = "{http.request.remote.host}"
    visitor = "{http.vars.client_ip}" if config.proxy else peer

    if config.proxy:
        # A trusted hop is not itself a trusted user. In particular, missing
        # or invalid XFF must not fall back to the proxy's privileged LAN IP.
        # Each check has its own answer: the first live install could not
        # tell which of the three it was failing (2026-10-04).
        for refused, body in (
            (
                {"not": [{"remote_ip": {"ranges": config.proxy.addresses}}]},
                f"Eugene refused this request: it came from {peer}, which is not a proxy "
                f"Eugene trusts. If that is your reverse proxy, enter {peer} as its address "
                f"in {_SETUP}.\n",
            ),
            (
                {"client_ip": {"ranges": config.proxy.addresses}},
                f"Eugene refused this request: your proxy at {peer} did not say who the "
                "visitor is. It must add the visitor's address to X-Forwarded-For.\n",
            ),
            (
                {"not": [{"expression": "{http.request.header.X-Forwarded-Proto} == 'https'"}]},
                f"Eugene refused this request: your proxy at {peer} did not mark it as HTTPS "
                "(X-Forwarded-Proto: https), and Eugene is only served over HTTPS. Behind "
                "Cloudflare, set SSL/TLS to Full or Full (strict).\n",
            ),
        ):
            routes.append({"match": [refused], "handle": [_refusal(403, body)], "terminal": True})

    def route(
        service: Service,
        target: str,
        paths: list[str] | None = None,
        *,
        strip_prefix: str | None = None,
    ) -> None:
        match: dict[str, Any] = {
            "host": [service.host],
            "client_ip" if config.proxy else "remote_ip": {"ranges": service.networks},
        }
        if paths:
            match["path"] = paths
        port = ports.get(target)
        handlers: list[dict[str, Any]]
        if port is None:
            handlers = [
                {
                    "handler": "static_response",
                    "status_code": 503,
                    "body": "This service is unavailable. Open Eugene to update or start it.",
                }
            ]
        else:
            if not 1 <= port <= 65535 or port == config.listen_port:
                raise ValueError("invalid local upstream port")
            headers = {"Host": [urlsplit(service.origin).netloc]}
            if target == "agent":
                headers[TOKEN_HEADER] = [token]
                headers[CLIENT_HEADER] = [
                    "{http.vars.client_ip}" if config.proxy else "{http.request.remote.host}"
                ]
            # Caddy applies delete after set. Metadata we replace must not
            # also be deleted; Set replaces every caller-supplied value.
            remove = [name for name in STRIP_HEADERS if name not in headers]
            handlers = [
                {"handler": "request_body", "max_size": 32 * 1024 * 1024},
                {
                    "handler": "reverse_proxy",
                    "upstreams": [{"dial": f"127.0.0.1:{port}"}],
                    "headers": {"request": {"delete": remove, "set": headers}},
                    "transport": {"protocol": "http", "dial_timeout": "5s"},
                    "flush_interval": -1,
                },
            ]
        if strip_prefix:
            # API bytes share the console origin, so they must never execute as
            # a browser document, even if an upstream returns HTML or SVG.
            handlers = [
                {
                    "handler": "headers",
                    "response": {
                        "set": {
                            "Content-Security-Policy": [
                                "default-src 'none'; frame-ancestors 'none'; sandbox"
                            ],
                            "X-Content-Type-Options": ["nosniff"],
                        }
                    },
                },
                {"handler": "rewrite", "strip_path_prefix": strip_prefix},
                *handlers,
            ]
        routes.append({"match": [match], "handle": handlers, "terminal": True})

    # Public sign-in does not grant access to the adjacent console/API routes.
    sign_in = config.console.model_copy(update={"networks": config.workbench.networks})
    route(sign_in, "agent", ["/oidc/*"])
    if config.inference_on_console:
        inference = config.console.model_copy(
            update={"networks": config.inference_on_console.networks}
        )
        route(
            inference,
            "gateway",
            ["/inference" + path for path in _INFERENCE_PATHS],
            strip_prefix="/inference",
        )
        routes.append(
            {
                "match": [
                    {
                        "host": [config.console.host],
                        "path": ["/inference/v1", "/inference/v1/*"],
                        "not": [
                            {
                                "client_ip" if config.proxy else "remote_ip": {
                                    "ranges": config.inference_on_console.networks,
                                }
                            }
                        ],
                    }
                ],
                "handle": [
                    _refusal(403, f"The model API does not allow requests from {visitor}.\n")
                ],
                "terminal": True,
            }
        )
    # Reserve the API namespace, even when disabled. The /inference/ page
    # belongs to the existing console and must retain its own access policy. A refused API request
    # cannot fall through to the console's less restrictive network policy.
    routes.append(
        {
            "match": [
                {"host": [config.console.host], "path": ["/inference/v1", "/inference/v1/*"]}
            ],
            "handle": [
                _refusal(
                    403,
                    (
                        "This path is not a model API endpoint.\n"
                        if config.inference_on_console
                        else "The model API is disabled in Container access setup.\n"
                    ),
                )
            ],
            "terminal": True,
        }
    )
    if config.console_direct:
        # The console is on its own port; its name signs people in to
        # Workbench and says where the console is, and nothing else.
        routes.append(
            {
                "match": [{"host": [config.console.host]}],
                "handle": [
                    _refusal(
                        403,
                        "Eugene's console is not served on {http.request.host}: it stays on "
                        "its own port on your network. This name is only for signing in to "
                        "Workbench.\n",
                    )
                ],
                "terminal": True,
            }
        )
    else:
        route(config.console, "agent")
    route(config.workbench, "workbench")
    if config.inference:
        route(config.inference, "gateway", _INFERENCE_PATHS)
    if config.nodes:
        route(config.nodes, "control")
        if config.public_sites:
            routes.extend(_public_node_routes(config, ports.get("control")))
    # Refuse known but disallowed hosts/paths; never a catch-all upstream.
    # Through Cloudflare every visitor arrives as a Cloudflare address, so a
    # name for your own network refuses you even at home: say so, by name.
    known = [s.host for s in config.services()]
    routes.append(
        {
            "match": [{"host": known, "header": {"Cf-Ray": ["*"]}}],
            "handle": [
                _refusal(
                    403,
                    "Eugene refused this request: it came through Cloudflare, so Eugene sees "
                    f"Cloudflare's address ({visitor}), not yours, and "
                    "{http.request.host} only answers the networks set for it. To reach it "
                    "from home, point {http.request.host} at your own proxy in your local DNS, "
                    "so the request skips Cloudflare.\n",
                )
            ],
            "terminal": True,
        }
    )
    routes.append(
        {
            "match": [{"host": known}],
            "handle": [
                _refusal(
                    403,
                    "Eugene refused this request: {http.request.host} does not answer "
                    f"{visitor} for this address. Each name answers only the networks, and "
                    f"for inference only the paths, set for it in {_SETUP}.\n",
                )
            ],
            "terminal": True,
        }
    )
    routes.append(
        {
            "handle": [
                _refusal(
                    421,
                    "Eugene is not set up to answer for {http.request.host}. The names it "
                    f"answers for are set in {_SETUP}.\n",
                )
            ]
        }
    )
    hosts = [s.host for s in config.services()]
    tls: dict[str, Any] = {}
    own_ca = config.internal_ca and install_leaf is None
    if config.internal_ca and install_leaf is not None:
        tls["certificates"] = {
            "load_files": [{"certificate": str(install_leaf[0]), "key": str(install_leaf[1])}]
        }
    elif config.internal_ca:
        tls["automation"] = {"policies": [{"subjects": hosts, "issuers": [{"module": "internal"}]}]}
    elif config.acme:
        authority = (
            "https://acme-staging-v02.api.letsencrypt.org/directory"
            if config.acme.staging
            else "https://acme-v02.api.letsencrypt.org/directory"
        )
        tls["automation"] = {
            "policies": [
                {
                    "subjects": hosts,
                    "issuers": [
                        {
                            "module": "acme",
                            "ca": authority,
                            "email": config.acme.email,
                            "challenges": {
                                "http": {"disabled": True},
                                "tls-alpn": {"alternate_port": config.listen_port},
                            },
                        }
                    ],
                }
            ]
        }
    elif not config.private_http:
        tls["certificates"] = {
            "load_files": [
                {
                    "certificate": str(config.certificate),
                    "key": str(config.private_key),
                }
            ]
        }
    document: dict[str, Any] = {
        "admin": {"listen": "unix/" + str(directory / "admin.sock"), "config": {"persist": False}},
        "storage": {"module": "file_system", "root": str(directory / "tls")},
        # HTTP error logs can include request URIs (OIDC codes/state). Keep
        # proxy lifecycle/TLS errors, without recording browser requests.
        "logging": {
            "logs": {
                "default": {
                    "level": "ERROR",
                    "exclude": ["http.log.access", "http.log.error"],
                }
            }
        },
        "apps": {
            "pki": {"certificate_authorities": {"local": {"install_trust": False}}},
            "tls": tls,
            "http": {
                "servers": {
                    "entry": {
                        "listen": [f":{config.listen_port}"],
                        "protocols": ["h1", "h2"],
                        "strict_sni_host": address is None,
                        "read_header_timeout": "10s",
                        "read_timeout": "60s",
                        "idle_timeout": "2m",
                        "max_header_bytes": 32768,
                        "automatic_https": {
                            "disable_redirects": True,
                            "disable_certificates": not (own_ca or config.acme),
                        },
                        "tls_connection_policies": _connection_policies(config, hosts),
                        "routes": routes,
                    }
                }
            },
        },
    }
    server = document["apps"]["http"]["servers"]["entry"]
    if config.proxy:
        server.update(
            {
                "trusted_proxies": {"source": "static", "ranges": config.proxy.addresses},
                "trusted_proxies_strict": 1,
                "client_ip_headers": ["X-Forwarded-For"],
            }
        )
    if config.private_http:
        server.pop("tls_connection_policies")
        server.pop("strict_sni_host")
        server["automatic_https"] = {"disable": True}
        server["protocols"] = ["h1"]
        document["apps"].pop("tls")
    if not own_ca:
        document["apps"].pop("pki")
    return document


def _public_node_routes(config: EntryConfig, port: int | None) -> list[dict[str, Any]]:
    """The node paths from any network, marked for the root; then a sentence.

    After the name's own networks, which keep the whole control API. Every
    other path on this name, from anywhere else, is refused here, and names
    where the console is (J3)."""
    assert config.nodes is not None
    nodes = config.nodes
    console = (
        "on its own port, on your network"
        if config.console_direct
        else f"at {config.console.origin}"
    )
    refusal = _refusal(
        403,
        f"This name serves machines only. Eugene's console is {console}.\n",
    )
    if port is None:
        handlers: list[dict[str, Any]] = [
            {
                "handler": "static_response",
                "status_code": 503,
                "body": "This service is unavailable. Open Eugene to update or start it.",
            }
        ]
    else:
        if not 1 <= port <= 65535 or port == config.listen_port:
            raise ValueError("invalid local upstream port")
        headers = {"Host": [urlsplit(nodes.origin).netloc], ENTRY_HEADER: [PUBLIC_SITES]}
        handlers = [
            {"handler": "request_body", "max_size": 1024 * 1024},
            {
                "handler": "reverse_proxy",
                "upstreams": [{"dial": f"127.0.0.1:{port}"}],
                "headers": {
                    "request": {
                        "delete": [name for name in STRIP_HEADERS if name not in headers],
                        "set": headers,
                    }
                },
                "transport": {"protocol": "http", "dial_timeout": "5s"},
                "flush_interval": -1,
            },
        ]
    return [
        {
            "match": [
                {"host": [nodes.host], "method": [method], "path": paths}
                for method, paths in PUBLIC_SITE_PATHS.items()
            ],
            "handle": handlers,
            "terminal": True,
        },
        {"match": [{"host": [nodes.host]}], "handle": [refusal], "terminal": True},
    ]


def _connection_policies(config: EntryConfig, hosts: list[str]) -> list[dict[str, Any]]:
    """By name; and for a nodes name that is a bare address (J7), the one a
    client sends no name for: TLS carries no address in SNI, so the
    certificate for that address is chosen by `default_sni`."""
    policies: list[dict[str, Any]] = [{"match": {"sni": hosts}}]
    if config.nodes is not None and config.nodes.is_address:
        policies.append({"default_sni": config.nodes.host})
    return policies


class ProxyMetadata:
    """Only this process's local proxy may supply client IP / HTTPS metadata."""

    def __init__(self, app: Any, *, config: EntryConfig, token: str) -> None:
        self.app, self.config, self.token = app, config, token

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = scope.get("headers", [])
            supplied = [v for k, v in headers if k.lower() == TOKEN_HEADER.encode()]
            clients = [v for k, v in headers if k.lower() == CLIENT_HEADER.encode()]
            peer = scope.get("client")
            trusted = False
            try:
                trusted = bool(
                    peer
                    and ipaddress.ip_address(peer[0]).is_loopback
                    and len(supplied) == 1
                    and len(clients) == 1
                    and hmac.compare_digest(supplied[0], self.token.encode())
                )
                if trusted:
                    address = str(ipaddress.ip_address(clients[0].decode("ascii")))
                    # `via_entrypoint`: an operator session on such a request
                    # confirms a configuration applied from Settings.
                    state = {**scope.get("state", {}), "via_entrypoint": True}
                    scope = dict(scope, scheme="https", client=(address, 0), state=state)
            except (ValueError, UnicodeError):
                trusted = False
            if supplied and not trusted:
                from starlette.responses import PlainTextResponse

                await PlainTextResponse("Invalid proxy metadata", status_code=403)(
                    scope, receive, send
                )
                return
            stripped = {name.lower().encode() for name in STRIP_HEADERS}
            scope = dict(scope, headers=[(k, v) for k, v in headers if k.lower() not in stripped])
        await self.app(scope, receive, send)


class EntryPoint:
    def __init__(self, app: Any, config: EntryConfig, directory: Path, token: str) -> None:
        self.app, self.config, self.directory, self.token = app, config, directory, token
        self.process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._admin: httpx.AsyncClient | None = None
        self._applied: dict[str, int | None] | None = None
        self._applied_certificates: str | None = None
        self._blocked_workbench = False
        if app.state.apps:
            app.state.apps.before_stop = self.before_stop
            app.state.apps.after_start = self.after_start

    def after_start(self, app_id: str) -> None:
        if app_id == "workbench":
            self._blocked_workbench = False

    async def before_stop(self, app_id: str) -> None:
        if app_id != "workbench":
            return
        # Remove the public route BEFORE replacing/removing the process. In
        # particular, rollback to an older app must never inherit its route
        # for even the short interval before the next compatibility probe.
        self._blocked_workbench = True
        async with self._lock:
            if self.process and self.process.returncode is None and self._admin:
                try:
                    current = self.ports()
                    answer = await self._admin.post(
                        "http://localhost/load",
                        json=caddy_config(
                            self.config,
                            self.directory,
                            self.token,
                            current,
                        ),
                    )
                    answer.raise_for_status()
                    self._applied = current
                except httpx.HTTPError:
                    log.error(
                        "Could not remove the app route; stopping the proxy "
                        "before replacing the app"
                    )
                    await self._stop()

    async def _stop(self) -> None:
        if self.process and self.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=10)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()
        self.process = None
        self._applied = None

    def ports(self) -> dict[str, int | None]:
        state = self.app.state.agent_state
        result: dict[str, int | None] = {
            "agent": int(self.app.state.settings.bind_port),
            "workbench": None,
            "control": None,
            "gateway": None,
        }
        for component in state.list_components():
            if component.spawn is not None and component.kind.value in ("control", "gateway"):
                # The topology chooses a port, never a destination host for this proxy.
                result[component.kind.value] = urlsplit(str(component.url)).port
        manager = self.app.state.apps
        if manager and not self._blocked_workbench:
            record = manager.store.get("workbench")
            if record and record.enabled and manager.supervisor.is_running("workbench"):
                result["workbench"] = record.port
        return result

    async def _sync(self, client: httpx.AsyncClient, backend: httpx.AsyncClient) -> None:
        from .child_env import child_environment

        current = self.ports()
        certificates = await asyncio.to_thread(self.certificate_fingerprint)
        if current["workbench"] is not None:
            # Older builds cannot enforce HTTPS origin isolation. Probe the
            # new process before publishing it after an update or rollback.
            try:
                health = await backend.get(f"http://127.0.0.1:{current['workbench']}/healthz")
                report = health.json() if health.status_code == 200 else {}
            except (httpx.HTTPError, ValueError):
                report = {}
            if not isinstance(report, dict):
                report = {}
            if (
                report.get("publicOrigin") != self.config.workbench.origin
                or report.get("originIsolation") != 1
            ):
                current["workbench"] = None
        document = caddy_config(
            self.config, self.directory, self.token, current, self.install_leaf()
        )
        if self.process is None or self.process.returncode is not None:
            path = self.directory / "caddy.json"
            write_private(path, json.dumps(document))
            self.process = await asyncio.create_subprocess_exec(
                self.app.state.settings.entrypoint_binary,
                "run",
                "--config",
                str(path),
                env=child_environment(),
            )
            self._applied = current
            self._applied_certificates = certificates
            log.info("HTTPS entry point starting on port %d", self.config.listen_port)
        elif self._applied != current or self._applied_certificates != certificates:
            answer = await client.post(
                "http://localhost/load",
                json=document,
                headers={"Cache-Control": "must-revalidate"},
            )
            answer.raise_for_status()
            self._applied = current
            self._applied_certificates = certificates
            log.info("HTTPS entry point updated its local service routes")

    def install_leaf(self) -> tuple[Path, Path] | None:
        """This node's leaf from the install CA, when `internal_ca` is chosen
        and the leaf holds every name this setup answers for (the owner's
        names, registered at the root when the setup was applied)."""
        if not self.config.internal_ca:
            return None
        tls = getattr(self.app.state, "client_tls", None)
        if tls is None or tls.held is None or tls.supplied is not None:
            return None
        names = {str(n).lower() for n in tls.held.get("names") or []}
        if not {s.host.lower() for s in self.config.services()} <= names:
            return None
        from .client_tls import CERT_FILE, KEY_FILE

        return tls.directory / CERT_FILE, tls.directory / KEY_FILE

    def certificate_fingerprint(self) -> str | None:
        files = (
            (self.config.certificate, self.config.private_key)
            if self.config.certificate and self.config.private_key
            else self.install_leaf()
        )
        if not files:
            return None
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.read_bytes())
        return digest.hexdigest()

    async def run(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)
        path = self.directory / "caddy.json"
        transport = httpx.AsyncHTTPTransport(uds=str(self.directory / "admin.sock"))
        async with (
            internal_client(transport=transport, timeout=5) as client,
            internal_client(timeout=2) as backend,
        ):
            self._admin = client
            try:
                while True:
                    try:
                        async with self._lock:
                            await self._sync(client, backend)
                    except (OSError, ValueError, httpx.HTTPError):
                        log.exception("HTTPS entry point unavailable; backend ports remain private")
                    await asyncio.sleep(2)
            finally:
                await self._stop()
                self._admin = None
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()


def _supported_os() -> bool:
    return os.name == "posix"


def install(app: Any) -> None:
    from . import entrypoint_setup

    settings = app.state.settings
    named = settings.entrypoint_config
    config = prepare(settings)
    if named is not None and config is None and settings._entrypoint_fallback:
        # `build_server` normally prepares first and says this itself; an app
        # built without it (the Windows service, tests) says it here.
        log.warning("%s", settings._entrypoint_fallback)
    app.state.entrypoint_config = config
    app.state.entrypoint_token = secrets.token_urlsafe(32) if config else None
    app.state.entrypoint_confirm_by = (
        entrypoint_setup.pending_deadline(settings) if config is not None else None
    )
    if config:
        if not _supported_os():
            raise ValueError("the managed HTTPS entry point is supported in Linux containers")
        # The local CA was provisioned by `prepare`, before children construct
        # their cached SSL contexts. All artifacts stay in this installation;
        # no OS trust is modified.
        from ._http import egress_ssl_context, ssl_context

        directory = entrypoint_setup.state_dir(settings)
        ca = (
            (directory / "tls/pki/authorities/local/root.crt")
            if config.internal_ca
            else config.trusted_ca
        )
        if ca:
            public_roots = Path(certifi.where()).read_bytes()
            existing = os.environ.get("SSL_CERT_FILE")
            bundle = directory / "ca-bundle.pem"
            if existing and Path(existing).resolve() != bundle.resolve():
                public_roots += b"\n" + Path(existing).read_bytes()
            write_private(bundle, public_roots + b"\n" + ca.read_bytes())
            os.environ["SSL_CERT_FILE"] = str(bundle)
            ssl_context().load_verify_locations(cafile=str(bundle))
            egress_ssl_context().load_verify_locations(cafile=str(bundle))
        app.add_middleware(ProxyMetadata, config=config, token=app.state.entrypoint_token)
