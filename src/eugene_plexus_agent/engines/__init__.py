"""Engine adapters: the registry of engines this agent can start.

`EngineKind` is a closed enum in the contract for exactly this reason —
an engine is supported when an adapter exists here and not otherwise, so
the enum and this table are two views of the same fact.
"""

from __future__ import annotations

from collections.abc import Callable

from .._generated.models import EngineKind
from .base import (
    DiscoveredBinary,
    EngineAdapter,
    EngineUnavailableError,
    Loading,
    NotAnswering,
    Readiness,
    Ready,
    default_model_alias,
    interpret_readiness,
)
from .kev import KevAdapter
from .llama_cpp import LlamaCppAdapter
from .mlx import MlxAdapter
from .sd_cpp import SdCppAdapter
from .strata import StrataAdapter
from .vllm import VllmAdapter

AdapterFactory = Callable[[], EngineAdapter]

_REGISTRY: dict[EngineKind, AdapterFactory] = {}
ADAPTERS: dict[EngineKind, EngineAdapter] = {}


def register_engine(kind: EngineKind, factory: AdapterFactory) -> AdapterFactory:
    """Register an adapter factory for `kind`.

    Raises ValueError on duplicate registration so two adapters can never
    silently shadow each other for the same `EngineKind`.
    """
    if kind in _REGISTRY:
        raise ValueError(f"engine adapter already registered for {kind.value!r}")
    _REGISTRY[kind] = factory
    ADAPTERS[kind] = factory()
    return factory


for _kind, _factory in (
    (EngineKind.llama_cpp, LlamaCppAdapter),
    (EngineKind.vllm, VllmAdapter),
    (EngineKind.mlx, MlxAdapter),
    (EngineKind.kev, KevAdapter),
    (EngineKind.strata, StrataAdapter),
    (EngineKind.sd_cpp, SdCppAdapter),
):
    register_engine(_kind, _factory)


def adapter_for(kind: EngineKind) -> EngineAdapter | None:
    """The adapter for one engine kind, or None if unsupported here.

    None is possible even though `EngineKind` is closed: a topology
    written by a newer agent can name a kind this build doesn't
    implement.
    """
    adapter = ADAPTERS.get(kind)
    if adapter is None and kind in _REGISTRY:
        adapter = _REGISTRY[kind]()
        ADAPTERS[kind] = adapter
    return adapter


__all__ = [
    "ADAPTERS",
    "AdapterFactory",
    "DiscoveredBinary",
    "EngineAdapter",
    "EngineUnavailableError",
    "KevAdapter",
    "LlamaCppAdapter",
    "Loading",
    "MlxAdapter",
    "NotAnswering",
    "Readiness",
    "Ready",
    "SdCppAdapter",
    "StrataAdapter",
    "VllmAdapter",
    "adapter_for",
    "default_model_alias",
    "interpret_readiness",
    "register_engine",
]
