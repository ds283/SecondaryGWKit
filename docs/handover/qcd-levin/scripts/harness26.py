"""handover prompt 26: the Ray-free stand-ins, a successor of levin-phase-floor 07d's harness.py
(docs/levin-phase-floor/07d/refs7/scripts/harness.py, itself 06's through 06g's, a record, not edited), carried as
levin-phase-floor 09's worker used it. Kept: a real ``datastorekit`` ``ShardedPool(read_only=True)`` on
``StoreFixtures.standin_pool``'s in-process actors (every file opened ``mode=ro``), ``ray.put`` and ``ray.get``
stood in with ``ray.cloudpickle`` copies as Ray's object store makes them, the compute tasks run in-process, and the
lru_cache-aware pickler for captured calls. Changed: the pool's ``job_name`` (stored, never read) and the version
label, read from main.py's source rather than a constant. Ray is never initialised; every substitution is a
``unittest.mock.patch`` scoped by ``standin_ray()``. Nothing here writes to a store."""

import ast
import contextlib
import functools
import importlib
import io
from pathlib import Path
from unittest import mock

import ray
import ray.cloudpickle as cloudpickle

import StoreFixtures.standin_pool as standin_pool_mod
from StoreFixtures.standin_pool import StandinCluster, StandinRef

sp_mod = importlib.import_module("datastorekit.SQL.ShardedPool")
QSI_MOD = importlib.import_module("ComputeTargets.QuadSourceIntegral")
QS_MOD = importlib.import_module("ComputeTargets.QuadSource")
GKS_MOD = importlib.import_module("ComputeTargets.GkSource")
GPD_MOD = importlib.import_module("ComputeTargets.GkSourcePolicyData")

MAIN_PY = Path(__file__).resolve().parents[3] / "main.py"


def _main_version_label():
    tree = ast.parse(MAIN_PY.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "VERSION_LABEL" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("main.py has no VERSION_LABEL")


VERSION_LABEL = _main_version_label()


class CloudpickleRef(StandinRef):
    def __init__(self, result=None, error=None):
        self._error = error
        self._result = cloudpickle.dumps(result) if error is None else None

    def get(self):
        if self._error is not None:
            raise self._error
        return cloudpickle.loads(self._result)


def standin_put(obj, *args, **kwargs):
    return CloudpickleRef(result=obj)


def _ray_copy(x):
    return cloudpickle.loads(cloudpickle.dumps(x))


class _StandinRemoteFunction:
    def __init__(self, remote_function):
        self._function = remote_function._function

    def remote(self, *args, **kwargs):
        try:
            result = self._function(*_ray_copy(args), **_ray_copy(kwargs))
        except Exception as e:
            return CloudpickleRef(error=e)
        return CloudpickleRef(result=result)


def standin_wait(refs, *args, **kwargs):
    refs = list(refs)
    return refs, []


@contextlib.contextmanager
def standin_ray():
    if ray.is_initialized():
        raise RuntimeError("harness26: Ray is initialised")
    cluster = StandinCluster()
    with cluster.active(), mock.patch.object(standin_pool_mod, "StandinRef", CloudpickleRef), mock.patch.object(
        standin_pool_mod, "_copy", _ray_copy
    ), mock.patch.object(ray, "put", standin_put), mock.patch.object(ray, "wait", standin_wait), mock.patch.object(
        QSI_MOD, "compute_QuadSource_integral", _StandinRemoteFunction(QSI_MOD.compute_QuadSource_integral)
    ), mock.patch.object(
        GKS_MOD, "assemble_GkSource_values", _StandinRemoteFunction(GKS_MOD.assemble_GkSource_values)
    ), mock.patch.object(
        GPD_MOD, "apply_GkSource_policy", _StandinRemoteFunction(GPD_MOD.apply_GkSource_policy)
    ):
        yield cluster
    if ray.is_initialized():
        raise RuntimeError("harness26: Ray was initialised during the run")


def open_readonly_pool(primary: Path, cluster: StandinCluster, timeout: int = 60):
    from config.datastore import factories
    from config.sharding import (
        read_table_config,
        replicated_tables,
        shard_key_type,
        shard_key_wavenumber_store_id,
        sharded_tables,
    )

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        pool = sp_mod.ShardedPool(
            version_label=VERSION_LABEL,
            db_name=str(primary),
            ShardKeyType=shard_key_type,
            ShardKeyStoreIdGetter=shard_key_wavenumber_store_id,
            replicated_tables=replicated_tables,
            sharded_tables=sharded_tables,
            timeout=timeout,
            profile_agent=None,
            job_name="handover-26",
            read_only=True,
            read_table_config=read_table_config,
            factories=factories,
        )
    cluster.pool = pool
    return pool, out.getvalue()


def close_pool(pool, cluster: StandinCluster):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        pool.__exit__(None, None, None)
    cluster.pool = None
    return out.getvalue()


def _rebuild_lru_cache(wrapped, maxsize, typed):
    return functools.lru_cache(maxsize=maxsize, typed=typed)(wrapped)


class _GroupPickler(cloudpickle.Pickler):
    def reducer_override(self, obj):
        if isinstance(obj, functools._lru_cache_wrapper) and "<locals>" in getattr(obj, "__qualname__", ""):
            params = obj.cache_parameters()
            return _rebuild_lru_cache, (obj.__wrapped__, params["maxsize"], params["typed"])
        return super().reducer_override(obj)


def dump_record(record, path):
    with open(path, "wb") as f:
        _GroupPickler(f, protocol=5).dump(record)


def load_record(path):
    """Unpickle a captured call. ``TkSourceSegment.__getattr__`` forwards every attribute it does not define to
    ``self._parent``; while pickle restores an instance its ``__dict__`` is still empty, so the lookup of
    ``_parent`` (or of ``__setstate__``) recurses without end. Production never pickles a segment (it is built inside
    the worker), so for the load only, and in this process only, a guard raises AttributeError for ``_parent`` and
    dunder names; the class's own ``__getattr__`` is restored before this returns, so nothing evaluated afterwards
    sees the guard."""
    from ComputeTargets.TkSourceFunctions import TkSourceSegment

    original = TkSourceSegment.__dict__["__getattr__"]

    def guarded(self, name):
        if name == "_parent" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return original(self, name)

    with mock.patch.object(TkSourceSegment, "__getattr__", guarded):
        with open(path, "rb") as f:
            rec = cloudpickle.load(f)
    assert TkSourceSegment.__dict__["__getattr__"] is original
    return rec
