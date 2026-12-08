"""levin-phase-floor prompt 08 section 6, Gate X0 (the census agent): 06k's variant_loader.py (07d's census copy, a
record, not edited), changed only where marked "prompt 08": a second module may be installed, the parent's
``ComputeTargets/QuadSourceIntegral.py`` (08's code commit changes two production modules, so the K0 run "at the
parent" runs both of the parent's in h). ``install_qsi(path, sha256)`` must run before anything imports
``ComputeTargets``: it puts on ``sys.meta_path``, first, a finder that answers for the one name
``ComputeTargets.QuadSourceIntegral`` with a spec for the parent's file (``importlib.util.spec_from_file_location``) and
for no other name. The tree's package ``ComputeTargets`` is then imported as usual; its ``__init__``
(``from .QuadSourceIntegral import BesselPhaseProxy, QuadSourceIntegral``), and every other import of that module
(``rebuild.py``, ``harness.QSI_MOD``, ``ObjectFactories``), finds the parent's file through the finder, in the import
machinery's own order, so the package initialises exactly as it does from the tree. The tree's file is never executed
in the process. ``evidence_qsi()`` reports what was installed, for the worker's tree evidence. Nothing is written.
06k's text follows, unchanged.

levin-phase-floor prompt 06k section 1 ("The loading must be transparent"): load a variant of
``AdaptiveLevin/levin_quadrature.py`` in place of the tree's module, in this process. New in 06k.

``install(path, sha256)`` must run before anything imports ``AdaptiveLevin``. It executes the
variant file as the module ``AdaptiveLevin.levin_quadrature`` and registers it in ``sys.modules``,
then imports the package ``AdaptiveLevin`` from the tree, whose ``__init__``
(``from .levin_quadrature import adaptive_levin_sincos``) finds the registered module and binds the
variant's function; the package's attribute ``levin_quadrature`` is set to the variant too. Every
production import (``from AdaptiveLevin import adaptive_levin_sincos`` in
``ComputeTargets.QuadSourceIntegral`` and ``LiouvilleGreen.three_bessel_integrals``) and every
``importlib.import_module("AdaptiveLevin.levin_quadrature")`` then sees the variant, and every
wrapper the harness installs at a module attribute of it is seen by the variant's own functions,
which look those names up in their module's globals at call time. The tree's file is never
executed in the process. Nothing is written.

``evidence()`` reports what was installed, for the worker's tree evidence.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

MODULE = "AdaptiveLevin.levin_quadrature"
_STATE = {}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install(path, expected_sha256, name):
    path = Path(path).resolve()
    if MODULE in sys.modules or "AdaptiveLevin" in sys.modules:
        raise RuntimeError("variant_loader: AdaptiveLevin is already imported; the variant must be installed first")
    got = _sha256(path)
    if got != expected_sha256:
        raise RuntimeError(f"variant_loader: {path} has sha256 {got}, not {expected_sha256}")
    spec = importlib.util.spec_from_file_location(MODULE, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(MODULE, None)
        raise
    import AdaptiveLevin  # the tree's package; its __init__ binds the registered module's function

    AdaptiveLevin.levin_quadrature = module
    if AdaptiveLevin.adaptive_levin_sincos is not module.adaptive_levin_sincos:
        raise RuntimeError("variant_loader: AdaptiveLevin.adaptive_levin_sincos is not the variant's")
    _STATE.update(name=name, path=str(path), sha256=got, module=module, package_file=AdaptiveLevin.__file__)
    return module


def installed():
    return bool(_STATE)


def evidence():
    if not _STATE:
        return None
    import AdaptiveLevin

    m = sys.modules.get(MODULE)
    return {
        "name": _STATE["name"],
        "path": _STATE["path"],
        "sha256": _STATE["sha256"],
        "sha256_now": _sha256(_STATE["path"]),
        "sys_modules_is_variant": m is _STATE["module"],
        "module_file": getattr(m, "__file__", None),
        "package_file": _STATE["package_file"],
        "package_attribute_is_variant": getattr(AdaptiveLevin, "levin_quadrature", None) is _STATE["module"],
        "package_function_is_variants": AdaptiveLevin.adaptive_levin_sincos is _STATE["module"].adaptive_levin_sincos,
    }


# prompt 08: the parent's ComputeTargets/QuadSourceIntegral.py, installed by a meta-path finder for that one name
QSI_MODULE = "ComputeTargets.QuadSourceIntegral"  # prompt 08
_QSI_STATE = {}  # prompt 08


class _QSIFinder:  # prompt 08
    """A meta-path finder that answers only for ComputeTargets.QuadSourceIntegral, with the variant's file."""

    def __init__(self, path):
        self.path = str(path)
        self.n_found = 0

    def find_spec(self, fullname, path=None, target=None):
        if fullname != QSI_MODULE:
            return None
        self.n_found += 1
        return importlib.util.spec_from_file_location(QSI_MODULE, self.path)


def install_qsi(path, expected_sha256, name):  # prompt 08
    path = Path(path).resolve()
    if QSI_MODULE in sys.modules or "ComputeTargets" in sys.modules:
        raise RuntimeError("variant_loader: ComputeTargets is already imported; the QSI variant must be installed first")
    got = _sha256(path)
    if got != expected_sha256:
        raise RuntimeError(f"variant_loader: {path} has sha256 {got}, not {expected_sha256}")
    finder = _QSIFinder(path)
    sys.meta_path.insert(0, finder)
    _QSI_STATE.update(name=name, path=str(path), sha256=got, finder=finder)
    return finder


def evidence_qsi():  # prompt 08
    if not _QSI_STATE:
        return None
    import inspect

    import ComputeTargets

    m = sys.modules.get(QSI_MODULE)
    cls = getattr(ComputeTargets, "QuadSourceIntegral", None)
    return {
        "name": _QSI_STATE["name"],
        "path": _QSI_STATE["path"],
        "sha256": _QSI_STATE["sha256"],
        "sha256_now": _sha256(_QSI_STATE["path"]),
        "module_file": getattr(m, "__file__", None),
        "module_file_is_variant": m is not None and str(Path(m.__file__).resolve()) == _QSI_STATE["path"],
        "finder_first_on_meta_path": bool(sys.meta_path) and sys.meta_path[0] is _QSI_STATE["finder"],
        "finder_answered": _QSI_STATE["finder"].n_found,
        "package_class_from_variant": cls is not None and m is not None and cls is getattr(m, "QuadSourceIntegral", None)
        and str(Path(inspect.getfile(cls)).resolve()) == _QSI_STATE["path"],
        "package_file": ComputeTargets.__file__,
    }
