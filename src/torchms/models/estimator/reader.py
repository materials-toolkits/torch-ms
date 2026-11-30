"""Reading of pickled files of torch without importing their classes.

Some projects publish pickled Python objects, not only tensors: a whole model,
or a checkpoint with objects of other libraries, written by torch.save or
packaged by torch.package with the code of their classes. Unpickling them
normally imports these classes and can run code. Here every class which is
not a tensor or a container of the standard library is replaced by a
placeholder which only keeps what the pickle gives it.

Nothing of the file is executed: the unpickler only resolves the names of
ALLOWED, a pickle cannot call anything else, and the code a package carries is
never read.
"""

from __future__ import annotations

import codecs
import collections
import importlib
import io
import os
import pickle
import types
import zipfile
from typing import IO, Any

import numpy as np
import torch

# functions of torch which rebuild a tensor from its storage
_TORCH_UTILS = importlib.import_module("torch._utils")

# the only objects a pickle can create or call, besides placeholders
ALLOWED: dict[tuple[str, str], Any] = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): getattr(_TORCH_UTILS, "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"): getattr(_TORCH_UTILS, "_rebuild_parameter"),
    ("torch", "DoubleStorage"): torch.DoubleStorage,
    ("torch", "FloatStorage"): torch.FloatStorage,
    ("torch", "LongStorage"): torch.LongStorage,
    ("torch", "IntStorage"): torch.IntStorage,
    ("torch", "BoolStorage"): torch.BoolStorage,
    ("numpy", "dtype"): np.dtype,
    # bytes of a scalar of numpy, written as text by old pickles
    ("_codecs", "encode"): codecs.encode,
}


# containers of the standard library, under their name in old and new pickles
_BUILTINS: dict[str, Any] = {"object": object, "set": set, "frozenset": frozenset}


class Placeholder:
    """Stands for an object of a class which is not imported.

    Attributes:
        args: Arguments its class or its function was called with.
        state: State the pickle restored, the attributes of the object.
    """

    path = ""

    # the arguments are kept by __new__ too: a pickle creates the objects of
    # its NEWOBJ opcodes (subclasses of tuple...) without calling __init__
    def __new__(cls, *args: Any, **kwargs: Any) -> Placeholder:
        placeholder = super().__new__(cls)
        placeholder.args = args
        placeholder.kwargs = kwargs
        placeholder.state = None
        return placeholder

    def __init__(self, *args: Any, **kwargs: Any):
        self.args = args
        self.kwargs = kwargs
        self.state: Any = None

    def __setstate__(self, state: Any) -> None:
        self.state = state

    def attributes(self) -> dict[str, Any]:
        """Attributes of the object, empty if its state is not a dictionary."""
        return self.state if isinstance(self.state, dict) else {}


def _numpy_scalar(dtype: np.dtype, data: bytes) -> Any:
    """Scalar of numpy from its bytes, as numpy pickles it."""
    return np.frombuffer(data, dtype=dtype)[0].item()


def _reconstructor(cls: type, base: type, state: Any) -> Any:
    """Object created without calling its constructor, as copyreg does."""
    del base, state
    return object.__new__(cls)


class Unpickler(pickle.Unpickler):
    """Unpickler which never imports: unknown names become placeholders."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in ALLOWED:
            return ALLOWED[(module, name)]
        if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            if name == "scalar":
                return _numpy_scalar
        if (module, name) == ("copyreg", "_reconstructor"):
            return _reconstructor
        if module in ("builtins", "__builtin__") and name in _BUILTINS:
            return _BUILTINS[name]

        return type(name, (Placeholder,), {"path": f"{module}.{name}"})


def _load(file: Any, **kwargs: Any) -> Any:
    """Unpickle an object with placeholders."""
    return Unpickler(file, **kwargs).load()


# given to torch.load in place of the module pickle
_PICKLE = types.SimpleNamespace(__name__="pickle", Unpickler=Unpickler, load=_load)


def read_pickle(file_name: str | os.PathLike | IO[bytes]) -> Any:
    """Read a file written by torch.save without importing any class.

    For the files which torch.load refuses with weights_only=True: checkpoints
    with objects of other libraries next to their tensors.

    Args:
        file_name: File written by torch.save, or an open file of its bytes.

    Returns:
        What the file holds, with tensors and containers as they are and a
        Placeholder in place of every other object.
    """
    return torch.load(
        file_name,
        map_location="cpu",
        pickle_module=_PICKLE,
        weights_only=False,
    )


# dtype of the storages a pickle names, by class
_STORAGE_DTYPES: dict[str, torch.dtype] = {
    "DoubleStorage": torch.float64,
    "FloatStorage": torch.float32,
    "HalfStorage": torch.float16,
    "BFloat16Storage": torch.bfloat16,
    "LongStorage": torch.int64,
    "IntStorage": torch.int32,
    "ShortStorage": torch.int16,
    "CharStorage": torch.int8,
    "ByteStorage": torch.uint8,
    "BoolStorage": torch.bool,
}


class _PackageUnpickler(Unpickler):
    """Unpickler of a pickle of torch.package, its storages read from the archive."""

    def __init__(self, file: IO[bytes], archive: zipfile.ZipFile, root: str):
        super().__init__(file)
        self.archive = archive
        self.root = root
        self.storages: dict[str, torch.storage.TypedStorage] = {}

    def persistent_load(self, pid: Any) -> Any:
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"unknown persistent id {pid!r}")
        _, storage_type, key, _, _ = pid
        dtype = _STORAGE_DTYPES.get(getattr(storage_type, "__name__", ""))
        if dtype is None:
            raise pickle.UnpicklingError(f"unknown storage {storage_type!r}")

        key = str(key)
        if key not in self.storages:
            data = self.archive.read(f"{self.root}/.data/{key}.storage")
            untyped = (
                torch.UntypedStorage.from_buffer(data, dtype=torch.uint8)
                if data
                else torch.UntypedStorage(0)
            )
            self.storages[key] = torch.storage.TypedStorage(
                wrap_storage=untyped, dtype=dtype, _internal=True
            )
        return self.storages[key]


def read_package(file_name: str | os.PathLike | IO[bytes], member: str) -> Any:
    """Read a pickle of an archive of torch.package without importing any class.

    An archive of torch.package holds pickles, the code of their classes and
    the storages of their tensors (".data/<key>.storage"). The code is not
    read: the classes become placeholders, as in read_pickle.

    Args:
        file_name: The archive, a zip file, or an open file of its bytes.
        member: Path of the pickle in the archive, without the directory all
            its files are in: "model/eager_model.pkl".

    Returns:
        What the pickle holds, with tensors and containers as they are and a
        Placeholder in place of every other object.

    Raises:
        pickle.UnpicklingError: If the archive is not one of torch.package.
    """
    with zipfile.ZipFile(file_name) as archive:
        root = _package_root(archive)
        content = _package_read(archive, root, member)

        return _PackageUnpickler(io.BytesIO(content), archive, root).load()


def package_member(file_name: str | os.PathLike | IO[bytes], member: str) -> bytes:
    """Content of a file of an archive of torch.package: its metadata, say.

    Args:
        file_name: The archive, a zip file, or an open file of its bytes.
        member: Path of the file in the archive, without the directory all
            its files are in.

    Raises:
        pickle.UnpicklingError: If the archive is not one of torch.package or
            has no such file.
    """
    with zipfile.ZipFile(file_name) as archive:
        return _package_read(archive, _package_root(archive), member)


def _package_root(archive: zipfile.ZipFile) -> str:
    """Directory all the files of an archive of torch.package are in."""
    roots = {name.split("/", 1)[0] for name in archive.namelist()}
    if len(roots) != 1:
        raise pickle.UnpicklingError("not an archive of torch.package")
    return roots.pop()


def _package_read(archive: zipfile.ZipFile, root: str, member: str) -> bytes:
    try:
        return archive.read(f"{root}/{member}")
    except KeyError as e:
        raise pickle.UnpicklingError(f"the archive has no {member}") from e


def module_tensors(
    module: Placeholder,
) -> tuple[dict[str, torch.Tensor], dict[str, Placeholder]]:
    """Tensors and submodules of the placeholder of a pickled torch module.

    Args:
        module: Placeholder of a module, from read_pickle or read_package.

    Returns:
        Parameters and persistent buffers of the module, with their names in
        its state dict, and placeholders of its modules by name ("" for the
        module), which hold their other attributes.

    Raises:
        pickle.UnpicklingError: If the object is not a pickled torch module.
    """
    if not isinstance(module, Placeholder) or "_modules" not in module.attributes():
        raise pickle.UnpicklingError("not a pickled torch module")

    tensors: dict[str, torch.Tensor] = {}
    modules: dict[str, Placeholder] = {}
    _collect(module, "", tensors, modules)

    return tensors, modules


def _collect(
    module: Placeholder,
    prefix: str,
    tensors: dict[str, torch.Tensor],
    modules: dict[str, Placeholder],
) -> None:
    """Tensors and submodules of a placeholder of a torch module, recursively."""
    attributes = module.attributes()
    modules[prefix.rstrip(".")] = module

    for name, parameter in attributes.get("_parameters", {}).items():
        if isinstance(parameter, torch.Tensor):
            tensors[prefix + name] = parameter.detach()

    skipped = attributes.get("_non_persistent_buffers_set", set())
    for name, buffer in attributes.get("_buffers", {}).items():
        if isinstance(buffer, torch.Tensor) and name not in skipped:
            tensors[prefix + name] = buffer

    for name, child in attributes.get("_modules", {}).items():
        if isinstance(child, Placeholder):
            _collect(child, f"{prefix}{name}.", tensors, modules)
