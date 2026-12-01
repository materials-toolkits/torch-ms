# pylint: disable=line-too-long
"""The optional dependencies of torchms, installed with its extras.

The rest of the library works without them; what needs one imports it with
import_extra, which raises MissingExtraError when it is not installed, naming
what needs it, the extra which installs it and, if there is one, a way which
does not need it:

>>> print(missing_extra("ase", "ase", "the ASE calculator"))
the ASE calculator needs ase, an optional dependency of torchms which is not installed.
Install torchms with its extra "ase":
<BLANKLINE>
    uv add "torchms[ase] @ git+https://github.com/materials-toolkits/torch-ms.git"
    pip install "torchms[ase] @ git+https://github.com/materials-toolkits/torch-ms.git"
<BLANKLINE>
or, in a clone of torchms, uv sync --extra ase.
"""

from __future__ import annotations

import importlib
from types import ModuleType

# where torchms is installed from: it is not on PyPI yet
REPOSITORY = "git+https://github.com/materials-toolkits/torch-ms.git"


class MissingExtraError(ModuleNotFoundError):
    """An optional dependency of torchms is not installed.

    A ModuleNotFoundError, so that code catching the one of the import still
    catches it.
    """


def missing_extra(
    package: str, extra: str, feature: str, alternative: str | None = None
) -> MissingExtraError:
    """The error raised when an optional dependency is not installed.

    Raise it from the ModuleNotFoundError of the import, so that the failed
    import stays in the traceback:

        try:
            from ase import Atoms
        except ModuleNotFoundError as error:
            raise missing_extra("ase", "ase", "the ASE calculator") from error

    Args:
        package: The name of the dependency, as imported.
        extra: The extra of torchms which installs it (pyproject.toml).
        feature: What needs it, as the subject of the message.
        alternative: A way of doing without it, a sentence, if there is one.
    """
    message = (
        f"{feature} needs {package}, an optional dependency of torchms which is "
        f'not installed.\nInstall torchms with its extra "{extra}":\n\n'
        f'    uv add "torchms[{extra}] @ {REPOSITORY}"\n'
        f'    pip install "torchms[{extra}] @ {REPOSITORY}"\n\n'
        f"or, in a clone of torchms, uv sync --extra {extra}."
    )
    if alternative is not None:
        message += f"\n\n{alternative}"
    return MissingExtraError(message, name=package)


def import_extra(
    package: str, extra: str, feature: str, alternative: str | None = None
) -> ModuleType:
    """Import an optional dependency, or raise the error of missing_extra.

    >>> hub = import_extra("huggingface_hub", "hub", "the download")
    >>> callable(hub.hf_hub_download)
    True

    Args:
        package: The name of the dependency, as imported.
        extra: The extra of torchms which installs it (pyproject.toml).
        feature: What needs it, as the subject of the message.
        alternative: A way of doing without it, a sentence, if there is one.
    """
    try:
        return importlib.import_module(package)
    except ModuleNotFoundError as error:
        if error.name != package:
            # a dependency of the package is missing, not the package
            raise
        raise missing_extra(package, extra, feature, alternative) from error
