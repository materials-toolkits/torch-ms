"""Reading of the weights of MACE without mace.

mace publishes its models as pickled Python objects: the whole model, not its
tensors. Unpickling normally imports the classes of mace and e3nn. The file is
read with placeholders in place of these classes, see
torchms.models.estimator.reader. The tensors of the model are then collected
from the placeholders, with the names they have in the state dict of mace.
"""

from __future__ import annotations

import os
import pickle

import torch

from torchms.models.estimator.reader import Placeholder, module_tensors, read_pickle


def read_model(
    file_name: str | os.PathLike,
) -> tuple[dict[str, torch.Tensor], dict[str, Placeholder]]:
    """Read a pickled torch model without importing its classes.

    Args:
        file_name: File written by torch.save(model).

    Returns:
        Parameters and buffers of the model, with their names in its state
        dict, and placeholders of its modules by name ("" for the model),
        which hold their other attributes.

    Raises:
        pickle.UnpicklingError: If the file is not a pickled torch module.
    """
    try:
        return module_tensors(read_pickle(file_name))
    except pickle.UnpicklingError as e:
        raise pickle.UnpicklingError(f"{file_name} is {e}") from e
