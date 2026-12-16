"""pycovar: 4D covariance (generalized indirect covariance) of two NMRPipe 3D
spectra that share one dimension.

    import pycovar
    a, b = pycovar.load_pair("hcch.pipe")          # one file: self-covariance
    result = pycovar.covariance_4D(a, b, downsample=2)
    pycovar.write_4D(result, "out/4D.pipe")

Importing this package does no I/O and configures no logging.
"""
from .axes import (Alignment, AxisError, AxisInfo, Issue, ShapeMismatchError,
                   check_pair, describe_axes, hz_per_point, propose_axes,
                   shared_alignment)
from .core import Covariance4D, covariance_4D, default_labels, write_4D
from .io import Spectrum, align_shared, load_pair, read_spectrum

__version__ = "0.1.0"

__all__ = ["Alignment", "AxisError", "AxisInfo", "Covariance4D", "Issue",
           "ShapeMismatchError", "Spectrum", "align_shared", "check_pair",
           "covariance_4D", "default_labels", "describe_axes", "hz_per_point",
           "load_pair", "propose_axes", "read_spectrum", "shared_alignment",
           "write_4D"]
