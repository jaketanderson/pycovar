"""Axis bookkeeping for NMRPipe 3D spectra: what each array axis is, which
one is the shared (covaried) dimension, and whether a pair of spectra can be
covaried. No I/O and no prompting here.
"""
import re
from dataclasses import dataclass

import numpy as np


class AxisError(ValueError):
    """The axes of a spectrum (or pair) cannot be used as given."""


class ShapeMismatchError(AxisError):
    """The shared dimensions of two spectra do not have the same size."""


@dataclass(frozen=True)
class AxisInfo:
    index: int      # position in the array as read (before any permutation)
    block: str      # header block describing it, e.g. "FDF2"
    label: str
    size: int       # points; complex points count once
    sw: float
    obs: float
    orig: float
    car: float
    complex: bool   # header says complex (quad flag != 1)


@dataclass(frozen=True)
class Issue:
    severity: str   # "fatal", "warn", "ask" or "note"; see check_pair
    message: str


def describe_axes(dic, arr):
    """One AxisInfo per array axis of a 3D NMRPipe array.

    Array axis a is described by header block FDF{FDDIMORDER[2 - a]}. If the
    array is real-typed but the header says an axis is complex, the points
    are stored interleaved (real, imaginary) and the stored length is twice
    the size reported here. If nmrglue already returned a complex array, the
    stored length is the size.
    """
    if arr.ndim != 3:
        raise AxisError(f"Only 3D spectra are supported, got {arr.ndim}D")
    axes = []
    for a in range(3):
        block = "FDF%d" % int(dic["FDDIMORDER"][2 - a])
        is_complex = dic[block + "QUADFLAG"] != 1.0
        size = arr.shape[a]
        if is_complex and not np.iscomplexobj(arr):
            if size % 2:
                raise AxisError(f"Axis {a} ({block}) is flagged complex but has "
                                f"an odd number of points ({size})")
            size //= 2
        axes.append(AxisInfo(a, block, str(dic[block + "LABEL"]), size,
                             float(dic[block + "SW"]), float(dic[block + "OBS"]),
                             float(dic[block + "ORIG"]), float(dic[block + "CAR"]),
                             is_complex))
    return axes


def shared_index(axes):
    """Array index of the acquisition dimension (header block FDF2).

    By NMRPipe convention FDF2 is the direct dimension whatever order the
    data is stored in. (The first entry of FDDIMORDER is not: for a
    transposed file it can be an indirect dimension.)
    """
    for ax in axes:
        if ax.block == "FDF2":
            return ax.index
    raise AxisError("No FDF2 block found")


def propose_axes(axes, shared=None):
    """Permutation putting the shared axis last.

    The other two axes follow in reversed array order (NMRPipe's fastest
    dimension first), so a spectrum read as (1H, 13C, 1Hy) gives (2, 1, 0).
    """
    k = shared_index(axes) if shared is None else shared
    return tuple([a for a in (2, 1, 0) if a != k] + [k])


def validate_permutation(perm):
    perm = tuple(int(p) for p in perm)
    if sorted(perm) != [0, 1, 2]:
        raise AxisError(f"{perm} is not a permutation of the axes (0, 1, 2)")
    return perm


def parse_permutation(text):
    """'2,1,0' (or '2 1 0') -> (2, 1, 0)."""
    try:
        return validate_permutation(re.split(r"[,\s]+", text.strip()))
    except ValueError:
        raise AxisError(f"Cannot read {text!r} as an axis permutation, "
                        "e.g. 2,1,0") from None


def nucleus(label):
    """'1Hy' -> '1H', '13C' -> '13C', '15N' -> '15N' (best effort)."""
    m = re.match(r"\d*[A-Za-z]", label)
    return m.group(0) if m else label


def hz_per_point(ax):
    """Spectral width per point, as showhdr -verb reports it (Hz/POINT)."""
    return ax.sw / ax.size


def point_ppm(ax, i):
    """ppm of point i (0-based, stored order; point 0 is the highest ppm).

    NMRPipe puts the last point at ORIG and the first at ORIG + SW - SW/N
    (checked against PPM FIRST / PPM LAST of showhdr -verb).
    """
    return (ax.orig + hz_per_point(ax) * (ax.size - 1 - np.asarray(i))) / ax.obs


@dataclass(frozen=True)
class Alignment:
    """Which points of the two shared dimensions are covaried together."""
    slice_a: slice
    slice_b: slice
    n: int               # points kept (the same in A and B)
    drift: float         # slip of B's grid against A's across the overlap, in points
    misalignment: float  # worst ppm difference of paired points, in A's points


def _pairing(sa, sb):
    """Pair the points of shared axes sa and sb by frequency.

    Returns (offset, j0, n, drift, misalignment, fraction): B point j is
    paired with A point j + offset for j in [j0, j0 + n). drift is how far
    B's grid slips against A's from one end of the overlap to the other, in
    A's points (n x the Hz/point difference, when OBS is the same);
    misalignment is the worst ppm difference of a pair, in A's points;
    fraction is how far the grids are from coinciding at the middle of the
    overlap (0 to 0.5 points).
    """
    step = hz_per_point(sa) / sa.obs  # ppm per point of A

    def d(j):  # where B point j falls on A's point axis, minus j
        return float(point_ppm(sa, 0) - point_ppm(sb, j)) / step - j

    def overlap(offset):
        j0 = max(0, -offset)
        return j0, min(sb.size, sa.size - offset) - j0

    offset = int(np.round(d(0)))
    for _ in range(2):  # centre the integer offset on the overlap
        j0, n = overlap(offset)
        if n <= 0:
            return offset, j0, 0, np.inf, np.inf, 0.0
        offset = int(np.round((d(j0) + d(j0 + n - 1)) / 2))
    j0, n = overlap(offset)
    if n <= 0:
        return offset, j0, 0, np.inf, np.inf, 0.0
    ends = (d(j0) - offset, d(j0 + n - 1) - offset)
    return (offset, j0, n, abs(ends[1] - ends[0]), max(abs(e) for e in ends),
            abs(sum(ends) / 2))


def shared_alignment(sa, sb, max_drift=0.5):
    """Alignment of shared axes sa and sb (AxisInfo), or None if their ppm
    windows do not overlap or B's grid slips against A's by more than
    max_drift points across the overlap (from a Hz/point difference).
    """
    # Covarying only the overlap of two shared dimensions with (nearly) the
    # same Hz/point was Jake Anderson's idea; this code was written by Claude.
    offset, j0, n, drift, mis, _ = _pairing(sa, sb)
    if n <= 0 or drift > max_drift:
        return None
    return Alignment(slice(j0 + offset, j0 + offset + n), slice(j0, j0 + n), n,
                     drift, mis)


def _check_shared(sa, sb, max_drift):
    """Issues about how the shared dimensions sa and sb line up."""
    issues = []
    hz_a, hz_b = hz_per_point(sa), hz_per_point(sb)
    offset, j0, n, drift, mis, frac = _pairing(sa, sb)
    # rtol well above the rounding of float32 header values
    if not np.isclose(hz_a, hz_b, rtol=1e-5, atol=0):
        slip = (f"; the grids slip {drift:.2f} points against each other across "
                "the overlap" if n > 0 else "")
        issues.append(Issue("ask", f"Shared dimension Hz/point differs: A "
                            f"{hz_a:.4f} Hz/pt ({sa.sw:.2f} Hz / {sa.size}), B "
                            f"{hz_b:.4f} Hz/pt ({sb.sw:.2f} Hz / {sb.size}){slip}"))
    if not np.isclose(sa.obs, sb.obs, rtol=1e-4):
        issues.append(Issue("ask", f"Shared dimension OBS differs: A {sa.obs:g} "
                            f"MHz, B {sb.obs:g} MHz"))
    if n <= 0 or drift > max_drift:
        hi_a, lo_a = point_ppm(sa, 0), point_ppm(sa, sa.size - 1)
        hi_b, lo_b = point_ppm(sb, 0), point_ppm(sb, sb.size - 1)
        if hi_a < lo_b or hi_b < lo_a:
            why = (f"their ppm windows do not overlap (A {hi_a:.3f} to {lo_a:.3f}, "
                   f"B {hi_b:.3f} to {lo_b:.3f})")
        elif n <= 0:
            why = "no shift of whole points pairs them up"
        else:
            why = (f"the grids slip {drift:.2f} points against each other across "
                   f"the overlap (more than max_drift = {max_drift:g})")
        if sa.size != sb.size:
            issues.append(Issue("fatal", f"Shared dimensions differ in size (A "
                                f"{sa.size} points, B {sb.size}) and cannot be "
                                f"lined up: {why}. pycovar does not interpolate"))
        else:
            issues.append(Issue("ask", f"Shared dimensions cannot be lined up by "
                                f"frequency: {why}. Point i of A will be "
                                "covaried with point i of B"))
    else:
        a0 = j0 + offset
        if not n == sa.size == sb.size:
            issues.append(Issue("note", "Only the overlap of the shared dimensions "
                                f"is covaried: {point_ppm(sa, a0):.3f} to "
                                f"{point_ppm(sa, a0 + n - 1):.3f} ppm, {n} points "
                                f"(A points {a0}-{a0 + n - 1} of {sa.size}, B "
                                f"points {j0}-{j0 + n - 1} of {sb.size})"))
        if frac > 0.05:
            issues.append(Issue("note", f"Shared dimension grids are offset by "
                                f"{frac:.2f} points; each point is paired with "
                                "the nearest one"))
    return issues


def check_pair(axes_a, perm_a, axes_b, perm_b, max_drift=0.5):
    """Everything that makes a pairing look wrong, as a list of Issues.

    axes_* are describe_axes() results (array order as read); perm_* say how
    each will be permuted so the shared axis is last. Severities: "fatal"
    cannot proceed; "warn" the axes may be wrong (ask which to use); "ask"
    the shared dimensions may not pair up (ask before continuing); "note"
    worth logging only. max_drift: see shared_alignment.
    """
    issues = []
    for name, axes, perm in (("A", axes_a, perm_a), ("B", axes_b, perm_b)):
        shared = axes[perm[2]]
        for p in perm[:2]:
            if axes[p].complex:
                issues.append(Issue("fatal", f"Spectrum {name}: non-shared axis "
                                    f"{axes[p].label} ({axes[p].block}) is complex; "
                                    "only the shared dimension may be complex"))
        if shared.block != "FDF2":
            issues.append(Issue("warn", f"Spectrum {name}: shared axis "
                                f"{shared.label} is {shared.block}, not FDF2 (the "
                                "direct dimension)"))
        if shared.size < max(axes[p].size for p in perm[:2]):
            issues.append(Issue("warn", f"Spectrum {name}: shared axis "
                                f"{shared.label} ({shared.size} points) is not the "
                                "largest axis"))

    sa, sb = axes_a[perm_a[2]], axes_b[perm_b[2]]
    if sa.complex != sb.complex:
        issues.append(Issue("fatal", "Shared dimension is complex in one spectrum "
                            "and real in the other"))
    if nucleus(sa.label) != nucleus(sb.label):
        issues.append(Issue("warn", f"Shared dimension nuclei differ: {sa.label} "
                            f"vs {sb.label}"))
    issues.extend(_check_shared(sa, sb, max_drift))
    return issues


def format_axes(name, axes, perm):
    """Human-readable table of one spectrum's axes and the proposed order."""
    lines = [f"Spectrum {name}: array axes as read"]
    lines.append(f"  {'idx':<4}{'block':<7}{'label':<9}{'size':>7}{'SW (Hz)':>12}"
                 f"{'OBS (MHz)':>11}  kind")
    for ax in axes:
        lines.append(f"  {ax.index:<4}{ax.block:<7}{ax.label:<9}{ax.size:>7}"
                     f"{ax.sw:>12.2f}{ax.obs:>11.2f}  "
                     f"{'complex' if ax.complex else 'real'}")
    labels = [axes[p].label for p in perm]
    lines.append(f"  Proposed order {perm}: I={labels[0]}, J={labels[1]}, "
                 f"shared K={labels[2]}")
    return "\n".join(lines)
