"""Array-bearing structures passed between imaging, photometry and the engines.

"Analysis plane": the 2-D float32 image that measurements are made on.
* mono camera      -> the raw image, scale 1, plane "mono"
* raw Bayer mosaic -> mean of the two REAL green pixels in each 2x2 cell, scale 2, plane "G"
                      (no interpolated pixels); "R" and "B" are the single red/blue pixel
* 3-channel cube   -> channel 1, scale 1, plane "G"
raw = analysis * scale + (scale - 1) / 2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
from pathlib import Path

import numpy as np

from ..core.models import Exposure

SOURCE_DTYPE = np.dtype(
    [
        ("x", "f8"),  # windowed centroid, analysis px
        ("y", "f8"),
        ("flux", "f8"),  # background-subtracted ADU in the detection aperture
        ("flux_err", "f8"),
        ("peak", "f8"),  # background-subtracted peak ADU
        ("snr", "f4"),
        ("a", "f4"),  # rms semi-axes, px
        ("b", "f4"),
        ("theta", "f4"),  # rad, from +x towards +y
        ("fwhm", "f4"),
        ("npix", "i4"),
        ("flag", "i4"),  # SEP extraction flags
        ("saturated", "?"),
    ]
)


class PhotFlag(IntFlag):
    """Per-measurement quality flags. Flagged values are kept and shown, never deleted."""

    OK = 0
    SATURATED = 1
    NEAR_EDGE = 2
    BLENDED = 4
    NOT_REGISTERED = 8  # frame could not be aligned: no measurement
    LOW_SNR = 16
    CLOUDY = 32  # ensemble zero point far below the group median
    BAD_FRAME = 64  # frame-level quality outlier (tracking or focus)
    HOT_PIXEL = 128
    NO_CENTROID = 256


@dataclass(slots=True)
class Frame:
    """One analysis plane held in memory. Release references promptly: these are large."""

    exposure: Exposure
    data: np.ndarray  # float32, stored ADU, writable private copy
    plane: str
    scale: int
    saturated: np.ndarray | None  # bool mask in analysis px, or None if none saturated
    saturation_adu: float
    step: int | None = None  # spacing of the stored values when calibration has hidden it from ``data``

    def to_raw(self, x: float, y: float) -> tuple[float, float]:
        k = (self.scale - 1) / 2
        return x * self.scale + k, y * self.scale + k


@dataclass(slots=True)
class FrameProducts:
    """Per-exposure measurements, cached on disk so images are not re-read needlessly."""

    exposure_id: int
    plane: str
    scale: int
    shape: tuple[int, int]  # analysis (h, w)
    bkg_median: float
    bkg_rms: float
    bkg_mesh: np.ndarray  # low-resolution background map
    rms_mesh: np.ndarray
    sources: np.ndarray  # SOURCE_DTYPE, brightest first
    fwhm_px: float  # median of clean stars, NaN if unmeasurable
    ellipticity: float  # median 1 - b/a
    theta: float  # dominant elongation angle, NaN if not significant
    n_saturated_px: int
    saturation_adu: float
    adu_step: int = 1  # spacing of stored values: 4 or 16 when 14/12-bit data were padded to 16 bits
    # Registration to the group's reference frame. transform maps THIS frame's analysis px to
    # reference analysis px: [xr, yr, 1] = transform @ [x, y, 1]
    transform: np.ndarray | None = None
    reg_rms_px: float = float("nan")
    reg_matches: int = 0
    reg_error: str | None = None

    def to_raw(self, x: float, y: float) -> tuple[float, float]:
        k = (self.scale - 1) / 2
        return x * self.scale + k, y * self.scale + k


@dataclass(slots=True)
class FrameGroup:
    """Exposures that may be compared directly: same camera, size, binning, filter and field."""

    key: str  # stable, e.g. "G1-L-3a7f"
    label: str
    exposures: list[Exposure]  # sorted by time (undated last)
    filter: str | None
    camera: str | None
    reference_id: int | None = None  # exposure id, chosen by register()

    @property
    def dated(self) -> list[Exposure]:
        return [e for e in self.exposures if e.jd_utc_mid is not None]


@dataclass(slots=True)
class Master:
    """Sigma-clipped mean of the registered frames of a group, in reference analysis px."""

    group_key: str
    mean: np.ndarray  # float32 background-subtracted ADU, NaN where no coverage
    std: np.ndarray  # float32 frame-to-frame standard deviation of the kept samples
    count: np.ndarray  # uint16 samples kept
    n_frames: int
    sources: np.ndarray  # SOURCE_DTYPE detected on mean
    reference_id: int
    scale: int


@dataclass(slots=True)
class PhotometrySet:
    """Differential photometry of every measurable star in one group: M stars x N exposures."""

    group_key: str
    plane: str
    scale: int
    filter: str | None
    reference_id: int
    exposure_ids: np.ndarray  # [N] i8, time ordered
    jd_utc_mid: np.ndarray  # [N]
    bjd_tdb: np.ndarray  # [N] NaN when not computable
    time_note: str
    exptime: np.ndarray  # [N]
    airmass: np.ndarray  # [N] NaN when unknown
    fwhm: np.ndarray  # [N]
    sky: np.ndarray  # [N]
    zero_point: np.ndarray  # [N] ensemble flux relative to group median (1 = normal transparency)
    zero_point_err: np.ndarray  # [N]
    dx: np.ndarray  # [N] shift of the field relative to the reference, analysis px
    dy: np.ndarray
    star_ids: np.ndarray  # [M] i8
    x_ref: np.ndarray  # [M] reference analysis px
    y_ref: np.ndarray
    ra: np.ndarray  # [M] NaN when no WCS
    dec: np.ndarray
    flux: np.ndarray  # [M,N] background-subtracted ADU, NaN when not measured
    flux_err: np.ndarray  # [M,N]
    flags: np.ndarray  # [M,N] i4 PhotFlag
    rel_flux: np.ndarray  # [M,N] ensemble-corrected, normalised to each star's median
    rel_flux_err: np.ndarray  # [M,N]
    comp_weight: np.ndarray  # [M] weight in the common ensemble, 0 = not a comparison star
    rms: np.ndarray  # [M] robust scatter of rel_flux over unflagged points
    expected_rms: np.ndarray  # [M] from the noise model
    aperture_px: np.ndarray  # [N] aperture radius used in each frame, analysis px
    notes: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        arrays = {n: getattr(self, n) for n in self.__slots__}
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **{k: np.asarray("" if v is None else v) for k, v in arrays.items()})

    @classmethod
    def load(cls, path: Path) -> PhotometrySet:
        with np.load(path, allow_pickle=False) as z:
            d = {n: z[n] for n in cls.__slots__}
        for n in ("group_key", "plane", "time_note"):
            d[n] = str(d[n])
        d["filter"] = str(d["filter"]) or None
        d["scale"], d["reference_id"] = int(d["scale"]), int(d["reference_id"])
        d["notes"] = [str(s) for s in np.atleast_1d(d["notes"])] if d["notes"].size else []
        return cls(**d)
