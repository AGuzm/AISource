"""Reversible change of variables for particles scored on a plane.


A planar source (an MCPL file written on a surface perpendicular to one axis) has one position coordinate that is
the same for every particle. ``PlanarPhaseSpace`` drops it and maps the rest to variables that suit density
models:

    u   = log(e0 / ekin)          lethargy
    a,b = position on the plane   (or r, psi with ``polar=True``)
    mu  = direction · axis        cosine with the propagation axis
    phi = azimuth of the direction around the axis, in degrees in [0, 360)

``inverse`` maps back to the MCPL columns and puts the dropped coordinate back. Only the propagation axis is
needed: the generated particles come out in the same frame as the original ones, with no extra rotation.
"""

from __future__ import annotations

import numpy as np

AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "-x": (-1, 0, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}
POSITION = ("x", "y", "z")
DIRECTION = ("ux", "uy", "uz")


def orthonormal_basis(axis: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-handed basis ``(e1, e2, n)`` with ``n`` along ``axis``.

    The roll is fixed by convention: ``e1`` is x projected on the plane, or y when the axis is x.
    """

    n = np.asarray(axis, dtype=np.float64)
    n = n / np.linalg.norm(n)
    reference = np.array([0.0, 1.0, 0.0]) if abs(n[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = reference - (reference @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


class PlanarPhaseSpace:
    """Map MCPL columns of a planar source to (u, a, b, mu, phi) and back.

    Args:
        axis: Propagation axis, ``"x"``, ``"y"`` or ``"z"`` with an optional sign (``"-y"``), or a vector.
            Its sign sets the beam direction, so ``mu > 0`` means forward.
        e0: Reference energy of the lethargy, in the units of ``ekin`` (MeV in MCPL).
        origin: Point subtracted from the positions before projecting them. It only matters with ``polar=True``,
            where it is the centre from which ``r`` is measured.
        polar: Describe the position on the plane as ``(r, psi)``, with ``psi`` in degrees in [0, 360), instead of two
            transverse coordinates.
        keep_time: Keep the ``time`` column, if the data have one. Otherwise ``inverse`` writes zeros.
        tolerance: Largest spread [cm] of the coordinate along the axis for the source to count as planar.

    After ``forward``, ``plane`` holds the position of the plane along the axis and ``columns`` the MCPL
    columns it was given, which is the order ``inverse`` returns.
    """

    def __init__(
        self,
        axis: str | tuple[float, float, float] = "z",
        *,
        e0: float = 20.0,
        origin: tuple[float, float, float] | None = None,
        polar: bool = False,
        keep_time: bool = True,
        tolerance: float = 1e-4,
    ) -> None:
        self.e1, self.e2, self.n = orthonormal_basis(AXES[axis] if isinstance(axis, str) else axis)
        self.e0, self.polar, self.keep_time, self.tolerance = e0, polar, keep_time, tolerance
        self.origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)
        self.plane: float | None = None
        self.columns: list[str] | None = None

    def to_dict(self) -> dict:
        """Everything ``from_dict`` needs to rebuild this change of variables, after ``forward``."""

        return {"axis": self.n.tolist(), "e0": self.e0, "origin": self.origin.tolist(), "polar": self.polar,
                "keep_time": self.keep_time, "plane": self.plane, "columns": self.columns}

    @classmethod
    def from_dict(cls, state: dict) -> PlanarPhaseSpace:
        """The change of variables saved by ``to_dict``, ready to ``inverse``."""

        space = cls(tuple(state["axis"]), e0=state["e0"], origin=state["origin"], polar=state["polar"],
                    keep_time=state["keep_time"])
        space.plane, space.columns = state["plane"], state["columns"]
        return space

    def names(self, columns: list[str]) -> list[str]:
        """Names of the variables that ``forward`` returns for data with ``columns``."""

        if self.polar:
            position = ["r", "psi"]
        else:
            position = [name for name, component in zip(POSITION, self.e1 + self.e2) if abs(component) > 0.5]
            if len(position) != 2:              # tilted axis: no physical axis names fit
                position = ["a", "b"]
        time = ["time"] if self.keep_time and "time" in columns else []
        return ["u", *position, "mu", "phi", *time]

    def forward(self, values: np.ndarray, columns: list[str]) -> tuple[np.ndarray, list[str]]:
        """MCPL columns -> (features, names). Raises ``ValueError`` if the source is not planar along the axis."""

        columns = list(columns)
        missing = [name for name in (*POSITION, *DIRECTION, "ekin") if name not in columns]
        if missing:
            raise ValueError(f"missing MCPL columns: {', '.join(missing)}")
        values = np.asarray(values, dtype=np.float64)
        pos = values[:, [columns.index(c) for c in POSITION]] - self.origin
        d = values[:, [columns.index(c) for c in DIRECTION]]

        along = pos @ self.n
        if np.ptp(along) > self.tolerance:
            raise ValueError(f"not a planar source: the coordinate along the axis spans {np.ptp(along):.3g} cm")
        self.plane, self.columns = float(along.mean()), columns

        a, b = pos @ self.e1, pos @ self.e2
        features = [np.log(self.e0 / values[:, columns.index("ekin")])]
        features += [np.hypot(a, b), np.rad2deg(np.arctan2(b, a)) % 360] if self.polar else [a, b]
        features += [d @ self.n, np.rad2deg(np.arctan2(d @ self.e2, d @ self.e1)) % 360]
        if self.keep_time and "time" in columns:
            features.append(values[:, columns.index("time")])
        return np.column_stack(features), self.names(columns)

    def inverse(self, features: np.ndarray, names: list[str]) -> np.ndarray:
        """(features, names) -> rows in the MCPL columns given to ``forward``, on the same plane."""

        f = {name: np.asarray(features, dtype=np.float64)[:, j] for j, name in enumerate(names)}
        if self.polar:
            psi = np.deg2rad(f["psi"])
            a, b = f["r"] * np.cos(psi), f["r"] * np.sin(psi)
        else:
            first, second = (name for name in names if name not in ("u", "mu", "phi", "time"))
            a, b = f[first], f[second]
        mu = np.clip(f["mu"], -1.0, 1.0)
        sine, phi = np.sqrt(1.0 - mu**2), np.deg2rad(f["phi"])
        pos = a[:, None] * self.e1 + b[:, None] * self.e2 + self.plane * self.n + self.origin
        d = (sine * np.cos(phi))[:, None] * self.e1 + (sine * np.sin(phi))[:, None] * self.e2 + mu[:, None] * self.n

        # generated particles are analog: weight 1 (the source intensity is a separate scalar)
        physical = {"ekin": self.e0 * np.exp(-f["u"]), "time": f.get("time", np.zeros(len(mu))),
                    "weight": np.ones(len(mu))}
        physical |= dict(zip(POSITION, pos.T)) | dict(zip(DIRECTION, d.T))
        return np.column_stack([physical[c] for c in self.columns])
