"""The documented hysteresis controller, identified from the logs.

The companion article (Orihuela et al., 2025) states that a
hysteresis-based controller running in the cloud commanded the valve
from the capacitive moisture readings.  The relay file is that
controller's output, so the first model of the "irrigation decision"
must be the control law itself:

    open  when the reading falls to the lower set point L,
    close when it reaches the upper set point U,
    otherwise keep the previous state.

This module identifies (L, U) from the readings on either side of each
commanded switch, simulates the law forward on the relay's own clock, and
compares the simulated command sequence with the logged one.  Agreement
measures how much of the record the law explains; the disagreements —
commands the law does not produce, and commands it produces that never
happened — are the departures worth studying.

Set points are fitted on past data only wherever results are compared
with learned models, so the reference model gets no look-ahead that the
learned models do not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.sensor_record import (
    RELAY_MAX_INTERVAL,
    SensorRecord,
    last_reading_before,
)


@dataclass(frozen=True)
class HysteresisLaw:
    """Two-set-point on/off law.

    Attributes
    ----------
    low : float
        Open when the reading is at or below this value (%).
    high : float
        Close when the reading is at or above this value (%).
    """

    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError(
                f"Lower set point {self.low} must be below upper {self.high}."
            )

    def step(self, state: int, reading: float) -> int:
        """Next commanded state given the current one and a reading."""
        if not np.isfinite(reading):
            return state
        if reading <= self.low + 1e-9:
            return 1
        if reading >= self.high - 1e-9:
            return 0
        return state

    def simulate(
        self,
        readings: np.ndarray,
        initial_state: int,
        resync: Optional[np.ndarray] = None,
        resync_states: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run the law forward over a sequence of readings.

        Parameters
        ----------
        readings : np.ndarray
            Reading available at each decision instant (NaN: none).
        initial_state : int
            Commanded state before the first instant.
        resync : np.ndarray of bool, optional
            Instants at which the simulated state is reset to
            *resync_states* before the law is applied — used after
            logging gaps, when the controller's internal state is unknown.
        resync_states : np.ndarray, optional
            States to reset to.
        """
        out = np.empty(len(readings), dtype=int)
        state = int(initial_state)
        for k, reading in enumerate(readings):
            if resync is not None and resync[k]:
                state = int(resync_states[k])
            state = self.step(state, reading)
            out[k] = state
        return out


# ======================================================================
# Identification
# ======================================================================

def transition_readings(record: SensorRecord, episodes: pd.DataFrame) -> pd.DataFrame:
    """The reading the controller last saw before each commanded switch.

    Returns
    -------
    pd.DataFrame
        One row per transition: ``time``, ``kind`` ("open"/"close"),
        ``episode``, ``reading`` (latest moisture reading at or before
        the switch), ``reading_age_min`` and ``previous_reading`` (the
        reading before that one).
    """
    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)
    rows = []
    for kind, col in (("open", "open_time"), ("close", "close_time")):
        eps = episodes
        if kind == "close":
            eps = episodes[~episodes["censored"] | (episodes.index < len(episodes) - 1)]
        vals, ages = last_reading_before(record.moisture, eps[col], inclusive=True)
        idx = np.searchsorted(mt, eps[col].to_numpy(), side="right") - 2
        prev = np.where(idx >= 0, mv[np.clip(idx, 0, None)], np.nan)
        rows.append(pd.DataFrame({
            "time": eps[col].to_numpy(),
            "kind": kind,
            "episode": eps["episode"].to_numpy(),
            "reading": vals,
            "reading_age_min": ages,
            "previous_reading": prev,
        }))
    out = pd.concat(rows, ignore_index=True).sort_values("time")
    return out.reset_index(drop=True)


@dataclass(frozen=True)
class SetpointBracket:
    """One identified set point and the configured values it allows.

    Attributes
    ----------
    level : float
        The set point on the logged scale: the highest logged reading
        that opens the valve (L), or the lowest that closes it (U).
    interval : tuple of float
        Configured thresholds that reproduce every switch counted in
        *consistent*: L in ``[lo, hi)``, U in ``(lo, hi]``.
    consistent : int
        Switches whose bracket contains *level*.
    n : int
        Switches of this kind with both readings known.
    """

    level: float
    interval: Tuple[float, float]
    consistent: int
    n: int


def setpoint_brackets(
    transitions: pd.DataFrame, levels: Optional[np.ndarray] = None,
) -> Dict[str, SetpointBracket]:
    """Identify L and U from the readings on either side of each switch.

    The probe is quantised and read about every 20 minutes, so a switch
    only brackets its set point.  An opening fires on the first reading
    at or below L, so ``reading <= L < previous_reading``; a closure
    fires on the first reading at or above U, so
    ``previous_reading < U <= reading``.  During a nominal delivery the
    reading climbs several steps between two readings, so a closure's
    own reading overshoots U by a varying amount and a median of
    closure readings overstates U.  The identified level is the logged
    reading that falls inside the most brackets.  Ties arise when no
    switch fired at the level itself; they go to the level next to the
    readings that did not trigger a switch (the highest tied level for
    L, the lowest for U), so the band is as narrow as the record allows.
    Commands issued off the law — manual overrides, closures into a dry
    line, restarts after an outage — fall outside the winning bracket
    and do not move it.

    Parameters
    ----------
    transitions : pd.DataFrame
        From :func:`transition_readings`.
    levels : np.ndarray, optional
        Candidate set points: the levels the probe logs.  Pass every
        distinct reading of the record, so that a level no switch fired
        at can still be chosen; by default only the readings around the
        switches are candidates.

    Returns
    -------
    dict
        ``{"low": SetpointBracket, "high": SetpointBracket}``.

    Raises
    ------
    ValueError
        If there is no opening or no closure to fit on.
    """
    if levels is None:
        levels = np.concatenate([
            transitions["reading"].dropna().to_numpy(dtype=float),
            transitions["previous_reading"].dropna().to_numpy(dtype=float),
        ])
    levels = np.unique(np.round(np.asarray(levels, dtype=float), 2))
    levels = levels[np.isfinite(levels)]
    eps = 1e-6
    out: Dict[str, SetpointBracket] = {}
    for kind, key in (("open", "low"), ("close", "high")):
        g = transitions[transitions["kind"] == kind]
        if g["reading"].dropna().empty:
            raise ValueError("Need at least one opening and one closure to fit.")
        g = g.dropna(subset=["reading", "previous_reading"])
        r = g["reading"].to_numpy(dtype=float)
        p = g["previous_reading"].to_numpy(dtype=float)
        median = float(transitions.loc[transitions["kind"] == kind, "reading"].median())
        if g.empty:
            out[key] = SetpointBracket(median, (median, median), 0, 0)
            continue
        if kind == "open":
            inside = (r[None, :] <= levels[:, None] + eps) & (p[None, :] > levels[:, None] + eps)
        else:
            inside = (p[None, :] < levels[:, None] - eps) & (r[None, :] >= levels[:, None] - eps)
        count = inside.sum(axis=1)
        tied = np.flatnonzero(count == count.max())
        best = int(tied[-1] if kind == "open" else tied[0])
        if count[best] == 0:
            out[key] = SetpointBracket(median, (median, median), 0, len(g))
            continue
        hit = inside[best]
        if kind == "open":
            interval = (float(r[hit].max()), float(p[hit].min()))
        else:
            interval = (float(p[hit].max()), float(r[hit].min()))
        out[key] = SetpointBracket(float(levels[best]), interval, int(count[best]), len(g))
    return out


def fit_setpoints(
    transitions: pd.DataFrame, levels: Optional[np.ndarray] = None,
) -> HysteresisLaw:
    """The hysteresis law whose set points :func:`setpoint_brackets` identifies.

    Raises
    ------
    ValueError
        If there is no opening or no closure to fit on.
    """
    b = setpoint_brackets(transitions, levels)
    return HysteresisLaw(low=b["low"].level, high=b["high"].level)


# ======================================================================
# Simulation on the relay clock and comparison with the log
# ======================================================================

def emulate(
    record: SensorRecord,
    law: HysteresisLaw,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Simulate the law on the relay's sample times.

    The simulated state is re-synchronised to the logged state after
    every logging gap, because nothing in the record says what the
    controller did while it was offline.

    Returns
    -------
    pd.DataFrame
        ``timestamp``, ``relay`` (logged), ``emulated``, ``reading``,
        ``reading_age_min``, ``after_gap``.
    """
    r = record.relay
    if start is not None:
        r = r[r["timestamp"] >= start]
    if end is not None:
        r = r[r["timestamp"] < end]
    r = r.reset_index(drop=True)
    readings, ages = last_reading_before(record.moisture, r["timestamp"], inclusive=True)
    after_gap = np.zeros(len(r), dtype=bool)
    if len(r):
        after_gap[0] = True
        after_gap[1:] = (r["timestamp"].diff().iloc[1:] > RELAY_MAX_INTERVAL).to_numpy()
    # Re-sync to the state logged *before* the first post-gap sample's
    # own decision, i.e. the first logged state itself.
    sim = law.simulate(
        readings,
        initial_state=int(r["relay"].iloc[0]) if len(r) else 0,
        resync=after_gap,
        resync_states=r["relay"].to_numpy(),
    )
    return pd.DataFrame({
        "timestamp": r["timestamp"],
        "relay": r["relay"].to_numpy(),
        "emulated": sim,
        "reading": readings,
        "reading_age_min": ages,
        "after_gap": after_gap,
    })


def _transitions(ts: pd.Series, state: np.ndarray, kind: str) -> np.ndarray:
    d = np.diff(state.astype(int))
    idx = np.flatnonzero(d == (1 if kind == "open" else -1)) + 1
    return ts.to_numpy()[idx]


def match_transitions(
    actual: np.ndarray, simulated: np.ndarray, tolerance: pd.Timedelta,
) -> Dict[str, object]:
    """Greedy one-to-one matching of two sorted lists of switch times."""
    tol = np.timedelta64(int(tolerance.total_seconds()), "s")
    used = np.zeros(len(simulated), dtype=bool)
    errors: List[float] = []
    matched_actual = np.zeros(len(actual), dtype=bool)
    for i, t in enumerate(actual):
        if len(simulated) == 0:
            break
        diff = np.abs(simulated - t)
        diff = np.where(used, np.timedelta64(10**12, "s"), diff)
        j = int(np.argmin(diff))
        if diff[j] <= tol:
            used[j] = True
            matched_actual[i] = True
            errors.append((simulated[j] - t) / np.timedelta64(1, "m"))
    n_a, n_s = len(actual), len(simulated)
    tp = int(matched_actual.sum())
    return {
        "n_actual": n_a,
        "n_simulated": n_s,
        "matched": tp,
        "recall": tp / n_a if n_a else float("nan"),
        "precision": tp / n_s if n_s else float("nan"),
        "median_abs_error_min": float(np.median(np.abs(errors))) if errors else float("nan"),
        "unmatched_actual": [pd.Timestamp(t) for t in actual[~matched_actual]],
        "unmatched_simulated": [pd.Timestamp(t) for t in simulated[~used]],
    }


def fidelity(
    emulation: pd.DataFrame, tolerance: pd.Timedelta = pd.Timedelta(minutes=30),
) -> Dict[str, object]:
    """How well the simulated command sequence reproduces the log.

    State agreement is reported but is a weak measure on its own: the
    valve is closed most of the time and both sequences persist, so even
    a poor law agrees on most samples.  The transition scores — what
    share of logged openings and closures the law reproduces within
    *tolerance*, and what share of its own switches really happened —
    are the informative ones.
    """
    e = emulation
    agree = float((e["relay"] == e["emulated"]).mean()) if len(e) else float("nan")
    p_actual = float(e["relay"].mean()) if len(e) else float("nan")
    p_sim = float(e["emulated"].mean()) if len(e) else float("nan")
    chance = p_actual * p_sim + (1 - p_actual) * (1 - p_sim)
    kappa = (agree - chance) / (1 - chance) if chance < 1 else float("nan")
    out: Dict[str, object] = {
        "n_samples": int(len(e)),
        "state_agreement": agree,
        "cohen_kappa": kappa,
    }
    # Transitions are compared within continuous logging segments only.
    seg = e["after_gap"].cumsum()
    for kind in ("open", "close"):
        act, sim = [], []
        for _, g in e.groupby(seg):
            act.append(_transitions(g["timestamp"], g["relay"].to_numpy(), kind))
            sim.append(_transitions(g["timestamp"], g["emulated"].to_numpy(), kind))
        a = np.sort(np.concatenate(act)) if act else np.array([], dtype="datetime64[ns]")
        s = np.sort(np.concatenate(sim)) if sim else np.array([], dtype="datetime64[ns]")
        out[kind] = match_transitions(a, s, tolerance)
    return out


def classify_departures(
    transitions: pd.DataFrame, law: HysteresisLaw, step: float, tolerance_steps: int = 1,
) -> pd.DataFrame:
    """Label each logged switch against the law.

    The controller acts on readings that arrive about every 20 minutes,
    and during a nominal delivery moisture climbs several points between
    two readings.  A closure logged at 80 % is therefore *on the law* when
    the reading before it was still below U: the law closed on the first
    reading that crossed.  Accordingly:

    * ``early`` — the switch came while the trigger reading had not yet
      crossed its set point (an opening with the reading above L, a
      closure below U), by more than *tolerance_steps* quantisation
      steps;
    * ``late`` — the reading *before* the trigger had already crossed by
      more than the tolerance, so the law would have switched one
      reading earlier;
    * ``on_law`` — otherwise.
    """
    t = transitions.copy()
    tol = tolerance_steps * step + 1e-6
    is_open = (t["kind"] == "open").to_numpy()
    ref = np.where(is_open, law.low, law.high)
    delta = t["reading"].to_numpy() - ref
    prev = t["previous_reading"].to_numpy() - ref
    t["offset_from_setpoint"] = np.round(delta, 2)
    early = np.where(is_open, delta > tol, delta < -tol)
    late = np.where(is_open, prev < -tol, prev > tol)
    t["departure"] = np.where(early, "early", np.where(late, "late", "on_law"))
    return t


def weekly_setpoints(transitions: pd.DataFrame, freq: str = "7D") -> pd.DataFrame:
    """Median trigger reading per period, to show set-point drift."""
    t = transitions.dropna(subset=["reading"]).copy()
    t["period"] = t["time"].dt.floor("D")
    first = t["period"].min()
    t["week"] = ((t["period"] - first).dt.days // pd.Timedelta(freq).days)
    agg = t.groupby(["week", "kind"]).agg(
        start=("time", "min"), end=("time", "max"),
        n=("reading", "size"), median=("reading", "median"),
        min=("reading", "min"), max=("reading", "max"),
    ).reset_index()
    return agg
