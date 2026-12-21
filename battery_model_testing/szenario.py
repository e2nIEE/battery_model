"""Helfer für die Alterungsstudie: Netzaufbau, Zeitreihensimulation, Kennzahlen."""

import pandapower as pp
import pandas as pd
import simbench as sb
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries
from storage_controller_FB_AbA.alterungs_controller import (
    ALTERUNGS_SPALTEN,
    AlterungsController,
    AlterungsParameter,
    alterung_abschliessen,
)
from storage_controller_FB_AbA.battery_pack_controller import (
    BatteryPackController,
    BatteryPackParameter,
    batterie_abschliessen,
)

#from storage_controller_FB_AbA.peak_shaving_storage_controller import Storage
from storage_controller_FB_AbA.storage_controller_boundaries import (
    StorageControllerBoundaries,
)
from storage_controller_FB_AbA.voltage_dependent_storage_controller import Storage

# Speicher-Spalten, die immer geloggt werden (Alterungsspalten nur, wenn vorhanden)
SPEICHER_VARIABLEN = ["soc_percent", "max_e_mwh"]

# Auswahl in baue_netz: None = keine Alterung
ALTERUNGSMODELLE = (None, "linear", "battery_pack")


def baue_netz(
    code: str,
    profiles: dict,
    sgen_faktor: float = 1.0,
    sgen_busse: list[int] | None = None,
    speicher_bus: int | None = None,
    speicher_p_mw: float = 0.5,
    speicher_e_mwh: float = 1.0,
    soh_start: float = 1.0,
    alterungsmodell: str | None = "linear",
    alterung: AlterungsParameter | None = None,
    alterung_intervall_tage: float = 91.0,
    batterie: BatteryPackParameter | None = None,
    grenzen: StorageControllerBoundaries | None = None,
    dt_h: float = 0.25,
) -> tuple[pp.pandapowerNet, int | None]:
    """Frisches SimBench-Netz mit Profilen und optional einem (alternden) Speicher.

    Der Speicher wird vom spannungsabhängigen Betriebs-Controller `Storage` gefahren.
    Die Alterung kommt je nach alterungsmodell als weiterer Controller dazu.

    Parameter
    ---------
    code : str
        SimBench-Code, z. B. "1-MV-rural--0-sw".
    profiles : dict
        Absolute Profile aus sb.get_absolute_values(..., profiles_instead_of_study_cases=True).
    sgen_faktor : float
        Skalierung der sgen [-] (1 = Original).
    sgen_busse : list[int] | None
        Nur sgen an diesen Bussen skalieren; None = alle sgen im Netz.
    speicher_bus : int | None
        Bus des Speichers; None = Szenario ohne Speicher.
    speicher_p_mw : float
        Bemessungsleistung sn_mva [MW].
    speicher_e_mwh : float
        Nennkapazität im Neuzustand [MWh].
    soh_start : float
        SOH zu Beginn [-]; Startkapazität = speicher_e_mwh · soh_start.
    alterungsmodell : str | None
        None = keine Alterung, Kapazität bleibt konstant;
        "linear" = AlterungsController (zyklisch + kalendarisch, linear);
        "battery_pack" = BatteryPackController (physikalisches Modell, rechnet auch den SOC).
    alterung : AlterungsParameter | None
        Nur "linear": Alterungsparameter; None = Standardwerte.
    alterung_intervall_tage : float
        Nur "linear": Abstand der Alterungs-Updates [d], z. B. 91 ≈ 3 Monate.
    batterie : BatteryPackParameter | None
        Nur "battery_pack": Kenndaten des Packs; None = Standardwerte.
    grenzen : StorageControllerBoundaries | None
        Spannungs-/SOC-Schwellen des Controllers; None = Standardwerte.
    dt_h : float
        Zeitschrittlänge [h].

    Rückgabe
    --------
    (net, speicher_idx)
        Netz mit Controllern; speicher_idx ist None ohne Speicher.
    """
    if alterungsmodell not in ALTERUNGSMODELLE:
        raise ValueError(f"alterungsmodell={alterungsmodell!r} unbekannt, erlaubt: {ALTERUNGSMODELLE}")

    net = sb.get_simbench_net(code)
    # scaling wirkt im Lastfluss auf p_mw aus den Profilen
    if sgen_busse is None:
        net.sgen["scaling"] = sgen_faktor
    else:
        net.sgen.loc[net.sgen.bus.isin(sgen_busse), "scaling"] = sgen_faktor

    for (elm, var), df in profiles.items():
        if df.shape[1] == 0:
            continue
        ConstControl(net, element=elm, variable=var, element_index=df.columns,
                     data_source=DFData(df), profile_name=df.columns)

    if speicher_bus is None:
        return net, None

    # p_mw > 0 = Laden (Verbraucherzählpfeilsystem)
    # Ohne Alterung: Startkapazität direkt reduziert; sonst setzt sie der jeweilige Controller
    e_start = speicher_e_mwh * soh_start if alterungsmodell is None else speicher_e_mwh
    idx = pp.create_storage(net, bus=speicher_bus, p_mw=0.0, max_e_mwh=e_start,
                            sn_mva=speicher_p_mw, name=f"Speicher Bus {speicher_bus}")
    betrieb = Storage(net, element_index=idx, boundaries=grenzen,
                      recycle={"trafo": False, "gen": False, "bus_pq": True})
    if alterungsmodell == "linear":
        AlterungsController(net, speicher_index=idx, betriebs_controller=betrieb,
                            param=alterung, intervall_tage=alterung_intervall_tage,
                            soh_start=soh_start, dt_h=dt_h)
    elif alterungsmodell == "battery_pack":
        BatteryPackController(net, speicher_index=idx, betriebs_controller=betrieb,
                              param=batterie, soh_start=soh_start, dt_h=dt_h)
    return net, idx


def simuliere(
    net: pp.pandapowerNet, time_steps, output_path: str | None = None
) -> dict[str, pd.DataFrame]:
    """Zeitreihe rechnen und Ergebnisse zurückgeben.

    Parameter
    ---------
    net : pandapowerNet
        Netz aus baue_netz (wird durch die Simulation verändert).
    time_steps : iterable[int]
        Zeitschritte (Zeilen der Profile).
    output_path : str | None
        Ordner für die Ergebnisdateien; None = nur im Speicher halten.

    Rückgabe
    --------
    dict[str, DataFrame]
        Schlüssel wie "res_bus.vm_pu", "res_line.loading_percent", "storage.soh", ...
        Mit Alterung zusätzlich "alterung_ende": Stand von Kapazität, SOH und EFC am
        Simulationsende (inkl. angebrochenem letzten Intervall). Die Aufteilung in
        soh_verlust_zyk / soh_verlust_kal gibt es nur beim linearen Modell.
    """
    ow = OutputWriter(net, time_steps, output_path=output_path)
    # nur die Spalten, die das gewählte Alterungsmodell angelegt hat; leer = keine Alterung
    spalten = [s for s in ALTERUNGS_SPALTEN if len(net.storage) and s in net.storage.columns]
    if len(net.storage):
        ow.log_variable("res_storage", "p_mw")
        for var in SPEICHER_VARIABLEN + spalten:
            ow.log_variable("storage", var)
    run_timeseries(net, time_steps=time_steps)

    output = dict(ow.output)
    if spalten:
        alterung_abschliessen(net)
        batterie_abschliessen(net)
        output["alterung_ende"] = net.storage[["max_e_mwh"] + spalten].copy()
    return output


def leitungen_an_bus(net: pp.pandapowerNet, bus: int) -> list[int]:
    """Indizes aller Leitungen, die direkt an `bus` angeschlossen sind."""
    maske = (net.line.from_bus == bus) | (net.line.to_bus == bus)
    return net.line.index[maske].tolist()


def kennzahlen(
    spannung: pd.DataFrame,
    auslastung: pd.DataFrame,
    bus: int,
    leitungen: list[int],
    u_max: float = 1.05,
    loading_max: float = 100.0,
    dt_h: float = 0.25,
) -> dict[str, float]:
    """Kennzahlen für Spannung an einem Bus und Auslastung ausgewählter Leitungen.

    Parameter
    ---------
    spannung : DataFrame
        res_bus.vm_pu [pu], Zeilen = Zeitschritte, Spalten = Busse.
    auslastung : DataFrame
        res_line.loading_percent [%], Spalten = Leitungen.
    bus : int
        Ausgewerteter Bus.
    leitungen : list[int]
        Ausgewertete Leitungen.
    u_max : float
        Obere Spannungsgrenze [pu].
    loading_max : float
        Auslastungsgrenze [%].
    dt_h : float
        Zeitschrittlänge [h].

    Rückgabe
    --------
    dict
        max. Spannung [pu], Stunden über u_max [h], max. Auslastung [%], Stunden über loading_max [h].
    """
    u = spannung[bus]
    last = auslastung[leitungen].max(axis=1)  # höchste Auslastung der Leitungen je Zeitschritt
    return {
        "u_max_pu": float(u.max()),
        "h_ueber_u_max": float((u > u_max).sum() * dt_h),
        "u_mittel_pu": float(u.mean()),
        "loading_max_pct": float(last.max()),
        "h_ueber_loading_max": float((last > loading_max).sum() * dt_h),
        "loading_mittel_pct": float(last.mean()),
    }
