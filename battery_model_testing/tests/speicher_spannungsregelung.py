"""Speicher mit Spannungs-Controller im SimBench-Netz (Skript zu speicher_spannungsregelung.ipynb).

Ablauf (siehe main):
    1 Eingaben                      -> Konstanten direkt hier unten, nur dort etwas ändern
    2 Netz und Profile laden        -> lade_netz, bestimme_zeitraum
    3 Referenz ohne Speicher        -> rechne_referenz
    4 Speicher anlegen              -> lege_speicher_an        (pp.create_storage)
    5 Spannungs-Controller anlegen  -> lege_controller_an      (Storage, einer je Speicher)
    6 Batteriemodell koppeln        -> kopple_batteriemodell   (StorageSimulator, einer für alle)
    7 Simulation                    -> simuliere
    8 Auswertung                    -> erstelle_uebersicht, plotte_spannung, plotte_verlauf

Aufruf:
    python tests/speicher_spannungsregelung.py
"""

import copy
import logging
import sys
from pathlib import Path

import pandapower as pp
import pandas as pd
import plotly.graph_objects as go
import simbench as sb
from plotly.subplots import make_subplots
from tqdm import tqdm

# battery_model_testing/ in den Suchpfad, damit "storage_controller_FB_AbA" importierbar ist
BASIS_ORDNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASIS_ORDNER))

from storage_controller_FB_AbA.alterungs_controller import vollzyklen
from storage_controller_FB_AbA.storage_controller_boundaries import (
    StorageControllerBoundaries,
)
from storage_controller_FB_AbA.voltage_dependent_storage_controller import Storage

from battery_pack_model.battery_pack_coupling import StorageSimulator

# =============================================================================
# 1 Eingaben
# =============================================================================

# Netz (die 0 im Code steht für Szenario 0, also ohne eigene Speicher)
SB_CODE = "1-MV-rural--0-sw"

# Zeitraum: SimBench-Profile gibt es für das Jahr 2016
START_DATUM = "2016-05-29"
ANZAHL_TAGE = 3

# Speicher: wo und wie groß
#   bus       : Index in net.bus, muss ein MS-Bus (20 kV) sein
#   p_mw      : maximale Lade- und Entladeleistung [MW]
#   e_mwh     : Nennkapazität [MWh]
#   soc_start : Start-SOC [%]
SPEICHER_LISTE = [
    {"bus": 15, "p_mw": 1.0, "e_mwh": 2.0, "soc_start": 50.0},
    {"bus": 68, "p_mw": 0.5, "e_mwh": 1.0, "soc_start": 50.0},
    {"bus": 96, "p_mw": 0.3, "e_mwh": 0.6, "soc_start": 50.0},
]

# Spannungsgrenzen des Controllers je Bus, als Quantile der Spannung ohne Speicher:
# (kritische Unterspannung, Unterspannung, Überspannung, kritische Überspannung)
GRENZEN_QUANTILE = (0.05, 0.20, 0.80, 0.95)

# Batteriepack (gilt für alle Speicher)
PACK_CONFIG = {
    "nominal_voltage": 1300.0,       # DC-Packspannung [V]
    "ambient_temperature": 298.15,   # Umgebungstemperatur [K]
}

# Ausgabe: Plots (HTML) und Zeitreihen (CSV) speichern, Plots zusätzlich im Browser öffnen
ERGEBNIS_ORDNER = BASIS_ORDNER / "results" / "battery_pack"
PLOTS_ANZEIGEN = True

# Zeitschritt [h]; SimBench-Profile und Controller rechnen beide fest mit 15 min
DT_H = 0.25

FARBEN = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAU = "#8c8c8c"


# =============================================================================
# 2 Netz und Profile laden
# =============================================================================

def lade_netz(sb_code: str, speicher_liste: list[dict]) -> tuple[pp.pandapowerNet, dict]:
    """Lädt SimBench-Netz und absolute Profile [MW, Mvar] und prüft die Speicherbusse."""
    net = sb.get_simbench_net(sb_code)
    profiles = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    for s in speicher_liste:
        if s["bus"] not in net.bus.index or net.bus.at[s["bus"], "vn_kv"] > 50:
            raise ValueError(f"Bus {s['bus']} ist kein MS-Bus in {sb_code}.")
    return net, profiles


def bestimme_zeitraum(net: pp.pandapowerNet, start_datum: str, anzahl_tage: float,
                      dt_h: float = DT_H) -> tuple[range, pd.DatetimeIndex]:
    """Gibt die Zeilennummern der Profile und die zugehörigen Zeitpunkte zurück."""
    profil_zeit = net.profiles["load"]["time"]
    start = pd.Timestamp(start_datum)
    treffer = profil_zeit.index[profil_zeit == start.strftime("%d.%m.%Y %H:%M")]
    if len(treffer) == 0:
        raise ValueError(f"Startdatum {start_datum} liegt nicht in den SimBench-Profilen (Jahr 2016).")
    anzahl_schritte = round(anzahl_tage * 24 / dt_h)
    zeitschritte = range(treffer[0], treffer[0] + anzahl_schritte)
    if anzahl_schritte < 1 or zeitschritte[-1] > profil_zeit.index[-1]:
        raise ValueError("Der Zeitraum ist leer oder reicht über das Ende der Profile hinaus.")
    zeit = pd.date_range(start, periods=anzahl_schritte, freq=pd.Timedelta(hours=dt_h))
    return zeitschritte, zeit


def setze_zeitschritt(net: pp.pandapowerNet, profiles: dict, t: int) -> None:
    """Schreibt Last und Erzeugung [MW, Mvar] des Zeitschritts t aus den Profilen ins Netz.

    Speicher werden ausgelassen, ihre Leistung bestimmt der Controller.
    """
    for (element, spalte), df in profiles.items():
        if element != "storage" and df.shape[1] > 0:
            net[element].loc[df.columns, spalte] = df.loc[t].values


# =============================================================================
# 3 Referenz: Spannung ohne Speicher
# =============================================================================

def rechne_referenz(net_basis: pp.pandapowerNet, profiles: dict, zeitschritte: range,
                    zeit: pd.DatetimeIndex) -> pd.DataFrame:
    """Spannung vm_pu [pu] aller Busse ohne Speicher (Zeilen: Zeit, Spalten: Bus)."""
    net = copy.deepcopy(net_basis)
    vm_ref = []
    for t in tqdm(zeitschritte, desc="Referenz"):
        setze_zeitschritt(net, profiles, t)
        pp.runpp(net)
        vm_ref.append(net.res_bus.vm_pu.copy())
    return pd.DataFrame(vm_ref).set_axis(zeit)


# =============================================================================
# 4 Speicher anlegen
# =============================================================================

def lege_speicher_an(net: pp.pandapowerNet, speicher_liste: list[dict]) -> list[int]:
    """Legt die Speicher im Netz an und gibt ihre Indizes in net.storage zurück."""
    speicher_idx = []
    for s in speicher_liste:
        idx = pp.create_storage(
            net,
            bus=s["bus"],
            p_mw=0.0,
            max_e_mwh=s["e_mwh"],
            soc_percent=s["soc_start"],
            min_p_mw=-s["p_mw"],         # Entladen
            max_p_mw=s["p_mw"],          # Laden
            sn_mva=s["p_mw"],
            name=f"Speicher Bus {s['bus']}",
        )
        speicher_idx.append(int(idx))
    return speicher_idx


# =============================================================================
# 5 Spannungs-Controller anlegen
# =============================================================================

def lege_controller_an(net: pp.pandapowerNet, speicher_idx: list[int], vm_ref: pd.DataFrame,
                       grenzen_quantile: tuple = GRENZEN_QUANTILE) -> dict[int, Storage]:
    """Legt je Speicher einen Controller an, mit eigenen Grenzen aus der Spannung ohne Speicher."""
    controller = {}
    for idx in speicher_idx:
        soc_start = net.storage.at[idx, "soc_percent"]
        q = [float(vm_ref[net.storage.at[idx, "bus"]].quantile(x)) for x in grenzen_quantile]
        grenzen = StorageControllerBoundaries(
            critical_undervoltage_pu=q[0],
            undervoltage_pu=q[1],
            overvoltage_pu=q[2],
            critical_overvoltage_pu=q[3],
        )
        controller[idx] = Storage(net, element_index=idx, boundaries=grenzen)

        # Storage.__init__ setzt den SOC fest auf 50 %, deshalb den Startwert wiederherstellen
        net.storage.at[idx, "soc_percent"] = soc_start
    return controller


# =============================================================================
# 6 Batteriemodell koppeln
# =============================================================================

def kopple_batteriemodell(net: pp.pandapowerNet, speicher_idx: list[int], pack_config: dict,
                          dt_h: float = DT_H) -> StorageSimulator:
    """Koppelt alle Speicher an einen StorageSimulator.

    Erst nach den Abschnitten 4 und 5 aufrufen: Der Simulator liest Energie, Start-SOC und
    Leistungsgrenzen beim Anlegen aus net.storage.
    """
    return StorageSimulator(
        net,
        configs={idx: pack_config for idx in speicher_idx},
        time_step=dt_h * 3600,           # [s]
    )


def berechne_soh(pack) -> float:
    """SOH [-] = verbleibende Kapazität / Nennkapazität."""
    return 1.0 - pack.state.capacity_loss / pack.params.nominal_capacity


# =============================================================================
# 7 Simulation
# =============================================================================

def simuliere(net: pp.pandapowerNet, profiles: dict, zeitschritte: range, zeit: pd.DatetimeIndex,
              vm_ref: pd.DataFrame, controller: dict[int, Storage],
              simulator: StorageSimulator) -> pd.DataFrame:
    """Rechnet alle Zeitschritte und gibt eine Zeile je Zeitschritt und Speicher zurück.

    Spalten: zeit, speicher, soc_percent [%], soh_percent [%], p_soll_mw, p_ist_mw [MW], vm_pu [pu].
    SOC und SOH gelten am Anfang des Zeitschritts. Der SOC ist auf die aktuelle, gealterte
    Kapazität bezogen (SOC / SOH), das Batteriemodell selbst bezieht ihn auf die Nennkapazität.
    """
    packs = simulator.coupling.battery_packs
    ergebnisse = []
    for t, zeitpunkt in tqdm(zip(zeitschritte, zeit), total=len(zeit), desc="Simulation"):
        # 1. Last und Erzeugung
        setze_zeitschritt(net, profiles, t)

        # 2. Spannung ohne Speicher (aus Abschnitt 3), calculate_p_mw liest sie aus net.res_bus
        net.res_bus = vm_ref.loc[zeitpunkt].to_frame("vm_pu")

        # 3. Controller: Soll-Leistung je Speicher
        schritt = {}
        for idx, ctrl in controller.items():
            soh = berechne_soh(packs[idx])
            ctrl.soc_percent = min(100.0, packs[idx].state.soc / soh * 100)
            ctrl.max_e_mwh = net.storage.at[idx, "max_e_mwh"] * soh
            p_soll = float(ctrl.calculate_p_mw(net))
            net.storage.at[idx, "p_mw"] = p_soll
            schritt[idx] = {
                "zeit": zeitpunkt,
                "speicher": net.storage.at[idx, "name"],
                "soc_percent": ctrl.soc_percent,
                "soh_percent": soh * 100,
                "p_soll_mw": p_soll,
            }

        # 4. Batteriemodell: Ist-Leistung, SOC, SOH
        simulator.simulate_step()

        # 5. Spannung mit Speichern
        pp.runpp(net)
        for idx, zeile in schritt.items():
            zeile["p_ist_mw"] = net.storage.at[idx, "p_mw"]
            zeile["vm_pu"] = net.res_bus.at[net.storage.at[idx, "bus"], "vm_pu"]
            ergebnisse.append(zeile)
    return pd.DataFrame(ergebnisse)


# =============================================================================
# 8 Auswertung
# =============================================================================

def erstelle_uebersicht(net: pp.pandapowerNet, ergebnisse: pd.DataFrame, vm_ref: pd.DataFrame,
                        simulator: StorageSimulator, dt_h: float = DT_H) -> pd.DataFrame:
    """Kennzahlen je Speicher: Spannung mit/ohne Speicher, Energiedurchsatz, Alterung.

    Das Batteriemodell rechnet nur den gesamten Kapazitätsverlust, deshalb gibt es hier keine
    Aufteilung in zyklisch und kalendarisch wie in speicher_spannungsregelung_linear.py.
    """
    zeilen = {}
    for idx, pack in simulator.coupling.battery_packs.items():
        name, bus = net.storage.at[idx, "name"], net.storage.at[idx, "bus"]
        verlauf = ergebnisse[ergebnisse.speicher == name]
        e_nenn, soh = net.storage.at[idx, "max_e_mwh"], berechne_soh(pack)
        zeilen[name] = {
            "vm max ohne Speicher [pu]": vm_ref[bus].max(),
            "vm max mit Speicher [pu]": verlauf.vm_pu.max(),
            "vm min ohne Speicher [pu]": vm_ref[bus].min(),
            "vm min mit Speicher [pu]": verlauf.vm_pu.min(),
            "geladen [MWh]": verlauf.p_ist_mw.clip(lower=0).sum() * dt_h,
            "entladen [MWh]": -verlauf.p_ist_mw.clip(upper=0).sum() * dt_h,
            "Vollzyklen [-]": vollzyklen(verlauf.p_ist_mw.abs().sum() * dt_h, e_nenn),
            "SOH-Verlust gesamt [%-Pkt.]": (1 - soh) * 100,
            "SOH am Ende [%]": soh * 100,
            "Kapazität am Ende [MWh]": e_nenn * soh,
        }
    return pd.DataFrame(zeilen)


def plotte_spannung(net: pp.pandapowerNet, ergebnisse: pd.DataFrame, vm_ref: pd.DataFrame,
                    controller: dict[int, Storage]) -> go.Figure:
    """Spannung je Speicherbus mit und ohne Speicher; gepunktet: Unter- und Überspannungsgrenze."""
    namen = [net.storage.at[idx, "name"] for idx in controller]
    fig = make_subplots(rows=len(namen), cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=[f"{n}: Spannung [pu]" for n in namen])
    for i, (idx, ctrl) in enumerate(controller.items()):
        bus = net.storage.at[idx, "bus"]
        verlauf = ergebnisse[ergebnisse.speicher == namen[i]]
        fig.add_trace(go.Scatter(x=vm_ref.index, y=vm_ref[bus], name="ohne Speicher", legendgroup="ohne",
                                 showlegend=i == 0, line={"color": GRAU, "width": 2}), row=i + 1, col=1)
        fig.add_trace(go.Scatter(x=verlauf.zeit, y=verlauf.vm_pu, name=f"mit Speichern, Bus {bus}",
                                 line={"color": FARBEN[i % len(FARBEN)], "width": 2}), row=i + 1, col=1)
        for grenze in (ctrl.boundaries.undervoltage_pu, ctrl.boundaries.overvoltage_pu):
            fig.add_hline(y=grenze, line_dash="dot", line_width=1, line_color=GRAU, row=i + 1, col=1)
    fig.update_yaxes(tickformat=".3f")
    fig.update_layout(template="plotly_white", height=240 * len(namen) + 100, hovermode="x unified",
                      legend={"orientation": "h", "y": -0.08})
    return fig


def plotte_verlauf(ergebnisse: pd.DataFrame, spalte: str, titel: str, tickformat: str) -> go.Figure:
    """Verlauf einer Ergebnisspalte (z. B. soc_percent, soh_percent) für alle Speicher."""
    fig = go.Figure()
    for i, name in enumerate(ergebnisse.speicher.unique()):
        verlauf = ergebnisse[ergebnisse.speicher == name]
        fig.add_trace(go.Scatter(x=verlauf.zeit, y=verlauf[spalte], name=name,
                                 line={"color": FARBEN[i % len(FARBEN)], "width": 2}))
    fig.update_yaxes(title_text=titel, tickformat=tickformat)
    fig.update_layout(template="plotly_white", height=400, hovermode="x unified",
                      legend={"orientation": "h", "y": -0.15})
    return fig


# =============================================================================
# Ablauf
# =============================================================================

def main() -> pd.DataFrame:
    """Führt die Abschnitte 2 bis 8 mit den Eingaben aus Abschnitt 1 aus."""
    # Hinweise "Leistung begrenzt" des Batteriemodells ausblenden
    logging.getLogger("battery_pack_model").setLevel(logging.ERROR)

    # 2 Netz und Profile
    net_basis, profiles = lade_netz(SB_CODE, SPEICHER_LISTE)
    zeitschritte, zeit = bestimme_zeitraum(net_basis, START_DATUM, ANZAHL_TAGE)
    print(f"{SB_CODE}: {len(net_basis.bus)} Busse, {len(SPEICHER_LISTE)} Speicher")
    print(f"Zeitraum: {zeit[0]} bis {zeit[-1]} ({len(zeit)} Schritte)")

    # 3 Referenz ohne Speicher
    print("Rechne Referenz ohne Speicher ...")
    vm_ref = rechne_referenz(net_basis, profiles, zeitschritte, zeit)

    # 4 Speicher, 5 Controller, 6 Batteriemodell (Reihenfolge wichtig)
    net = copy.deepcopy(net_basis)
    speicher_idx = lege_speicher_an(net, SPEICHER_LISTE)
    controller = lege_controller_an(net, speicher_idx, vm_ref)
    simulator = kopple_batteriemodell(net, speicher_idx, PACK_CONFIG)

    # 7 Simulation
    print("Simuliere mit Speichern ...")
    ergebnisse = simuliere(net, profiles, zeitschritte, zeit, vm_ref, controller, simulator)

    # 8 Auswertung
    print()
    print(erstelle_uebersicht(net, ergebnisse, vm_ref, simulator).round(4).to_string())
    plots = {
        "spannung": plotte_spannung(net, ergebnisse, vm_ref, controller),
        "soc": plotte_verlauf(ergebnisse, "soc_percent", "SOC [%]", ".0f"),
        "soh": plotte_verlauf(ergebnisse, "soh_percent", "SOH [%]", ".3f"),
    }
    ERGEBNIS_ORDNER.mkdir(parents=True, exist_ok=True)
    ergebnisse.to_csv(ERGEBNIS_ORDNER / "ergebnisse.csv", index=False)
    for name, fig in plots.items():
        fig.write_html(ERGEBNIS_ORDNER / f"{name}.html", auto_open=PLOTS_ANZEIGEN)
    print(f"\nPlots und Zeitreihen gespeichert in {ERGEBNIS_ORDNER}")
    return ergebnisse


if __name__ == "__main__":
    main()
