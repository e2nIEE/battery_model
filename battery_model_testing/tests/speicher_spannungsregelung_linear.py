"""Speicher mit Spannungs-Controller und linearer Alterung im SimBench-Netz.

Wie speicher_spannungsregelung.py, aber die Alterung rechnet der AlterungsController
(linear, zyklisch + kalendarisch) statt des battery_pack_model.

Ablauf (siehe main):
    1 Eingaben                      -> Konstanten direkt hier unten, nur dort etwas ändern
    2 Netz und Profile laden        -> lade_netz, bestimme_zeitraum
    3 Referenz ohne Speicher        -> rechne_referenz
    4 Netz mit Speichern            -> baue_netz_mit_speichern
         Speicher                      (pp.create_storage)
         Spannungs-Controller          (Storage, einer je Speicher)
         Alterungs-Controller          (AlterungsController, einer je Speicher)
    5 Simulation                    -> simuliere               (run_timeseries)
    6 Auswertung                    -> erstelle_uebersicht, plotte_spannung, plotte_verlauf

Aufruf:
    python tests/speicher_spannungsregelung_linear.py
"""

import copy
import sys
from pathlib import Path

import pandapower as pp
import pandas as pd
import plotly.graph_objects as go
import simbench as sb
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries
from plotly.subplots import make_subplots

# battery_model_testing/ in den Suchpfad, damit "storage_controller_FB_AbA" importierbar ist
BASIS_ORDNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASIS_ORDNER))

from storage_controller_FB_AbA.alterungs_controller import (
    STUNDEN_PRO_JAHR,
    AlterungsController,
    AlterungsParameter,
    alterung_abschliessen,
    lebensdauer_jahre,
)
from storage_controller_FB_AbA.storage_controller_boundaries import (
    StorageControllerBoundaries,
)
from storage_controller_FB_AbA.voltage_dependent_storage_controller import Storage

# =============================================================================
# 1 Eingaben
# =============================================================================

# Netz (die 0 im Code steht für Szenario 0, also ohne eigene Speicher)
SB_CODE = "1-MV-rural--0-sw"

# Zeitraum: SimBench-Profile gibt es für das Jahr 2016 (Schaltjahr, 366 Tage)
START_DATUM = "2016-01-01"
ANZAHL_TAGE = 366

# Speicher: wo und wie groß
#   bus       : Index in net.bus, muss ein MS-Bus (20 kV) sein
#   p_mw      : maximale Lade- und Entladeleistung [MW]
#   e_mwh     : Nennkapazität im Neuzustand [MWh]
#   soc_start : Start-SOC [%]
SPEICHER_LISTE = [
    {"bus": 15, "p_mw": 1.0, "e_mwh": 2.0, "soc_start": 50.0},
    {"bus": 68, "p_mw": 0.5, "e_mwh": 1.0, "soc_start": 50.0},
    {"bus": 96, "p_mw": 0.3, "e_mwh": 0.6, "soc_start": 50.0},
]

# Spannungsgrenzen des Controllers je Bus, als Quantile der Spannung ohne Speicher:
# (kritische Unterspannung, Unterspannung, Überspannung, kritische Überspannung)
GRENZEN_QUANTILE = (0.05, 0.20, 0.80, 0.95)

# Lineare Alterung (gilt für alle Speicher)
ALTERUNG = AlterungsParameter(
    soh_eol=0.8,            # SOH am Lebensende [-]
    n_zyklen_eol=6000.0,    # Vollzyklen bis soh_eol [-]
    t_kal_jahre=15.0,       # Jahre bis soh_eol [a]
)
INTERVALL_TAGE = 91.0       # Abstand der Alterungs-Updates [d]; bei kurzen Läufen z. B. 1
SOH_START = 1.0             # SOH zu Beginn [-]

# Ausgabe: Plots (HTML) und Zeitreihen (CSV) speichern, Plots zusätzlich im Browser öffnen
ERGEBNIS_ORDNER = BASIS_ORDNER / "results" / "linear"
PLOTS_ANZEIGEN = True

# Zeitschritt [h]; SimBench-Profile und Spannungs-Controller rechnen beide fest mit 15 min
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


def verbinde_profile(net: pp.pandapowerNet, profiles: dict) -> None:
    """Legt ConstControls an, die Last und Erzeugung [MW, Mvar] je Zeitschritt ins Netz schreiben.

    Speicher werden ausgelassen, ihre Leistung bestimmt der Spannungs-Controller.
    """
    for (element, spalte), df in profiles.items():
        if element != "storage" and df.shape[1] > 0:
            ConstControl(net, element=element, variable=spalte, element_index=df.columns,
                         data_source=DFData(df), profile_name=df.columns)


# =============================================================================
# 3 Referenz: Spannung ohne Speicher
# =============================================================================

def rechne_referenz(net_basis: pp.pandapowerNet, profiles: dict, zeitschritte: range,
                    zeit: pd.DatetimeIndex) -> pd.DataFrame:
    """Spannung vm_pu [pu] aller Busse ohne Speicher (Zeilen: Zeit, Spalten: Bus)."""
    net = copy.deepcopy(net_basis)
    verbinde_profile(net, profiles)
    # Nur die Spannung loggen: pandapower lässt dann die übrigen Ergebnistabellen weg (schneller)
    ow = OutputWriter(net, zeitschritte, output_path=None, log_variables=[("res_bus", "vm_pu")])
    run_timeseries(net, time_steps=zeitschritte)
    return ow.output["res_bus.vm_pu"].set_axis(zeit)


# =============================================================================
# 4 Netz mit Speichern, Spannungs- und Alterungs-Controllern
# =============================================================================

def baue_netz_mit_speichern(
    net_basis: pp.pandapowerNet,
    profiles: dict,
    speicher_liste: list[dict],
    vm_ref: pd.DataFrame,
    grenzen_quantile: tuple = GRENZEN_QUANTILE,
    alterung: AlterungsParameter = ALTERUNG,
    intervall_tage: float = INTERVALL_TAGE,
    soh_start: float = SOH_START,
    dt_h: float = DT_H,
) -> tuple[pp.pandapowerNet, dict[int, AlterungsController]]:
    """Kopie von net_basis mit Profilen, Speichern und je zwei Controllern pro Speicher.

    Parameter
    ---------
    net_basis : pandapowerNet
        Netz ohne Speicher, bleibt unverändert.
    profiles : dict
        Absolute Profile aus lade_netz [MW, Mvar].
    speicher_liste : list[dict]
        Speicher mit bus, p_mw [MW], e_mwh [MWh], soc_start [%].
    vm_ref : DataFrame
        Spannung ohne Speicher [pu]; daraus folgen die Spannungsgrenzen je Bus.
    grenzen_quantile : tuple
        Quantile [-]: krit. Unterspannung, Unterspannung, Überspannung, krit. Überspannung.
    alterung : AlterungsParameter
        Kenndaten des linearen Alterungsmodells.
    intervall_tage : float
        Abstand der Alterungs-Updates [d].
    soh_start : float
        SOH zu Beginn [-]; Startkapazität = e_mwh · soh_start.
    dt_h : float
        Zeitschrittlänge [h].

    Rückgabe
    --------
    (net, controller)
        controller: AlterungsController je Index in net.storage; der zugehörige
        Spannungs-Controller steht in controller[idx].betriebs_controller.
    """
    net = copy.deepcopy(net_basis)
    verbinde_profile(net, profiles)
    controller = {}
    for s in speicher_liste:
        # p_mw > 0 = Laden (Verbraucherzählpfeilsystem)
        idx = int(pp.create_storage(net, bus=s["bus"], p_mw=0.0, max_e_mwh=s["e_mwh"],
                                    sn_mva=s["p_mw"], name=f"Speicher Bus {s['bus']}"))

        # Spannungs-Controller: entscheidet die Leistung und führt den SOC
        q = [float(vm_ref[s["bus"]].quantile(x)) for x in grenzen_quantile]
        betrieb = Storage(
            net,
            element_index=idx,
            boundaries=StorageControllerBoundaries(
                critical_undervoltage_pu=q[0],
                undervoltage_pu=q[1],
                overvoltage_pu=q[2],
                critical_overvoltage_pu=q[3],
            ),
            # nur Busleistungen ändern sich, die Netzmatrix bleibt gleich (schneller)
            recycle={"trafo": False, "gen": False, "bus_pq": True},
        )
        # Storage.__init__ setzt den SOC fest auf 50 %, deshalb hier den Startwert setzen
        betrieb.soc_percent = s["soc_start"]
        net.storage.at[idx, "soc_percent"] = s["soc_start"]

        # Alterungs-Controller: zählt den Durchsatz und verkleinert max_e_mwh in beiden
        controller[idx] = AlterungsController(
            net, speicher_index=idx, betriebs_controller=betrieb, param=alterung,
            intervall_tage=intervall_tage, soh_start=soh_start, dt_h=dt_h,
        )
    return net, controller


# =============================================================================
# 5 Simulation
# =============================================================================

def simuliere(net: pp.pandapowerNet, zeitschritte: range, zeit: pd.DatetimeIndex) -> pd.DataFrame:
    """Rechnet alle Zeitschritte und gibt eine Zeile je Zeitschritt und Speicher zurück.

    Spalten: zeit, speicher, soc_percent [%], soh_percent [%], max_e_mwh [MWh], p_mw [MW], vm_pu [pu].
    SOC, SOH und Kapazität gelten am Anfang des Zeitschritts; der SOC ist auf die aktuelle,
    gealterte Kapazität bezogen. Das angebrochene letzte Alterungsintervall wird am Ende
    angewendet und steht nur in net.storage und im AlterungsController, nicht im Verlauf.

    net wird verändert (Zustand der Speicher am Simulationsende); für einen neuen Lauf das
    Netz mit baue_netz_mit_speichern neu erzeugen.
    """
    # res_storage.p_mw muss geloggt werden: Sonst rechnet pandapower nur die Spannungen und
    # aktualisiert res_storage nicht, aus dem der AlterungsController den Durchsatz zählt.
    ow = OutputWriter(net, zeitschritte, output_path=None, log_variables=[
        ("res_bus", "vm_pu"),
        ("res_storage", "p_mw"),
        ("storage", "soc_percent"),
        ("storage", "soh"),
        ("storage", "max_e_mwh"),
    ])
    run_timeseries(net, time_steps=zeitschritte)
    alterung_abschliessen(net)

    teile = []
    for idx in net.storage.index:
        teile.append(pd.DataFrame({
            "zeit": zeit,
            "speicher": net.storage.at[idx, "name"],
            "soc_percent": ow.output["storage.soc_percent"][idx].to_numpy(),
            "soh_percent": ow.output["storage.soh"][idx].to_numpy() * 100,
            "max_e_mwh": ow.output["storage.max_e_mwh"][idx].to_numpy(),
            "p_mw": ow.output["res_storage.p_mw"][idx].to_numpy(),
            "vm_pu": ow.output["res_bus.vm_pu"][net.storage.at[idx, "bus"]].to_numpy(),
        }))
    return pd.concat(teile, ignore_index=True)


# =============================================================================
# 6 Auswertung
# =============================================================================

def erstelle_uebersicht(net: pp.pandapowerNet, ergebnisse: pd.DataFrame, vm_ref: pd.DataFrame,
                        controller: dict[int, AlterungsController],
                        dt_h: float = DT_H) -> pd.DataFrame:
    """Kennzahlen je Speicher: Spannung mit/ohne Speicher, Energiedurchsatz, Alterung.

    Die Lebensdauer rechnet den Verlust im simulierten Zeitraum auf ein Jahr hoch. Aussagekräftig
    ist sie nur, wenn der Zeitraum typisch für das ganze Jahr ist.
    """
    jahre = len(vm_ref) * dt_h / STUNDEN_PRO_JAHR
    zeilen = {}
    for idx, ctrl in controller.items():
        name, bus = net.storage.at[idx, "name"], net.storage.at[idx, "bus"]
        verlauf = ergebnisse[ergebnisse.speicher == name]
        verlust = ctrl.soh_verlust_zyk + ctrl.soh_verlust_kal
        zeilen[name] = {
            "vm max ohne Speicher [pu]": vm_ref[bus].max(),
            "vm max mit Speicher [pu]": verlauf.vm_pu.max(),
            "vm min ohne Speicher [pu]": vm_ref[bus].min(),
            "vm min mit Speicher [pu]": verlauf.vm_pu.min(),
            "geladen [MWh]": verlauf.p_mw.clip(lower=0).sum() * dt_h,
            "entladen [MWh]": -verlauf.p_mw.clip(upper=0).sum() * dt_h,
            "Vollzyklen [-]": ctrl.efc,
            "SOH-Verlust zyklisch [%-Pkt.]": ctrl.soh_verlust_zyk * 100,
            "SOH-Verlust kalendarisch [%-Pkt.]": ctrl.soh_verlust_kal * 100,
            "SOH am Ende [%]": ctrl.soh * 100,
            "Kapazität am Ende [MWh]": net.storage.at[idx, "max_e_mwh"],
            "Lebensdauer neu bis SOH_EOL [a]": lebensdauer_jahre(verlust / jahre, ctrl.param),
        }
    return pd.DataFrame(zeilen)


def plotte_spannung(net: pp.pandapowerNet, ergebnisse: pd.DataFrame, vm_ref: pd.DataFrame,
                    controller: dict[int, AlterungsController]) -> go.Figure:
    """Spannung je Speicherbus mit und ohne Speicher; gepunktet: Unter- und Überspannungsgrenze."""
    namen = [net.storage.at[idx, "name"] for idx in controller]
    fig = make_subplots(rows=len(namen), cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=[f"{n}: Spannung [pu]" for n in namen])
    for i, (idx, ctrl) in enumerate(controller.items()):
        bus = net.storage.at[idx, "bus"]
        verlauf = ergebnisse[ergebnisse.speicher == namen[i]]
        # Scattergl (WebGL), damit ein ganzes Jahr mit 15-min-Werten flüssig bleibt
        fig.add_trace(go.Scattergl(x=vm_ref.index, y=vm_ref[bus], name="ohne Speicher", legendgroup="ohne",
                                   showlegend=i == 0, line={"color": GRAU, "width": 2}), row=i + 1, col=1)
        fig.add_trace(go.Scattergl(x=verlauf.zeit, y=verlauf.vm_pu, name=f"mit Speichern, Bus {bus}",
                                   line={"color": FARBEN[i % len(FARBEN)], "width": 2}), row=i + 1, col=1)
        grenzen = ctrl.betriebs_controller.boundaries
        for grenze in (grenzen.undervoltage_pu, grenzen.overvoltage_pu):
            fig.add_hline(y=grenze, line_dash="dot", line_width=1, line_color=GRAU, row=i + 1, col=1)
    fig.update_yaxes(tickformat=".3f")
    fig.update_layout(template="plotly_white", height=240 * len(namen) + 100, hovermode="x unified",
                      legend={"orientation": "h", "y": -0.08})
    return fig


def plotte_verlauf(ergebnisse: pd.DataFrame, spalte: str, titel: str, tickformat: str,
                   stufen: bool = False) -> go.Figure:
    """Verlauf einer Ergebnisspalte für alle Speicher; stufen=True für Treppen wie beim SOH."""
    fig = go.Figure()
    for i, name in enumerate(ergebnisse.speicher.unique()):
        verlauf = ergebnisse[ergebnisse.speicher == name]
        fig.add_trace(go.Scattergl(x=verlauf.zeit, y=verlauf[spalte], name=name,
                                   line={"color": FARBEN[i % len(FARBEN)], "width": 2,
                                             "shape": "hv" if stufen else "linear"}))
    fig.update_yaxes(title_text=titel, tickformat=tickformat)
    fig.update_layout(template="plotly_white", height=400, hovermode="x unified",
                      legend={"orientation": "h", "y": -0.15})
    return fig


# =============================================================================
# Ablauf
# =============================================================================

def main(
    start_datum: str = START_DATUM,
    anzahl_tage: float = ANZAHL_TAGE,
    intervall_tage: float = INTERVALL_TAGE,
    ergebnis_ordner: Path = ERGEBNIS_ORDNER,
    plots_anzeigen: bool = PLOTS_ANZEIGEN,
) -> pd.DataFrame:
    """Führt die Abschnitte 2 bis 6 aus; ohne Argumente mit den Eingaben aus Abschnitt 1."""
    # 2 Netz und Profile
    net_basis, profiles = lade_netz(SB_CODE, SPEICHER_LISTE)
    zeitschritte, zeit = bestimme_zeitraum(net_basis, start_datum, anzahl_tage)
    print(f"{SB_CODE}: {len(net_basis.bus)} Busse, {len(SPEICHER_LISTE)} Speicher")
    print(f"Zeitraum: {zeit[0]} bis {zeit[-1]} ({len(zeit)} Schritte)")
    if intervall_tage >= anzahl_tage:
        print(f"Hinweis: Intervall ({intervall_tage:g} d) >= Zeitraum ({anzahl_tage:g} d), "
              "die Alterung wird erst am Ende angewendet.")

    # 3 Referenz ohne Speicher
    print("Rechne Referenz ohne Speicher ...")
    vm_ref = rechne_referenz(net_basis, profiles, zeitschritte, zeit)

    # 4 Speicher mit Spannungs- und Alterungs-Controllern
    net, controller = baue_netz_mit_speichern(net_basis, profiles, SPEICHER_LISTE, vm_ref,
                                              intervall_tage=intervall_tage)

    # 5 Simulation
    print("Simuliere mit Speichern ...")
    ergebnisse = simuliere(net, zeitschritte, zeit)

    # 6 Auswertung
    print()
    print(erstelle_uebersicht(net, ergebnisse, vm_ref, controller).round(4).to_string())
    plots = {
        "spannung": plotte_spannung(net, ergebnisse, vm_ref, controller),
        "soc": plotte_verlauf(ergebnisse, "soc_percent", "SOC [%]", ".0f"),
        "soh": plotte_verlauf(ergebnisse, "soh_percent", "SOH [%]", ".3f", stufen=True),
    }
    ergebnis_ordner.mkdir(parents=True, exist_ok=True)
    ergebnisse.to_csv(ergebnis_ordner / "ergebnisse.csv", index=False)
    for name, fig in plots.items():
        fig.write_html(ergebnis_ordner / f"{name}.html", auto_open=plots_anzeigen)
    print(f"\nPlots und Zeitreihen gespeichert in {ergebnis_ordner}")
    return ergebnisse


if __name__ == "__main__":
    main()
