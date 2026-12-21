"""Alterungs-Controller für Speicher: ein Add-on für beliebige Betriebs-Controller.

Aufbau der Datei
----------------
1. AlterungsParameter: Kenndaten der Batterie
2. Formeln: lineares Alterungsmodell (zyklisch + kalendarisch), Lebensdauer
3. AlterungsController: zählt jeden Zeitschritt den Energiedurchsatz und wendet die
   Alterung nur alle `intervall_tage` an (SOH und Kapazität neu setzen)
4. alterung_abschliessen: wendet nach der Simulation das angebrochene Intervall an

Modell
------
SOH = 1 - ΔSOH_zyklisch - ΔSOH_kalendarisch
- zyklisch:     ΔSOH = (1 - SOH_EOL) · EFC / N_EOL,  EFC = Durchsatz / (2 · E_nenn)
- kalendarisch: ΔSOH = (1 - SOH_EOL) · t / (T_kal · 8760 h)
Rückwirkung: max_e_mwh = E_nenn · SOH (in net.storage und im Betriebs-Controller).

Ein/Aus: ohne AlterungsController altert der Speicher nicht; alternativ in_service=False.
"""

from dataclasses import dataclass

from pandapower.control.basic_controller import Controller

STUNDEN_PRO_JAHR = 8760.0

# Spalten, die der Controller in net.storage pflegt (für OutputWriter und Auswertung)
ALTERUNGS_SPALTEN = ["soh", "efc", "soh_verlust_zyk", "soh_verlust_kal"]


# ---------------------------------------------------------------------------
# 1. Parameter
# ---------------------------------------------------------------------------
@dataclass
class AlterungsParameter:
    """Kenndaten des linearen Alterungsmodells (Standard: typische LFP-Werte).

    Attribute
    ---------
    soh_eol : float
        SOH am Lebensende [-], z. B. 0.8 = 80 % Restkapazität.
    n_zyklen_eol : float
        Äquivalente Vollzyklen bis SOH_EOL [-] (nur Zyklenalterung).
    t_kal_jahre : float
        Jahre bis SOH_EOL [a] (nur kalendarische Alterung).
    """

    soh_eol: float = 0.8
    n_zyklen_eol: float = 6000.0
    t_kal_jahre: float = 15.0


# ---------------------------------------------------------------------------
# 2. Formeln
# ---------------------------------------------------------------------------
def vollzyklen(durchsatz_mwh: float, e_nenn_mwh: float) -> float:
    """Äquivalente Vollzyklen (EFC) aus dem Energiedurchsatz.

    Parameter
    ---------
    durchsatz_mwh : float
        Geladene plus entladene Energie [MWh] (Beträge).
    e_nenn_mwh : float
        Nennkapazität im Neuzustand [MWh].

    Rückgabe
    --------
    float
        EFC [-]; ein Vollzyklus = 2 · E_nenn Durchsatz.
    """
    return durchsatz_mwh / (2.0 * e_nenn_mwh)


def soh_verlust_zyklisch(durchsatz_mwh: float, e_nenn_mwh: float,
                         param: AlterungsParameter) -> float:
    """SOH-Verlust durch Zyklisierung [-] für einen Energiedurchsatz [MWh]."""
    return (1.0 - param.soh_eol) * vollzyklen(durchsatz_mwh, e_nenn_mwh) / param.n_zyklen_eol


def soh_verlust_kalendarisch(zeit_h: float, param: AlterungsParameter) -> float:
    """SOH-Verlust durch kalendarische Alterung [-] für eine Zeitspanne [h]."""
    return (1.0 - param.soh_eol) * zeit_h / (param.t_kal_jahre * STUNDEN_PRO_JAHR)


def lebensdauer_jahre(soh_verlust_pro_jahr: float, param: AlterungsParameter) -> float:
    """Hochrechnung: Jahre bis SOH_EOL bei gleichbleibendem jährlichem Verlust.

    Parameter
    ---------
    soh_verlust_pro_jahr : float
        SOH-Verlust in einem Jahr [-] (z. B. 0.015 = 1,5 %-Punkte).
    param : AlterungsParameter
        Modellparameter (für SOH_EOL).

    Rückgabe
    --------
    float
        Lebensdauer [a]; inf, falls kein Verlust.
    """
    if soh_verlust_pro_jahr <= 0:
        return float("inf")
    return (1.0 - param.soh_eol) / soh_verlust_pro_jahr


# ---------------------------------------------------------------------------
# 3. Controller
# ---------------------------------------------------------------------------
class AlterungsController(Controller):
    """Add-on: Alterung eines Speichers, unabhängig von der Betriebsstrategie.

    Jeder Zeitschritt: tatsächlich gefahrene Leistung des letzten Schritts aus
    net.res_storage lesen und Energiedurchsatz sowie Zeit aufsummieren (Zähler).
    Alle `intervall_tage`: aus den Zählern die Alterung berechnen, SOH und Kapazität
    neu setzen, an net.storage und den Betriebs-Controller weitergeben, Zähler leeren.

    Der Controller trifft keine Regelentscheidung und löst keine zusätzlichen
    Lastflüsse aus. Er läuft vor dem Betriebs-Controller (order=-1).

    Parameter
    ---------
    net : pandapowerNet
        Netz mit dem Speicher.
    speicher_index : int
        Index des Speichers in net.storage.
    betriebs_controller : Controller | None
        Controller, der den Speicher fährt; erhält die neue Kapazität.
        None = nur net.storage aktualisieren (z. B. Speicher mit festem Profil).
    param : AlterungsParameter | None
        Batteriekenndaten; None = Standardwerte (LFP).
    intervall_tage : float
        Abstand der Alterungs-Updates [d], z. B. 91 ≈ 3 Monate.
    soh_start : float
        SOH zu Simulationsbeginn [-]; Startkapazität = E_nenn · soh_start.
    dt_h : float
        Länge eines Zeitschritts [h] (SimBench: 0.25).
    kapazitaet_attr : str
        Name des Kapazitätsattributs im Betriebs-Controller [MWh].
    order, level : int
        Aufrufreihenfolge in pandapower; order muss kleiner als die des
        Betriebs-Controllers auf gleicher Ebene sein.
    """

    def __init__(self, net, speicher_index: int, betriebs_controller=None,
                 param: AlterungsParameter | None = None, intervall_tage: float = 91.0,
                 soh_start: float = 1.0, dt_h: float = 0.25,
                 kapazitaet_attr: str = "max_e_mwh", order: int = -1, level: int = 0,
                 in_service: bool = True, **kwargs):
        # recycle als Dict: der Controller ändert nichts am Lastflussmodell,
        # die schnelle Zeitreihenrechnung bleibt dadurch erlaubt
        super().__init__(net, in_service=in_service, order=order, level=level,
                         initial_run=False,
                         recycle={"trafo": False, "gen": False, "bus_pq": False}, **kwargs)
        self.speicher_index = speicher_index
        self.betriebs_controller = betriebs_controller
        self.param = param or AlterungsParameter()
        self.intervall_h = intervall_tage * 24.0
        self.dt_h = dt_h
        self.kapazitaet_attr = kapazitaet_attr

        # Zustand
        self.e_nenn_mwh = float(net.storage.at[speicher_index, "max_e_mwh"])
        self.soh = soh_start
        self.efc = 0.0
        self.soh_verlust_zyk = 0.0
        self.soh_verlust_kal = 0.0

        # Zähler des laufenden Intervalls
        self.durchsatz_mwh = 0.0
        self.zeit_h = 0.0
        self.last_time_step = None

        self._kapazitaet_setzen(net)

    # --- pandapower-Schnittstelle ------------------------------------------
    def time_step(self, net, time):
        # Zählen: Leistung des letzten Schritts (Ergebnis des letzten Lastflusses)
        if self.last_time_step is not None:
            dt_h = (time - self.last_time_step) * self.dt_h
            p_mw = float(net.res_storage.at[self.speicher_index, "p_mw"])
            self.durchsatz_mwh += abs(p_mw) * dt_h
            self.zeit_h += dt_h
        self.last_time_step = time

        # Altern: nur wenn das Intervall voll ist
        if self.zeit_h >= self.intervall_h - 1e-9:
            self.alterung_anwenden(net)

    def is_converged(self, net) -> bool:
        # keine Regelaufgabe -> nie zusätzliche Lastflüsse
        return True

    # --- Alterung ------------------------------------------------------------
    def alterung_anwenden(self, net) -> None:
        """Alterung aus den Zählern des laufenden Intervalls anwenden, Zähler leeren."""
        d_zyk = soh_verlust_zyklisch(self.durchsatz_mwh, self.e_nenn_mwh, self.param)
        d_kal = soh_verlust_kalendarisch(self.zeit_h, self.param)
        self.efc += vollzyklen(self.durchsatz_mwh, self.e_nenn_mwh)
        self.soh_verlust_zyk += d_zyk
        self.soh_verlust_kal += d_kal
        self.soh -= d_zyk + d_kal
        self.durchsatz_mwh = 0.0
        self.zeit_h = 0.0
        self._kapazitaet_setzen(net)

    def _kapazitaet_setzen(self, net) -> None:
        """Kapazität = E_nenn · SOH in net.storage und im Betriebs-Controller setzen."""
        kapazitaet = self.e_nenn_mwh * self.soh
        idx = self.speicher_index
        net.storage.at[idx, "max_e_mwh"] = kapazitaet
        net.storage.at[idx, "soh"] = self.soh
        net.storage.at[idx, "efc"] = self.efc
        net.storage.at[idx, "soh_verlust_zyk"] = self.soh_verlust_zyk
        net.storage.at[idx, "soh_verlust_kal"] = self.soh_verlust_kal
        if self.betriebs_controller is not None:
            setattr(self.betriebs_controller, self.kapazitaet_attr, kapazitaet)

    def __str__(self):
        return f"AlterungsController [storage {self.speicher_index}]"


# ---------------------------------------------------------------------------
# 4. Abschluss nach der Simulation
# ---------------------------------------------------------------------------
def alterung_abschliessen(net) -> None:
    """Angebrochenes Intervall aller AlterungsController im Netz anwenden.

    Nach run_timeseries aufrufen, damit SOH und Kapazität in net.storage den
    Stand am Simulationsende zeigen (auch wenn der Lauf kürzer als das Intervall war).
    """
    if "controller" not in net or net.controller.empty:
        return
    for ctrl in net.controller.object:
        if not isinstance(ctrl, AlterungsController) or ctrl.last_time_step is None:
            continue
        # letzter Zeitschritt: auf ihn folgt kein time_step mehr, der ihn zählt
        p_mw = float(net.res_storage.at[ctrl.speicher_index, "p_mw"])
        ctrl.durchsatz_mwh += abs(p_mw) * ctrl.dt_h
        ctrl.zeit_h += ctrl.dt_h
        ctrl.last_time_step = None  # verhindert doppeltes Zählen bei erneutem Aufruf
        ctrl.alterung_anwenden(net)
