"""Battery-Pack-Controller: koppelt das physikalische battery_pack_model an einen Betriebs-Controller.

Aufgabenteilung
---------------
- Betriebs-Controller (level 0): entscheidet die Leistung und schreibt sie nach net.storage.p_mw.
- BatteryPackController (level 1, läuft danach): lässt das Modell mit dieser Leistung einen
  Zeitschritt rechnen und gibt SOC und Kapazität an den Betriebs-Controller zurück. Dessen
  eigene SOC-Bilanz wird dabei überschrieben.

Bezugsgrößen
------------
Das Modell bezieht seinen SOC immer auf die Nennkapazität. Der Betriebs-Controller braucht ihn
bezogen auf die aktuelle Kapazität, sonst lädt ein gealterter Speicher weiter bis 100 % der
Nennkapazität. Deshalb wird umgerechnet:
    max_e_mwh = E_nenn · SOH,   SOC_betrieb = SOC_modell / SOH
Annahme: Der Kapazitätsverlust fällt am oberen Ende des SOC-Bereichs weg.

Ersetzt den AlterungsController; beide zusammen würden die Alterung doppelt zählen.
"""

from dataclasses import dataclass

from battery_pack_model.battery_pack_coupling import StorageSimulator
from pandapower.control.basic_controller import Controller


@dataclass
class BatteryPackParameter:
    """Kenndaten des Battery Packs.

    nennspannung_v : DC-Nennspannung des Packs [V]; bestimmt die Zellen in Reihe
    umgebungstemperatur_k : Umgebungstemperatur [K]
    rueckwirkung : True = Alterung verkleinert die nutzbare Kapazität im Betrieb;
        False = Kapazität bleibt auf dem Startwert (Vergleichslauf mit gleicher Batteriephysik)
    """

    nennspannung_v: float = 1300.0
    umgebungstemperatur_k: float = 298.15
    rueckwirkung: bool = True


class BatteryPackController(Controller):
    """Rechnet SOC und Alterung eines Speichers mit dem battery_pack_model.

    Nach dem Betriebs-Controller anlegen, denn dieser setzt den Start-SOC in net.storage.

    Parameter
    ---------
    net : pandapowerNet
        Netz mit dem Speicher; max_e_mwh ist dabei die Nennkapazität [MWh].
    speicher_index : int
        Index in net.storage.
    betriebs_controller : Controller
        Controller mit den Attributen soc_percent [%] und max_e_mwh [MWh].
    param : BatteryPackParameter | None
        Kenndaten des Packs; None = Standardwerte.
    soh_start : float
        SOH zu Beginn [-]. Setzt nur den Kapazitätsverlust; Innenwiderstand und
        Alterungsgeschwindigkeit entsprechen weiter einer neuen Zelle.
    dt_h : float
        Zeitschrittlänge [h].
    order, level : int
        level muss über dem des Betriebs-Controllers liegen.
    """

    def __init__(self, net, speicher_index: int, betriebs_controller,
                 param: BatteryPackParameter | None = None, soh_start: float = 1.0,
                 dt_h: float = 0.25, order: int = 0, level: int = 1,
                 in_service: bool = True, **kwargs):
        if not 0.0 < soh_start <= 1.0:
            raise ValueError("soh_start muss in (0, 1] liegen.")
        # recycle als Dict: nur die Busleistungen ändern sich, die Netzmatrix bleibt gleich
        super().__init__(net, in_service=in_service, order=order, level=level, initial_run=False,
                         recycle={"trafo": False, "gen": False, "bus_pq": True}, **kwargs)
        self.speicher_index = speicher_index
        self.betriebs_controller = betriebs_controller
        self.param = param or BatteryPackParameter()
        self.soh_start = soh_start
        self.dt_h = dt_h
        self.e_nenn_mwh = float(net.storage.at[speicher_index, "max_e_mwh"])
        self.efc = 0.0
        self.applied = False

        # Start-SOC auf die Nennkapazität umrechnen; der Simulator liest ihn aus net.storage
        net.storage.at[speicher_index, "soc_percent"] = betriebs_controller.soc_percent * soh_start
        self.simulator = StorageSimulator(
            net,
            configs={speicher_index: {
                "nominal_voltage": self.param.nennspannung_v,
                "ambient_temperature": self.param.umgebungstemperatur_k,
            }},
            time_step=dt_h * 3600.0,
        )
        self.pack = self.simulator.coupling.battery_packs[speicher_index]
        self.pack.state.capacity_loss = (1.0 - soh_start) * self.pack.params.nominal_capacity
        self.zustand_schreiben(net)

    @property
    def soh(self) -> float:
        """Aktueller SOH [-] = Restkapazität / Nennkapazität der Zelle."""
        return 1.0 - self.pack.state.capacity_loss / self.pack.params.nominal_capacity

    # --- pandapower-Schnittstelle ------------------------------------------
    def time_step(self, net, time):
        # läuft nach dem time_step des Betriebs-Controllers und ersetzt dessen SOC-Bilanz
        self.zustand_schreiben(net)
        self.applied = False

    def control_step(self, net):
        if self.simulator.net is not net:
            raise RuntimeError("Das Netz wurde nach dem Anlegen des BatteryPackControllers kopiert. "
                               "Bitte das Netz mit baue_netz neu erzeugen.")
        idx = self.speicher_index
        # liest p_mw (Sollwert), schreibt die Ist-Leistung zurück
        self.simulator.simulate_step()
        # Äquivalente Vollzyklen, nur zur Anzeige: 1 Vollzyklus = 2 · E_nenn Energiedurchsatz
        durchsatz_mwh = abs(float(net.storage.at[idx, "p_mw"])) * self.dt_h
        self.efc += durchsatz_mwh / (2.0 * self.e_nenn_mwh)
        # Geloggt wird der SOC am Schrittanfang, wie bei den Läufen ohne Batteriemodell
        net.storage.at[idx, "soc_percent"] = self.betriebs_controller.soc_percent
        self.applied = True

    def is_converged(self, net) -> bool:
        return self.applied

    # --- Übergabe an Netz und Betriebs-Controller ----------------------------
    def zustand_schreiben(self, net) -> None:
        """SOC, Kapazität, SOH und EFC in net.storage und im Betriebs-Controller setzen."""
        faktor = self.soh if self.param.rueckwirkung else self.soh_start
        kapazitaet = self.e_nenn_mwh * faktor
        soc = min(100.0, max(0.0, 100.0 * self.pack.state.soc / faktor))
        idx = self.speicher_index
        net.storage.at[idx, "soc_percent"] = soc
        net.storage.at[idx, "max_e_mwh"] = kapazitaet
        net.storage.at[idx, "soh"] = self.soh
        net.storage.at[idx, "efc"] = self.efc
        self.betriebs_controller.soc_percent = soc
        self.betriebs_controller.max_e_mwh = kapazitaet

    def __str__(self):
        return f"BatteryPackController [storage {self.speicher_index}]"


def batterie_abschliessen(net) -> None:
    """Endstand aller BatteryPackController nach net.storage schreiben.

    Nach run_timeseries aufrufen: Während der Simulation steht dort der Stand am Schrittanfang.
    """
    if "controller" not in net or net.controller.empty:
        return
    for ctrl in net.controller.object:
        if isinstance(ctrl, BatteryPackController):
            ctrl.zustand_schreiben(net)
