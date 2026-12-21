import numpy as np
import pandas as pd
from pandapower import control
from pandapower import topology as top
from storage_controller_FB_AbA.storage_controller_boundaries import (
    StorageControllerBoundaries,
)


class Storage(control.basic_controller.Controller):
    """
        class of a Storage-Controller
    """

    def __init__(self, net, element_index, data_source=None, p_profile=None, in_service=True,
                 recycle=False, order=0, level=0, steps_per_day=96, dt_h=0.25, boundaries=None,**kwargs):
        super().__init__(net, in_service=in_service, recycle=recycle, order=order, level=level,
                         initial_run=True)

        # read generator attributes from net
        self.element_index = element_index
        self.bus = net.storage.at[element_index, "bus"]
        self.p_mw = net.storage.at[element_index, "p_mw"]
        self.q_mvar = net.storage.at[element_index, "q_mvar"]
        self.sn_mva = net.storage.at[element_index, "sn_mva"]
        self.name = net.storage.at[element_index, "name"]
        self.gen_type = net.storage.at[element_index, "type"]
        self.in_service = net.storage.at[element_index, "in_service"]
        self.applied = False
        self.boundaries = boundaries or StorageControllerBoundaries()

        # specific attributes
        self.max_e_mwh = net.storage.at[element_index, "max_e_mwh"]
        self.soc_percent = net.storage.at[element_index, "soc_percent"] = 50

        # profile attributes
        self.data_source = data_source
        self.p_profile = p_profile
        self.last_time_step = None

        self.p_diff = float("inf")
        self.p_set = self.p_mw

        #zur Berechnung der Schwellenwerte fü das Laden/Entladen:
        self.load_p_mw_list = []
        self.sgen_p_mw_list = []

        # zur Berechnung der Schwellenwerte fuer das Laden/Entladen:
        self.dt_h = dt_h  # Dauer eines Zeitschritts [h]
        self.steps_per_day = steps_per_day

        # Zeitreihen für Prognose des kommenden Tages:
        self.load_p_mw_series = None
        self.sgen_p_mw_series = None

        self.threshold_day = None  # Tag, fuer den die Schwellen gelten
        self.load_threshold = float("inf")  # inf -> kein Eingriff
        self.sgen_threshold = float("inf")


    def get_stored_ernergy(self):
        # calculating the stored energy
        return self.max_e_mwh * self.soc_percent / 100


    def is_converged(self, net):
        # check if controller already was applied
        # return self.p_diff < 1e-4
        return self.applied


    def write_to_net(self, net):
        # write p, q and soc_percent to bus within the net
        net.storage.at[self.element_index, "p_mw"] = self.p_mw
        net.storage.at[self.element_index, "q_mvar"] = self.q_mvar
        net.storage.at[self.element_index, "soc_percent"] = self.soc_percent


    def calculate_thresholds(self, net):
        """Schwellenwerte aus den Zeitreihenprofilen des kommenden Tages bestimmen."""
        if self.data_source is None or self.max_e_mwh in (None, 0):
            return

        #Summenprofile erstellen
        if self.load_p_mw_series is None:
            mg = top.create_nxgraph(net, include_trafos=False, include_trafo3ws=False)
            bus_index = set(top.connected_component(mg, self.bus))
            p_mw_series = {"load": {}, "sgen": {}}
            for i in ("load", "sgen"):
                idx = net[i].index[net[i].bus.isin(bus_index)]
                for index in idx:
                    if index in self.data_source[(i, "p_mw")].columns:
                        p_mw_series[i][index] = self.data_source[(i, "p_mw")].loc[:, index]
                if p_mw_series[i]:
                    series = pd.DataFrame(p_mw_series[i]).sum(axis=1).to_numpy()
                else:
                    series = np.zeros(len(self.data_source[(i, "p_mw")]))
                setattr(self, f"{i}_p_mw_series", series)

        #eine Entscheidungsfindung pro Tag:
        t = self.current_time_step
        day = t // self.steps_per_day
        if day == self.threshold_day:
            return
        self.threshold_day = day

        #Reichweite für Entladen und Laden
        e_discharge = self.max_e_mwh * self.soc_percent / 100
        e_charge = self.max_e_mwh * (100.0 - self.soc_percent) / 100

        e_step = self.sn_mva * self.dt_h  # Energie eines Volllast-Schritts
        n_discharge = int(e_discharge / e_step)
        n_charge = int(e_charge / e_step)

        #Schwellenwertsberechnung
        load_window = self.load_p_mw_series[t:t + self.steps_per_day]
        sgen_window = self.sgen_p_mw_series[t:t + self.steps_per_day]

        self.load_threshold = (float(np.quantile(load_window, self.boundaries.peak_shaving_load_quantile))
                               if load_window.size else float("inf"))
        self.sgen_threshold = (float(np.quantile(sgen_window, self.boundaries.peak_shaving_sgen_quantile))
                               if sgen_window.size else float("inf"))

    def calculate_p_mw(self, net):
        #alle Bus-indizes der geleichen Netzebene ermitteln:
        mg = top.create_nxgraph(net, include_trafos=False, include_trafo3ws=False)
        bus_index = set(top.connected_component(mg, self.bus))

        p_load = net.load[net.load.bus.isin(bus_index)].p_mw.sum()
        load_diff = p_load - self.load_threshold

        p_sgen = net.sgen[net.sgen.bus.isin(bus_index)].p_mw.sum()
        sgen_diff = p_sgen - self.sgen_threshold

        #Berechnung der soc-Bedingten Leistungsgrenzen:
        e_mwh_discharge = self.max_e_mwh * self.soc_percent / 100.0 #verfügbare Energie zum entladen
        p_max_discharge = -e_mwh_discharge / 0.25 #maximal tragbare Entladeleistung unter Annahme von 15-Minütigen Zeitschritten

        e_mwh_charge = self.max_e_mwh * (100.0 - self.soc_percent) / 100.0 #vom Speicher aufnehmbare Energie
        p_max_charge = e_mwh_charge / 0.25 #maximal tragbare Ladeleistung unter Annahme von 15-Minütigen Zeitschritten

        if load_diff > self.boundaries.peak_shaving_power_difference_mw and load_diff > sgen_diff:
            p_mw = max(-load_diff, p_max_discharge, -self.sn_mva)

        elif sgen_diff > self.boundaries.peak_shaving_power_difference_mw and sgen_diff > load_diff:
            p_mw = min(sgen_diff, p_max_charge, self.sn_mva)

        else:
            p_mw = 0

        return p_mw


    def time_step(self, net, time):
        self.current_time_step = time
        # keep track of the soc (assuming time is given in 15min values)
        if self.last_time_step is not None:
            # The amount of Energy produce or consumed in the last timestep is added relative to the
            # maximum of the possible stored energy
            self.soc_percent += (self.p_mw * (time - self.last_time_step) * 15 / 60) / self.max_e_mwh * 100
            self.soc_percent = min(100.0, max(0.0, self.soc_percent))
        self.last_time_step = time

        # read new values from a profile
        self.calculate_thresholds(net)
        self.p_set = self.calculate_p_mw(net)

        self.applied = False  # reset applied variable"
        self.p_diff = float("inf")


    def control_step(self, net):
        '''
        p_mw_new = self.calculate_p_mw(net)
        self.p_diff = abs(p_mw_new - self.p_mw)
        self.p_mw = p_mw_new'''

        # Call write_to_net and set the applied variable True
        self.p_mw = self.p_set
        self.write_to_net(net)
        self.applied = True
