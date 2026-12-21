from pandapower import control
from storage_controller_FB_AbA.storage_controller_boundaries import (
    StorageControllerBoundaries,
)


class Storage(control.basic_controller.Controller):
    """
        class of a Storage-Controller
    """

    def __init__(self, net, element_index, data_source=None, p_profile=None, in_service=True,
                 recycle=False, order=0, level=0, boundaries=None, **kwargs):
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


    def calculate_p_mw(self, net):
        bus_index = self.bus
        if net.res_bus.empty or bus_index not in net.res_bus.index:
            return 0.0

        p_mw_diff = net.sgen.p_mw[net.sgen.bus == bus_index].sum() - net.load.p_mw[net.load.bus == bus_index].sum()

        #Berechnung der soc-Bedingten Leistungsgrenzen:
        e_mwh_discharge = self.max_e_mwh * self.soc_percent / 100.0 #verfügbare Energie zum entladen
        p_max_discharge = -e_mwh_discharge / 0.25 #maximal tragbare Entladeleistung unter Annahme von 15-Minütigen Zeitschritten

        e_mwh_charge = self.max_e_mwh * (100.0 - self.soc_percent) / 100.0 #vom Speicher aufnehmbare Energie
        p_max_charge = e_mwh_charge / 0.25 #maximal tragbare Ladeleistung unter Annahme von 15-Minütigen Zeitschritten


        if p_mw_diff > self.boundaries.pv_power_difference_mw:
            if self.soc_percent < self.boundaries.pv_maximum_charge_soc_percent:
                p_mw = min(p_mw_diff, p_max_charge, self.sn_mva) #Einhaltung der soc-Grenzen beim Laden
            else:
                p_mw = 0
        elif p_mw_diff < self.boundaries.pv_power_difference_mw:
            if self.soc_percent > self.boundaries.pv_minimum_discharge_soc_percent:
                p_mw = max(p_mw_diff, p_max_discharge, -self.sn_mva) #Einhaltung der soc-Grenzen beim Entladen
            else:
                p_mw = 0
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
