from pandapower import control
from storage_controller_FB_AbA.storage_controller_boundaries import (
    StorageControllerBoundaries,
)


class Storage(control.basic_controller.Controller):
    """
        class of a Storage-Controller
    """

    def __init__(self, net, element_index, data_source=None, p_profile=None, in_service=True,
                 recycle=False, order=0, level=0,  dt_h=0.25, boundaries=None, **kwargs):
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
        self.data_source = data_source.iloc[:, 0]
        self.p_profile = p_profile
        self.dt_h = dt_h
        self.steps_per_day = int(round(24 / dt_h))  # NEU
        self.schedule, self.soc_forecast = {}, {}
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


    def limit_to_soc(self, p_mw, soc_percent, dt_h=0.25):
        # physikalische Grenze: im Zeitschritt nicht mehr laden/entladen als möglich
        p_max_discharge = -self.max_e_mwh * soc_percent / 100.0 / dt_h
        p_max_charge = self.max_e_mwh * (100.0 - soc_percent) / 100.0 / dt_h
        return min(max(p_mw, p_max_discharge), p_max_charge)


    def calculate_p_mw(self, p_mw_diff, soc_percent):
        b = self.boundaries
        thr = b.pv_power_difference_mw
        if p_mw_diff > thr and soc_percent < b.pv_maximum_charge_soc_percent:
            p_mw = min(p_mw_diff, self.sn_mva)        # Laden
        elif p_mw_diff < -thr and soc_percent > b.pv_minimum_discharge_soc_percent:
            p_mw = max(p_mw_diff, -self.sn_mva)       # Entladen
        else:
            p_mw = 0.0
        return self.limit_to_soc(p_mw, soc_percent)

    def create_forecast(self, net, start_time):
        soc = self.soc_percent
        self.schedule, self.soc_forecast = {}, {}
        end = min(start_time + self.steps_per_day, len(self.data_source))
        for t in range(start_time, end):
            p_pv = self.data_source.iloc[t]
            p = self.calculate_p_mw(p_pv - net.load.p_mw[net.load.bus == self.bus].sum(), soc)
            self.schedule[t] = p
            self.soc_forecast[t] = soc
            soc += p * 0.25 / self.max_e_mwh * 100  # kein Clamping nötig, da begrenzt


    def time_step(self, net, time):
        self.current_time_step = time
        # keep track of the soc (assuming time is given in 15min values)
        if self.last_time_step is not None:
            self.soc_percent += (self.p_mw * (time - self.last_time_step) * 15 / 60) / self.max_e_mwh * 100
            self.soc_percent = min(100.0, max(0.0, self.soc_percent))
        self.last_time_step = time

        if time % self.steps_per_day == 0 or time not in self.schedule:
            self.create_forecast(net, time)

        self.p_set = self.schedule.get(time, 0.0)

        self.applied = False  # reset applied variable"
        self.p_diff = float("inf")


    def control_step(self, net):
        '''
        p_mw_new = self.calculate_p_mw(net)
        self.p_diff = abs(p_mw_new - self.p_mw)
        self.p_mw = p_mw_new'''

        # Call write_to_net and set the applied variable True
        self.p_mw = self.limit_to_soc(self.p_set, self.soc_percent)
        self.write_to_net(net)
        self.applied = True

