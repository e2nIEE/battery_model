import copy

import pandapower as pp
import pytest
from pandapower.timeseries import OutputWriter, run_timeseries
from storage_controller_FB_AbA.battery_pack_controller import (
    BatteryPackController,
    BatteryPackParameter,
    batterie_abschliessen,
)
from storage_controller_FB_AbA.storage_controller_boundaries import (
    StorageControllerBoundaries,
)
from storage_controller_FB_AbA.voltage_dependent_storage_controller import Storage
from szenario import baue_netz

P_MW, E_MWH = 1.0, 2.0

# Schwellen so, dass der Betriebs-Controller bei ca. 1,0 pu immer lädt bzw. immer entlädt
LADEN = StorageControllerBoundaries(undervoltage_pu=0.5, critical_undervoltage_pu=0.5,
                                    overvoltage_pu=0.6, critical_overvoltage_pu=0.6)
ENTLADEN = StorageControllerBoundaries(undervoltage_pu=1.5, critical_undervoltage_pu=1.5,
                                       overvoltage_pu=1.6, critical_overvoltage_pu=1.6)


def _mini_netz(grenzen, mit_pack=True, **kwargs):
    """Ext. Netz - Leitung - Speicher mit Betriebs-Controller, optional mit Batteriemodell."""
    net = pp.create_empty_network()
    b0, b1 = pp.create_bus(net, 20.0), pp.create_bus(net, 20.0)
    pp.create_ext_grid(net, b0)
    pp.create_line(net, b0, b1, length_km=1.0, std_type="NA2XS2Y 1x95 RM/25 12/20 kV")
    idx = pp.create_storage(net, b1, p_mw=0.0, max_e_mwh=E_MWH, sn_mva=P_MW)
    betrieb = Storage(net, element_index=idx, boundaries=grenzen)
    pack = BatteryPackController(net, idx, betrieb, **kwargs) if mit_pack else None
    return net, idx, betrieb, pack


def _rechne(net, schritte):
    ow = OutputWriter(net, range(schritte), output_path=None)
    ow.log_variable("res_storage", "p_mw")
    ow.log_variable("storage", "soc_percent")
    run_timeseries(net, time_steps=range(schritte), verbose=False)
    batterie_abschliessen(net)
    return ow.output["storage.soc_percent"][0], ow.output["res_storage.p_mw"][0]


@pytest.mark.parametrize("grenzen, vorzeichen", [(LADEN, 1), (ENTLADEN, -1)])
def test_soc_zum_gleichen_zeitpunkt_wie_einfache_bilanz(grenzen, vorzeichen):
    soc_einfach, p_einfach = _rechne(_mini_netz(grenzen, mit_pack=False)[0], 3)
    soc_pack, p_pack = _rechne(_mini_netz(grenzen)[0], 3)
    assert soc_einfach.iloc[0] == soc_pack.iloc[0] == 50.0
    # gleiche Leistung im ersten Schritt, danach nur der kleine Unterschied der Zellspannung
    assert p_pack.iloc[0] == pytest.approx(p_einfach.iloc[0], abs=1e-6)
    assert p_pack.iloc[0] * vorzeichen > 0
    assert soc_pack.iloc[1] == pytest.approx(soc_einfach.iloc[1], abs=1.0)
    assert soc_pack.iloc[1] != soc_einfach.iloc[1]


def test_alterung_und_uebergabe():
    net, idx, betrieb, pack = _mini_netz(LADEN)
    _, p = _rechne(net, 4)
    assert 0.99 < pack.soh < 1.0
    assert net.storage.at[idx, "soh"] == pack.soh
    assert net.storage.at[idx, "efc"] == pytest.approx(p.abs().sum() * 0.25 / (2 * E_MWH))
    assert betrieb.max_e_mwh == net.storage.at[idx, "max_e_mwh"] == pytest.approx(E_MWH * pack.soh)
    assert betrieb.soc_percent == pytest.approx(100 * pack.pack.state.soc / pack.soh)


def test_gealterter_speicher_laedt_nur_bis_restkapazitaet():
    net, idx, betrieb, pack = _mini_netz(LADEN, soh_start=0.8)
    assert betrieb.soc_percent == pytest.approx(50.0)
    assert betrieb.max_e_mwh == pytest.approx(0.8 * E_MWH)
    _rechne(net, 30)
    assert betrieb.soc_percent == pytest.approx(100.0, abs=0.5)
    assert pack.pack.state.soc == pytest.approx(0.8, abs=0.005)


def test_ohne_rueckwirkung_bleibt_kapazitaet_konstant():
    net, idx, betrieb, pack = _mini_netz(LADEN, param=BatteryPackParameter(rueckwirkung=False))
    _rechne(net, 4)
    assert pack.soh < 1.0
    assert betrieb.max_e_mwh == net.storage.at[idx, "max_e_mwh"] == E_MWH


def test_kopiertes_netz_wird_abgelehnt():
    net = _mini_netz(LADEN)[0]
    with pytest.raises(RuntimeError, match="kopiert"):
        pp.runpp(copy.deepcopy(net), run_control=True)


def test_unbekanntes_modell():
    with pytest.raises(ValueError, match="unbekannt"):
        baue_netz("1-MV-rural--0-sw", {}, alterungsmodell="batterie")
