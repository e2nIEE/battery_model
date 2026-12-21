from types import SimpleNamespace

import pandapower as pp
import pandas as pd
import pytest
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries

from storage_controller_FB_AbA.alterungs_controller import (
    AlterungsController,
    AlterungsParameter,
    alterung_abschliessen,
    lebensdauer_jahre,
    soh_verlust_kalendarisch,
    soh_verlust_zyklisch,
    vollzyklen,
)

P = AlterungsParameter(soh_eol=0.8, n_zyklen_eol=6000, t_kal_jahre=15)


# --- Formeln -----------------------------------------------------------------
def test_ein_vollzyklus():
    # 1 MWh laden + 1 MWh entladen bei E_nenn = 1 MWh = 1 Vollzyklus
    assert vollzyklen(2.0, 1.0) == pytest.approx(1.0)
    assert soh_verlust_zyklisch(2.0, 1.0, P) == pytest.approx(0.2 / 6000)


def test_ein_jahr_kalendarisch():
    assert soh_verlust_kalendarisch(8760.0, P) == pytest.approx(0.2 / 15)


def test_lebensdauer():
    assert lebensdauer_jahre(0.2 / 15, P) == pytest.approx(15)
    assert lebensdauer_jahre(0.0, P) == float("inf")


# --- Controller im Mini-Netz -------------------------------------------------
P_MW, E_MWH, TAGE = 0.5, 1.0, 3
SCHRITTE = 96 * TAGE


def _mini_netz():
    """Ext. Netz - Leitung - Speicher, Speicher lädt konstant mit P_MW."""
    net = pp.create_empty_network()
    b0, b1 = pp.create_bus(net, 20.0), pp.create_bus(net, 20.0)
    pp.create_ext_grid(net, b0)
    pp.create_line(net, b0, b1, length_km=1.0, std_type="NA2XS2Y 1x95 RM/25 12/20 kV")
    idx = pp.create_storage(net, b1, p_mw=0.0, max_e_mwh=E_MWH)
    profil = pd.DataFrame({idx: [P_MW] * SCHRITTE})
    ConstControl(net, "storage", "p_mw", element_index=[idx], data_source=DFData(profil),
                 profile_name=[idx])
    return net, idx


def _rechne(net):
    ow = OutputWriter(net, range(SCHRITTE), output_path=None)
    ow.log_variable("storage", "soh")
    run_timeseries(net, time_steps=range(SCHRITTE), verbose=False)
    return ow.output["storage.soh"]


def _verlust_pro_tag():
    # 1 Tag = 24 h laden mit P_MW
    return soh_verlust_zyklisch(P_MW * 24, E_MWH, P) + soh_verlust_kalendarisch(24, P)


def test_alterung_nur_an_intervallgrenzen():
    net, idx = _mini_netz()
    betrieb = SimpleNamespace(max_e_mwh=E_MWH)  # Platzhalter für einen Betriebs-Controller
    AlterungsController(net, idx, betriebs_controller=betrieb, param=P, intervall_tage=1)
    soh = _rechne(net)[idx]
    d = _verlust_pro_tag()

    # Treppe: konstant innerhalb eines Tages, Stufe genau bei Schritt 96 und 192
    assert soh.loc[0:95].eq(1.0).all()
    assert soh.loc[96:191].eq(soh.loc[96]).all()
    assert soh.loc[96] == pytest.approx(1.0 - d)
    assert soh.loc[192] == pytest.approx(1.0 - 2 * d)

    # Abschluss wendet den letzten (vollen) Tag an, inkl. letztem Zeitschritt
    alterung_abschliessen(net)
    assert net.storage.at[idx, "soh"] == pytest.approx(1.0 - 3 * d)
    assert net.storage.at[idx, "efc"] == pytest.approx(P_MW * 24 * TAGE / (2 * E_MWH))
    # Kapazität an Tabelle und Betriebs-Controller weitergegeben
    assert net.storage.at[idx, "max_e_mwh"] == pytest.approx(E_MWH * (1.0 - 3 * d))
    assert betrieb.max_e_mwh == pytest.approx(E_MWH * (1.0 - 3 * d))

    # zweiter Aufruf zählt nichts doppelt
    alterung_abschliessen(net)
    assert net.storage.at[idx, "soh"] == pytest.approx(1.0 - 3 * d)


def test_soh_start_setzt_kapazitaet():
    net, idx = _mini_netz()
    betrieb = SimpleNamespace(max_e_mwh=E_MWH)
    AlterungsController(net, idx, betriebs_controller=betrieb, param=P, soh_start=0.8)
    assert net.storage.at[idx, "max_e_mwh"] == pytest.approx(0.8 * E_MWH)
    assert betrieb.max_e_mwh == pytest.approx(0.8 * E_MWH)


def test_ausgeschaltet_keine_alterung():
    net, idx = _mini_netz()
    AlterungsController(net, idx, param=P, intervall_tage=1, in_service=False)
    _rechne(net)
    alterung_abschliessen(net)
    assert net.storage.at[idx, "soh"] == 1.0
    assert net.storage.at[idx, "max_e_mwh"] == E_MWH
