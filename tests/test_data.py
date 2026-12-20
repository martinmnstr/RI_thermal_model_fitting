import numpy as np
import pandas as pd

from rcfit.data import internal_gains, parse_case, room_heat


def test_parse_case_reads_all_tokens():
    name = "age1_Use0002_setB1_masshea_size120_SoProt1_roo2_BSE2_vent0_61_rot045_wetPari.csv"
    case = parse_case(name)
    assert case["mass"] == "hea" and case["roo"] == "2" and case["acr"] == "61"
    assert case["rot"] == "045" and case["wet"] == "Pari"


def test_room_heat_splits_total_and_keeps_it():
    df = pd.DataFrame(
        {
            "dist_thP": [3.0, 2.0, 1.0, 2.0],
            # no flow logged in the last two steps: heat is still kept (real-data quirk)
            "dist_Vol": [500.0, 500.0, 0.0, 0.0],
            "dist_Tflow_store_ufh": [35.0, 35.0, 35.0, 35.0],
            "room_1_a_valve": [1.0, 0.0, 1.0, 0.0],
            "room_1_a_Tret": [25.0, 25.0, 35.0, 25.0],  # drop 10 K (0 K in step 3)
            "room_2_b_valve": [1.0, 1.0, 1.0, 0.0],
            "room_2_b_Tret": [30.0, 30.0, 35.0, 30.0],  # drop 5 K (0 K in step 3)
        }
    )
    heat = room_heat(df, ["room_1_a", "room_2_b"])
    np.testing.assert_allclose(heat["room_1_a"], [2.0, 0.0, 0.5, 1.0])  # 3: valves, 4: equal
    np.testing.assert_allclose(heat["room_2_b"], [1.0, 2.0, 0.5, 1.0])
    np.testing.assert_allclose(heat.sum(axis=1), df["dist_thP"])


def test_internal_gains_of_merged_rooms_go_to_living():
    df = pd.DataFrame(
        {
            "room_5_living_ihs": [100.0, 200.0],
            "room_6_dining_ihs": [1000.0, 0.0],  # merged (no Tair): added to living
            "room_7_kitchen_ihs": [np.nan, 500.0],
            "room_3_sleep_ihs": [50.0, 50.0],
        }
    )
    gains = internal_gains(df, ["room_3_sleep", "room_5_living"])
    np.testing.assert_allclose(gains["room_5_living"], [1.1, 0.7])
    np.testing.assert_allclose(gains["room_3_sleep"], [0.05, 0.05])
