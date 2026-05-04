import os
import sys
import pandas as pd
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
import seaborn as sns
sys.path.append("03_lab_management\Python_soil_analysis\Functions")
from Plot_triaxial_tests import read_res_file
from General_functions import Update_df, Ensure_dir
from graph_parameters import Set_graph_params, linestyles, markers

def analyse_triaxial_test(folder_files, filename, folder_results, filename_results, surface_mm2, volume_mm3,
                            columns_in = ["deplacement_mm", "effort_vertical_kn", "pression_laterale_kpa", "volume"],
                            # columns_out = ["time_s", "displacement_mm", "vertical_force_kn", "confining_pressure_kpa"],
                            window1 = 10, # size of the window for initial sliding mean
                            debugging_mode = False):
    """
    This function analyses a .res triaxial test file and returns soil parameters and a clean version of the file in csv format
    """
    # Step 1 : get rough data from file
    res_file = os.path.join(folder_files, filename)
    # parser = argparse.ArgumentParser(description='Plot soil triaxial test results from a .res file.')
    # parser.add_argument('--res-file', help='Path to the .res file containing the data.')
    # parser.add_argument('--output-dir', help='Directory where plots will be saved.')
    # args, _ = parser.parse_known_args()

    # res_file = res_file or args.res_file
    # output_dir = output_dir or args.output_dir
    # if not res_file or not output_dir:
    #     res_file, output_dir = prompt_for_paths()
    df = read_res_file(res_file)

    # check column names and update if needed
    # Check vertical force
    if "effort_vertical_1_kn" in df.columns and "effort_vertical_kn" not in df.columns:
        df.rename(columns={"effort_vertical_1_kn": "effort_vertical_kn"}, inplace=True)
    # Check lateral pressure
    if "pression_laterale_1_mpa" in df.columns:
        df.rename(columns={"pression_laterale_1_mpa": "pression_laterale_kpa"}, inplace=True)
        df["pression_laterale_kpa"] = df["pression_laterale_kpa"]*1e3 # Convert lateral pressure to kPa
    elif "pression_laterale_mpa" in df.columns:
        df.rename(columns={"pression_laterale_mpa": "pression_laterale_kpa"}, inplace=True)
        df["pression_laterale_kpa"] = df["pression_laterale_kpa"]*1e3 # Convert lateral pressure to kPa
    else:
        print(f"No lateral pressure column found in {res_file}")

    # Stage 2: sliding average of important data
    for column in columns_in:
        df[column+"_avg"] = df[column].rolling(window=window1, min_periods=1).mean()
    
    # Stage 3 : find zero point in triaxial test
    Update_df(df, "eff_vert_diff", np.diff(df["effort_vertical_kn_avg"], prepend = df["effort_vertical_kn_avg"].iloc[0]))
    # Take earliest point above threshold as zero point
    threshold_start_shearing = 0.1*np.nanmean(np.abs(df["effort_vertical_kn_avg"])), # threshold on vertical force to find zero point
    ind_start_shear = df[df["eff_vert_diff"] > threshold_start_shearing].index[0]
