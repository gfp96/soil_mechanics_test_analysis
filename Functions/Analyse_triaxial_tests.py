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

def analyse_triaxial_test(folder_files, filename, folder_results, filename_results, height0_mm, surface0_mm2, volume0_mm3, test_p0_kPa,
                            columns_in = ["deplacement_mm", "effort_vertical_kn", "pression_laterale_kpa", "volume"],
                            # columns_out = ["time_s", "displacement_mm", "vertical_force_kn", "confining_pressure_kpa"],
                            window1 = 100, # size of the window for initial sliding mean
                            coef_confing_pressure = 0.1, # coefficient to define section of test with correct confining pressure (between test_p0_kPa*coef_confing_pressure and test_p0_kPa/coef_confing_pressure)
                            debugging_mode = False):
    """
    This function analyses a .res triaxial test file and returns soil parameters and a clean version of the file in csv format
    """
    # Step 1 : get rough data from file
    res_file = os.path.join(folder_files, filename)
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
    
    # Stage 3 : find zero point in triaxial test from deviatoric stress
    Update_df(df, "eff_vert_diff", np.diff(df["effort_vertical_kn_avg"], prepend = 0.0)) #df["effort_vertical_kn_avg"].iloc[0]))
    # Take earliest point above threshold as zero point
    # threshold_start_shearing = np.nanmean(np.abs(df["eff_vert_diff"])), # threshold on vertical force to find zero point
    df_testpressure = df[(df["pression_laterale_kpa"]>test_p0_kPa*(1-coef_confing_pressure))&(df["pression_laterale_kpa"]<test_p0_kPa*(1+coef_confing_pressure))] # selection of df at correct pressure
    ind_start_shear = np.argmax(df_testpressure["eff_vert_diff"])+df_testpressure.index[0] # index of start of shearing phase (zero point) - add index of df_testpressure to get index in complete df

    
    outdf = pd.DataFrame({
        "time_s": np.array(df["temps_ecoule_s"].iloc[ind_start_shear:]-df["temps_ecoule_s"].iloc[ind_start_shear], dtype=float),
        "displacement_m": np.array(df["deplacement_mm"].iloc[ind_start_shear:]-df["deplacement_mm"].iloc[ind_start_shear], dtype=float)*1e-3,
        "vertical_force_N": np.array(df["effort_vertical_kn"].iloc[ind_start_shear:], dtype=float)*1e3,
        "confining_pressure_Pa": np.array(df["pression_laterale_kpa"].iloc[ind_start_shear:], dtype=float)*1e3,
        "axial_strain":np.array((df['deplacement_mm'].iloc[ind_start_shear:]-df['deplacement_mm'].iloc[ind_start_shear])/height0_mm, dtype=float),
        "volumetric_strain":np.array((df['volume'].iloc[ind_start_shear:]-df['volume'].iloc[ind_start_shear]), dtype=float)/volume0_mm3,
        "q_Pa": np.array((df["effort_vertical_kn"].iloc[ind_start_shear:])/(surface0_mm2/1e6), dtype=float)*1e3
    })
    # Add derivative columns
    Update_df(outdf, "sigv_Pa", np.array(outdf["q_Pa"]+outdf["confining_pressure_Pa"], dtype=float))  # 
    Update_df(outdf, "p_Pa", np.array((2*outdf["confining_pressure_Pa"]+outdf["sigv_Pa"])/3, dtype=float), 2)  # 
    
    
    if debugging_mode:
        # add diff to df
        Update_df(outdf, "eff_vert_diff", np.diff(outdf["vertical_force_N"], prepend = 0.0)) #df["effort_vertical_kn_avg"].iloc[0]))
        # Compute complete df of interpreted input data
        indf = pd.DataFrame({
            "time_s": np.array(df["temps_ecoule_s"], dtype=float),
            "displacement_m": np.array(df["deplacement_mm"], dtype=float)*1e-3,
            "vertical_force_N": np.array(df["effort_vertical_kn"], dtype=float)*1e3,
            "confining_pressure_Pa": np.array(df["pression_laterale_kpa"], dtype=float)*1e3,
            "axial_strain":np.array((df['deplacement_mm'])/height0_mm, dtype=float),
            "volumetric_strain":np.array((df['volume']), dtype=float)/volume0_mm3,
            "q_Pa": np.array((df["effort_vertical_kn"])/(surface0_mm2/1e6), dtype=float)*1e3
        })
        # Add derivative columns
        Update_df(indf, "eff_vert_diff", np.diff(indf["vertical_force_N"], prepend = 0.0)) #df["effort_vertical_kn_avg"].iloc[0]))
        Update_df(indf, "sigv_Pa", np.array(indf["q_Pa"]+indf["confining_pressure_Pa"], dtype=float))  # 
        Update_df(indf, "p_Pa", np.array((2*indf["confining_pressure_Pa"]+indf["sigv_Pa"])/3, dtype=float), 2)  # 
        # Define couples of columns to be plotted
        plot_couples = [["axial_strain", "confining_pressure_Pa"], ["axial_strain", "sigv_Pa"], ["axial_strain", "q_Pa"], ["axial_strain", "volumetric_strain"], ["p_Pa", "q_Pa"], ["axial_strain", "eff_vert_diff"]]
        # plot figures for these values, comparing rough and clean data
        Set_graph_params()
        mpl.rc('font',family="Times New Roman")
        colours = sns.color_palette("colorblind", n_colors=indf.shape[1])
        # declare graph for timeseries of all columns
        fig, ax = plt.subplots(1,1, tight_layout=True, figsize = (16, 10))
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Measured value")
        ax.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
        ax.grid(visible = True, which = "major", color = "grey")
        for i, column in enumerate(outdf.columns[1:]):  # Skip the first column (time_s)
            ax.plot(indf["time_s"].iloc[::window1], indf[column].iloc[::window1], label = f"{column} - rough", linestyle = linestyles[1], marker = markers[i], color = colours[i], markevery = 0.1, alpha = 0.3)
            ax.plot(outdf["time_s"].iloc[::window1], outdf[column].iloc[::window1], label = f"{column} - clean", linestyle = linestyles[0], marker = markers[i], color = colours[i], markevery = 0.1)
        ax.legend()
        for i, couple in enumerate(plot_couples):
            fig, ax = plt.subplots(1,1, tight_layout=True, figsize = (16, 10))
            ax.set_xlabel(f"{couple[0]}")
            ax.set_ylabel(f"{couple[1]}")
            ax.plot(indf[couple[0]].iloc[::window1], indf[couple[1]].iloc[::window1], label = f"rough", linestyle = linestyles[1], marker = markers[i], color = colours[i], markevery = 0.1, alpha = 0.3)
            ax.plot(outdf[couple[0]].iloc[::window1], outdf[couple[1]].iloc[::window1], label = f"clean", linestyle = linestyles[0], marker = markers[i], color = colours[i], markevery = 0.1)
            ax.legend()
        fig, ax = plt.subplots(1,1, tight_layout=True, figsize = (16, 10))
        ax.set_xlabel("Axial strain [-]")
        ax.set_ylabel("effort_vertical_kn")
        #TODO plot effort_vertical_kn and compare to diff to check sense in the choice of start point
        plt.show()
        plt.close()
    pass
