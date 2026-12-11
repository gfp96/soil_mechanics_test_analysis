import os
import sys
import pandas as pd
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
import seaborn as sns
sys.path.append("03_lab_management\Python_soil_analysis\Functions")
from Plot_rough_triaxial_tests import read_res_file, get_best_x_column
from gfp_prog_tools import Update_df, Ensure_dir, Set_graph_params, Wrap_linestyle, Wrap_marker

def analyse_triaxial_test(folder_files, filename, folder_results, filename_results, height0_mm, surface0_mm2, volume0_mm3, test_p0_kPa, diam_piston_mm,
                            columns_in = ["deplacement_mm", "effort_vertical_kn", "pression_laterale_kpa", "volume"],
                            absolute_confining_pressure = False, # confining pressure is in absolute pressure
                            zero_vertical_force = False, # need to zero values
                            # columns_out = ["time_s", "displacement_mm", "vertical_force_kn", "confining_pressure_kpa"],
                            window_avg = 100, # size of the window for initial sliding mean
                            coef_confing_pressure = 0.1, # coefficient to define section of test with correct confining pressure (between test_p0_kPa*coef_confing_pressure and test_p0_kPa/coef_confing_pressure)
                            coef_vertical_force = 0.1, # coefficient to define section of test with plausible vertical force (< coef_vertical_force*max(effort_vertical_kn))
                            filter_out_end_test = False,
                            debugging_mode = False):
    """
    This function analyses a .res triaxial test file and returns soil parameters and a clean version of the file in csv format
    """
    # Step 1 : get rough data from file
    res_file = os.path.join(folder_files, filename)
    df = read_res_file(res_file)
    nb_lines_df = df.shape[0]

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
    # Check x axis parameter
    xcol = get_best_x_column(df)
    # Check if absolute pressure used for confining pressure
    if absolute_confining_pressure:
        df["pression_laterale_kpa"] = np.array(df["pression_laterale_kpa"]-101.325, dtype=float)
    # check if vertical needs to be zeroed
    if zero_vertical_force:
        df["effort_vertical_kn"] = np.array(df["effort_vertical_kn"]-np.nanmedian(df["effort_vertical_kn"].iloc[0:10]), dtype=float)
    
    # Stage 2: sliding average of important data
    for column in columns_in:
        df[column+"_avg"] = df[column].rolling(window=window_avg, min_periods=1).mean()

    # Stage 3 : find zero point in triaxial test from deviatoric stress
    Update_df(df, "eff_vert_diff", np.diff(df["effort_vertical_kn_avg"], prepend = 0.0)) #df["effort_vertical_kn_avg"].iloc[0]))
    max_vertical_force = np.nanmax(df.effort_vertical_kn_avg)
    # selection of df at correct pressure & low enough vertical force 
    dftest = df.iloc[:int(0.9*nb_lines_df), :] # remove the end of the df (in case of sudden variations at end of the test)
    dftest = dftest[(dftest["pression_laterale_kpa_avg"]>test_p0_kPa*(1-coef_confing_pressure))&(dftest["pression_laterale_kpa_avg"]<test_p0_kPa*(1+coef_confing_pressure))&(dftest["effort_vertical_kn_avg"]<coef_vertical_force*max_vertical_force)]
    # Take earliest point above threshold as zero point
    threshold_start_shearing = np.std(np.abs(dftest["eff_vert_diff"])), # threshold on vertical force to find zero point
    ind_start_shear = dftest[dftest.eff_vert_diff>threshold_start_shearing].index[0]
    #ind_start_shear = np.argmax(dftest["eff_vert_diff"])+dftest.index[0] # index of start of shearing phase (zero point) - add index of dftest to get index in complete df
    
    # Stage 4: Identify any potential issues at the end of the test: unloading, bug, etc
    dftest = df.iloc[int(0.9*nb_lines_df):, :] # keep only end of df
    # Look for sudden changes in vertical force or abnormal confining pressure
    dftest = dftest[(dftest["pression_laterale_kpa_avg"]<test_p0_kPa*(1-coef_confing_pressure))|(dftest["pression_laterale_kpa_avg"]>test_p0_kPa*(1+coef_confing_pressure))|(dftest.eff_vert_diff>threshold_start_shearing)]
    if dftest.shape[0]>0 : # if need to eliminate end segment of triaxial test
        ind_end_test = dftest.index[0]
    else:
        ind_end_test = df.index[-1] # take last value

    # Stage 5: define an array with cleaned results
    outdf = pd.DataFrame({
        "xval": np.array(df[xcol].iloc[ind_start_shear:]-df[xcol].iloc[ind_start_shear], dtype=float),
        "displacement_m": np.array(df["deplacement_mm_avg"].iloc[ind_start_shear:]-df["deplacement_mm_avg"].iloc[ind_start_shear], dtype=float)*1e-3,
        "vertical_force_N": np.array(df["effort_vertical_kn_avg"].iloc[ind_start_shear:], dtype=float)*1e3,
        "confining_pressure_Pa": np.array(df["pression_laterale_kpa_avg"].iloc[ind_start_shear:], dtype=float)*1e3,
        "axial_strain":np.array((df['deplacement_mm_avg'].iloc[ind_start_shear:]-df['deplacement_mm_avg'].iloc[ind_start_shear])/height0_mm, dtype=float)
    })
    # Compute volumetric strain with correction for change in piston penetration volume
    piston_volumes = outdf["axial_strain"]*height0_mm*np.pi*diam_piston_mm**2/4 # compute change in intruding piston volume in mm
    Update_df(outdf, "volumetric_strain", (np.array((df['volume_avg'].iloc[ind_start_shear:]-df['volume_avg'].iloc[ind_start_shear]), dtype=float)-piston_volumes)/volume0_mm3)
    # Compute equivalent surface for vertical stress corrections
    Sequivs = np.array((1-outdf["volumetric_strain"])*volume0_mm3/((1-outdf["axial_strain"])*height0_mm), dtype = float) # in mm²
    Update_df(outdf, "q_Pa_uncorrected", np.array((df["effort_vertical_kn_avg"].iloc[ind_start_shear:])/(surface0_mm2/1e6), dtype=float)*1e3) # no correction for changing surface
    Update_df(outdf, "q_Pa", np.array((df["effort_vertical_kn_avg"].iloc[ind_start_shear:]), dtype=float)*1e3/(Sequivs/1e6)) # corrected qPa
    # Add derivative columns
    Update_df(outdf, "sigv_Pa", np.array(outdf["q_Pa"]+outdf["confining_pressure_Pa"], dtype=float))  # 
    Update_df(outdf, "p_Pa", np.array((2*outdf["confining_pressure_Pa"]+outdf["sigv_Pa"])/3, dtype=float), 2)  # 
    # Add column for validity of data points
    Update_df(outdf, "Valid", True, 1) # default all points as true
    

    
    # Stage 5 Analyse results to obtain soil mechanics parameters
    # Peak resistance
    indpeak = np.argmax(outdf.q_Pa)
    qpeak = outdf["q_Pa"].iloc[indpeak]
    ppeak = outdf["p_Pa"].iloc[indpeak]
    # Strain at peak
    eps_axi_peak = outdf["axial_strain"].iloc[indpeak]
    eps_vol_peak = outdf["volumetric_strain"].iloc[indpeak]
    # Residual/critical state resistance
    qres = outdf["q_Pa"].iloc[ind_end_test-ind_start_shear]
    pres = outdf["p_Pa"].iloc[ind_end_test-ind_start_shear]
    
    # Stage 6 : remove end of experiments and save cleaned data file
    if filter_out_end_test:
        outdf = outdf[:ind_end_test, :]
    outdf[::window_avg].to_csv(os.path.join(folder_results, f"{filename_results}"))

    # Stage 7: if in debugging mode, plot graphs to show the cleaning process
    if debugging_mode:
        # add diff to df
        Update_df(outdf, "eff_vert_diff", np.diff(outdf["vertical_force_N"], prepend = 0.0)) #df["effort_vertical_kn_avg"].iloc[0]))
        # Compute complete df of interpreted input data
        indf = pd.DataFrame({
            "xval": np.array(df[xcol], dtype=float),
            "displacement_m": np.array(df["deplacement_mm"], dtype=float)*1e-3,
            "vertical_force_N": np.array(df["effort_vertical_kn"], dtype=float)*1e3,
            "confining_pressure_Pa": np.array(df["pression_laterale_kpa"], dtype=float)*1e3,
            "axial_strain":np.array((df['deplacement_mm'])/height0_mm, dtype=float),
            "volumetric_strain":np.array((df['volume']), dtype=float)/volume0_mm3,
            "q_Pa": np.array((df["effort_vertical_kn"])/(surface0_mm2/1e6), dtype=float)*1e3,
            "q_Pa_uncorrected": np.array((df["effort_vertical_kn"])/(surface0_mm2/1e6), dtype=float)*1e3 # no correction in rough in data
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
        ax.set_xlabel("Time [s] or Measurement index [-]")
        ax.set_ylabel("Measured value")
        ax.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
        ax.grid(visible = True, which = "major", color = "grey")
        for i, column in enumerate(outdf.columns[2:]):  # Skip the first column (time_s) and second (Valid)
            ax.plot(indf["xval"].iloc[::window_avg], indf[column].iloc[::window_avg], label = f"{column} - rough", linestyle = Wrap_linestyle(1), marker = Wrap_marker(i), color = colours[i], markevery = 0.1, alpha = 0.3)
            ax.plot(outdf["xval"].iloc[::window_avg], outdf[column].iloc[::window_avg], label = f"{column} - clean", linestyle = Wrap_linestyle(0), marker = Wrap_marker(i), color = colours[i], markevery = 0.1)
        ax.legend()
        for i, couple in enumerate(plot_couples):
            fig, ax = plt.subplots(1,1, tight_layout=True, figsize = (16, 10))
            ax.set_xlabel(f"{couple[0]}")
            ax.set_ylabel(f"{couple[1]}")
            ax.plot(indf[couple[0]].iloc[::window_avg], indf[couple[1]].iloc[::window_avg], label = f"rough", linestyle = Wrap_linestyle(1), marker = Wrap_marker(i), color = colours[i], markevery = 0.1, alpha = 0.3)
            ax.plot(outdf[couple[0]].iloc[::window_avg], outdf[couple[1]].iloc[::window_avg], label = f"clean", linestyle = Wrap_linestyle(0), marker = Wrap_marker(i), color = colours[i], markevery = 0.1)
            ax.legend()
        fig, ax = plt.subplots(1,1, tight_layout=True, figsize = (16, 10))
        ax.set_xlabel("Time [s] or measurement count [-]")
        ax.set_ylabel("Vertical force [N]")
        ax.plot(df[xcol], df["effort_vertical_kn"]*1e3, label = f"rough", linestyle = Wrap_linestyle(1), marker = Wrap_marker(1), color = colours[1], markevery = 0.1, alpha = 0.5)
        ax.plot(df[xcol].iloc[ind_start_shear]+outdf["xval"], outdf["vertical_force_N"], label = f"cleaned", linestyle = Wrap_linestyle(0), marker = Wrap_marker(0), color = colours[0], markevery = 0.1, alpha = 0.5)
        ax.axvline(df[xcol].iloc[ind_start_shear], color = "black", alpha = 0.6)
        ax.legend()
        ax2 = ax.twinx()
        ax2.plot(df[xcol].iloc[::10], df["eff_vert_diff"].iloc[::10], color = colours[2], label = "eff_vert_diff", alpha = 0.3)
        ax2.legend()
        plt.show()
        plt.close("all")
    
    return qpeak, ppeak, qres, pres, eps_axi_peak, eps_vol_peak
