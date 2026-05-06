import os
import sys
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from io import StringIO
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
import seaborn as sns
from itertools import cycle
sys.path.append("03_lab_management\Python_soil_analysis\Functions")  
from General_functions import Update_df, Ensure_dir
from graph_parameters import Set_graph_params, linestyles, markers

def Compare_triaxial_results(ovv: pd.DataFrame, folder_root_files: str, filename_column: str,
                          output_dir: str = None, 
                          filetype: str = 'png', 
                          font: str = "Times New Roman", 
                          figsize: tuple = (10, 6), 
                          averaged: bool = False, 
                          average_window: int = 10, 
                          filename_root: str = "default",
                          colours_by: str = "SampleID",
                          linestyles_by: str = "SampleId",
                          plot_individual_plots: bool = True):
    """
    Compares the triaxial tests contained in the dataframe. Input parameters:\n
    - ovv: pandas dataframe containing input data for the analysis\n
    - folder_root_files: root folder from which datafile folders branch out
    - filename_column: name of the column in which filenames are stored
    """
    # get database from overview
    # ovv = pd.read_excel(overview_address)
    # Build comparative plots for entire database
    #PLot figure
    Set_graph_params()
    mpl.rc('font',family=font)
    
    # Fig 1: p-q plot
    fig1, ax1 = plt.subplots(1,1, tight_layout=True, figsize = figsize)
    ax1.set_xlabel("Mean pressure [kPa]")
    ax1.set_ylabel("Deviatoric stress [kPa]")
    ax1.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
    ax1.grid(visible = True, which = "major", color = "grey")
    # Fig 2: q - axial strain plot
    fig2, ax2 = plt.subplots(1,1, tight_layout=True, figsize = figsize)
    ax2.set_xlabel("Axial strain [-]")
    ax2.set_ylabel("Deviatoric stress [kPa]")
    ax2.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
    ax2.grid(visible = True, which = "major", color = "grey")
    # Fig 3 axial strain - volumeric strain plot
    fig3, ax3 = plt.subplots(1,1, tight_layout=True, figsize = figsize)
    ax3.set_xlabel("Axial strain [-]")
    ax3.set_ylabel("Volumetric strain [-]")
    ax3.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
    ax3.grid(visible = True, which = "major", color = "grey")
    
    # define colouring and linestyle scheme
    if colours_by in ovv.columns: # meaningful instruction for line colour
        if ovv[colours_by].dtype == str: # categorical variable -> use colorblind palette
            colours = sns.color_palette("colorblind", np.unique(ovv[colours_by].shape[0], as_cmap=False))  # set color scheme
            countcols = 0 # initialise a counter to keep track of number of colours used 
            used_cols = [] # keep track of categories already assigned a colour
            ovv.sort_values(by = colours_by, ascending=True, inplace=True) # sort 
            cols_scheme = "list"
        else: # continuous variable -> use continuous colour scheme
            #set reused color norm for initial density index
            norm = PowerNorm(gamma=1., vmin = np.nanmin(ovv[colours_by]), vmax = np.nanmax(ovv[colours_by]), clip = True)
            sm = plt.cm.ScalarMappable(cmap="coolwarm_r", norm=norm)
            sm.set_array([]) 
            cmap = plt.cm.coolwarm_r
            cols_scheme = "palette"
    else:
        cols_scheme = "default"
    # Initilise linestyle definition scheme
    if linestyles_by in ovv.columns: # meaningful instruction for line colour
        if ovv[linestyles_by].dtype == str: # categorical variable -> use colorblind palette
            countlines = 0 # initialise a counter to keep track of number of colours used 
            used_lines = [] # keep track of categories already assigned a colour
            ovv.sort_values(by = linestyles_by, ascending=True, inplace=True) # sort 
            lines_scheme = "list"
        else:
            print("Linestyles by a continuous variable is not currently supported - using default linestyle")
            linestyles_by = None
            lines_scheme = "default"

    if cols_scheme == "palette":
        ax1.figure.colorbar(sm, label = f"{colours_by}", ax=ax1)
        ax2.figure.colorbar(sm, label = f"{colours_by}", ax=ax2)
        ax3.figure.colorbar(sm, label = f"{colours_by}", ax=ax3)

    # Go through database
    for i, specimen in enumerate(ovv.SampleID):

        print(f"Plotting specimen {specimen} ({i+1}/{ovv.shape[0]})")
        
        # Check that test indicated as valid in ovv
        if ovv.Plot.iloc[i]:
            # ovv_specimen = ovv[ovv.SampleID == specimen] # selection of df
            res_file = os.path.join(folder_files, ovv.Filename.iloc[i])
            parser = argparse.ArgumentParser(description='Plot soil triaxial test results from a .res file.')
            parser.add_argument('--res-file', help='Path to the .res file containing the data.')
            parser.add_argument('--output-dir', help='Directory where plots will be saved.')
            args, _ = parser.parse_known_args()

            res_file = res_file or args.res_file
            output_dir = output_dir or args.output_dir
            if not res_file or not output_dir:
                res_file, output_dir = prompt_for_paths()
            df = read_res_file(res_file)

            if filename_root != "default":
                base_name = f"{filename_root}_{specimen}" # use this root for naming files instead of sample id
            else:
                base_name = specimen

            # check if problem with column names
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
            
            if plot_individual_plots:
                plot_test_results(df, output_dir, base_name, filetype=filetype, averaged=averaged, average_window=average_window)

            # Configure plotting conditions for all composed figures
            if cols_scheme == "list":
                if ovv[colours_by].iloc[i] not in used_cols:
                    countcols += 1
                    used_cols.append(ovv[colours_by].iloc[i])
                col = colours[countcols-1]
            elif cols_scheme == "palette":
                col = cmap(norm(ovv[colours_by].iloc[i]))
            elif cols_scheme == "default":
                col = colours[i]
            else:
                print("Colour scheme not recognised - using default colour")
                col = "black"
            if lines_scheme == "list":  # lines function with categorical variable
                if ovv[linestyles_by].iloc[i] not in used_lines:
                    countlines += 1
                    used_lines.append(ovv[linestyles_by].iloc[i])
                line = linestyles[countlines-1]
            elif lines_scheme == "default":
                line = linestyles[i]
            else:
                print("Line style scheme not recognised - using default line style")
                line = linestyles[0]


            # Plot figures specific to triaxial tests
            # q - p plot
            if 'effort_vertical_kn' in df.columns and 'pression_laterale_kpa' in df.columns:
                Update_df(df, "q_kpa", np.array((df["effort_vertical_kn"]-df["effort_vertical_kn"].iloc[0])/(ovv.S0_mm2.iloc[i]/1e6), dtype=float), 2)  # 
                Update_df(df, "sigv_kpa", np.array(df["q_kpa"]+df["pression_laterale_kpa"], dtype=float), 2)  # 
                Update_df(df, "peff_kpa", np.array((2*df["pression_laterale_kpa"]+df["sigv_kpa"])/3, dtype=float), 2)  # 
                if plot_individual_plots: # plot individual q-p plot for each test
                    save_line_plot(df, 'peff_kpa', 'q_kpa', f'{base_name}-q_p', 'Mean pressure [kPa]', 'Deviatoric stress [kPa]', Path(output_dir), savename=f'{base_name}_q_p', filetype=filetype, secondary_y_col=None, secondary_ylabel=None, averaged=averaged, average_window=average_window)
                # Update combined plots for q-p plot
                ax1.plot(df['peff_kpa'], df['q_kpa'], linestyle=line, label=specimen, color=col)
            # q - axial strain plot
            if 'deplacement_mm' in df.columns:
                if np.isnan(ovv.H0_mm.iloc[i])==False: # can compute axial strain
                    Update_df(df, 'eps_axial', np.array(df['deplacement_mm']/ovv.H0_mm.iloc[i], dtype=float), 2)
                    if 'effort_vertical_kn' in df.columns:
                        if plot_individual_plots:
                            save_line_plot(df, 'eps_axial', 'q_kpa', f'{base_name}-q_axial_strain', 'Axial Strain [-]', 'Deviatoric stress (kPa)', Path(output_dir), savename=f'{base_name}_q_axial_strain', filetype=filetype, averaged=averaged, average_window=average_window)
                        ax2.plot(df['eps_axial'], df['q_kpa'], linestyle=line, label=specimen, color=col)
            # Volumetric strain
            if 'volume' in df.columns and 'deplacement_mm' in df.columns:
                if np.isnan(ovv.V0_mm3.iloc[i])==False: # can compute volumetric strain
                    Update_df(df, 'eps_vol', np.array((df['volume']-ovv.V0_mm3.iloc[i])/ovv.V0_mm3.iloc[i], dtype=float), 2)
                    if plot_individual_plots:
                        save_line_plot(df, 'eps_axial', 'eps_vol', f'{base_name}-axial_vol_strain', 'Axial Strain [-]', 'Volumetric strain [-]', Path(output_dir), savename=f'{base_name}_volumetric_axial_strain', filetype=filetype, averaged=averaged, average_window=average_window)
                    ax3.plot(df['eps_axial'], df['eps_vol'], linestyle=line, label=specimen, color=col)
        else:   
            print(f'Specimen {specimen} is not valid according to the overview - skipping')
    
    # Finalise and save figures
    ax1.legend(loc='best')
    fig1.savefig(os.path.join(output_dir, f"{filename_root}_q_p.{filetype}"), dpi=200)
    ax2.legend(loc='best') 
    fig2.savefig(os.path.join(output_dir, f"{filename_root}_q_axial_strain.{filetype}"), dpi=200)
    ax3.legend(loc='best')
    fig3.savefig(os.path.join(output_dir, f"{filename_root}_axial_volumetric_strain.{filetype}"), dpi=200)
    plt.close()