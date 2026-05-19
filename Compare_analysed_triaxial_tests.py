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
                          fontsize_labels = 14,
                          buffer_labelpo = 0.05,
                          filename_root: str = "default",
                          colours_by: str = "SampleID",
                          linestyles_by: str = "SampleId",
                          pressure_units = "Pa"
                          ):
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
    bbox_labels = dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.5)

    # Define conversion ratios for pressures
    if pressure_units=="Pa":
        prat = 1.
    elif pressure_units=="kPa":
        prat = 1.0e3
    elif pressure_units=="bar":
        prat = 1.0e5
    elif pressure_units=="MPa":
        prat = 1.0e6
    else:
        print("Did not recognise required pressure unit. Must be one of ['Pa', 'kPa', 'bar', 'MPa']")
        prat = 1.
        pressure_units=="Pa" # consider it as default condition

    # Fig 1: p-q plot
    fig1, ax1 = plt.subplots(1,1, tight_layout=True, figsize = figsize)
    ax1.set_xlabel(f"Mean pressure [{pressure_units}]")
    ax1.set_ylabel(f"Deviatoric stress [{pressure_units}]")
    ax1.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
    ax1.grid(visible = True, which = "major", color = "grey")
    # Fig 2: q - axial strain plot
    fig2, ax2 = plt.subplots(1,1, tight_layout=True, figsize = figsize)
    ax2.set_xlabel("Axial strain [-]")
    ax2.set_ylabel(f"Deviatoric stress [{pressure_units}]")
    ax2.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
    ax2.grid(visible = True, which = "major", color = "grey")
    # Fig 3 axial strain - volumeric strain plot
    fig3, ax3 = plt.subplots(1,1, tight_layout=True, figsize = figsize)
    ax3.set_xlabel("Axial strain [-]")
    ax3.set_ylabel("Volumetric strain [-]")
    ax3.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
    ax3.grid(visible = True, which = "major", color = "grey")
    # Fig 4: confining pressure - axial strain plot
    fig4, ax4 = plt.subplots(1,1, tight_layout=True, figsize = figsize)
    ax4.set_xlabel("Axial strain [-]")
    ax4.set_ylabel(f"Confining pressure [{pressure_units}]")
    ax4.grid(visible=True, which='minor', color='lightgrey', linestyle='--')
    ax4.grid(visible = True, which = "major", color = "grey")
    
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
            norm = PowerNorm(gamma=1., vmin = np.nanmin(ovv[colours_by]), vmax = np.nanmax(ovv[colours_by]), clip = False)
            sm = plt.cm.ScalarMappable(cmap="coolwarm_r", norm=norm)
            sm.set_array([]) 
            cmap = plt.cm.coolwarm_r
            cols_scheme = "palette"
    else:
        cols_scheme = "default"
    # Initilise linestyle definition scheme
    if linestyles_by in ovv.columns: # meaningful instruction for line colour
        if ovv[linestyles_by].dtype in [str, object]: # categorical variable -> use colorblind palette
            countlines = 0 # initialise a counter to keep track of number of colours used 
            used_lines = [] # keep track of categories already assigned a colour
            ovv.sort_values(by = linestyles_by, ascending=True, inplace=True) # sort 
            lines_scheme = "list"
        else:
            print("Linestyles by a continuous variable is not currently supported - using default linestyle")
            linestyles_by = None
            lines_scheme = "default"

    # Declare dictionnary and arrays to store legend and textboxes
    linestyle_legend = {}
    text_data_ax1 = []
    text_data_ax2 = []
    text_data_ax3 = []
    text_data_ax4 = []

    if cols_scheme == "palette":
        ax1.figure.colorbar(sm, label = f"{colours_by}", ax=ax1)
        ax2.figure.colorbar(sm, label = f"{colours_by}", ax=ax2)
        ax3.figure.colorbar(sm, label = f"{colours_by}", ax=ax3)
        ax4.figure.colorbar(sm, label = f"{colours_by}", ax=ax4)

    # Filter database before plotting
    ovv = ovv[(ovv.Plot)&(ovv[filename_column].isna()==False)]
    # Go through database
    for i, specimen in enumerate(ovv.SampleID):
        # extract data
        print(f"Plotting specimen {specimen} ({i+1}/{ovv.shape[0]})")
        folder_files = os.path.join(folder_root_files, f"{ovv.Dataset.iloc[i]}\\{ovv.Horizon.iloc[i]}")
        res_file = os.path.join(folder_files, ovv[filename_column].iloc[i])
        df = pd.read_csv(res_file)
        # drop lines with only nan
        df.dropna(how = "all", inplace=True)
        # drop lines indicated as False
        if "Valid" in df.columns: # check if the Valid column has been added to the file
            df = df[df.Valid]
        # Convention for naming result files
        if filename_root != "default":
            base_name = f"{filename_root}_{specimen}" # use this root for naming files instead of sample id
        else:
            base_name = specimen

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
            linestyle_legend[ovv[linestyles_by].iloc[i]] = line
        elif lines_scheme == "default":
            line = linestyles[i]
        else:
            print("Line style scheme not recognised - using default line style")
            line = linestyles[0]

        # Plot figures specific to triaxial tests
        
        # q - p plot
        ax1.plot(df['p_Pa']/prat, df['q_Pa']/prat, linestyle=line, color=col)
        text_data_ax1.append((df['p_Pa'].iloc[-1]/prat, df['q_Pa'].iloc[-1]/prat, specimen, col))
        # q - axial strain plot
        ax2.plot(df['axial_strain'], df['q_Pa']/prat, linestyle=line, color=col)
        text_data_ax2.append((df['axial_strain'].iloc[-1], df['q_Pa'].iloc[-1]/prat, specimen, col))
        # Volumetric strain
        ax3.plot(df['axial_strain'], df['volumetric_strain'], linestyle=line, color=col)
        text_data_ax3.append((df['axial_strain'].iloc[-1], df['volumetric_strain'].iloc[-1], specimen, col))
        # Confining pressure
        ax4.plot(df['axial_strain'], df['confining_pressure_Pa'], linestyle=line, color=col)
        text_data_ax4.append((df['axial_strain'].iloc[-1], df['confining_pressure_Pa'].iloc[-1], specimen, col))
        
    # Add text labels with clipping to axis bounds
    for x, y, spec, col in text_data_ax1:
        x_clipped = np.clip(x, (1+buffer_labelpo)*ax1.get_xlim()[0], (1-buffer_labelpo)*ax1.get_xlim()[1])
        y_clipped = np.clip(y, (1+buffer_labelpo)*ax1.get_ylim()[0], (1-buffer_labelpo)*ax1.get_ylim()[1])
        ax1.text(x_clipped, y_clipped, spec, color=col, fontsize=fontsize_labels, ha='center', va='center', bbox=bbox_labels)
    for x, y, spec, col in text_data_ax2:
        x_clipped = np.clip(x, (1+buffer_labelpo)*ax2.get_xlim()[0], (1-buffer_labelpo)*ax2.get_xlim()[1])
        y_clipped = np.clip(y, (1+buffer_labelpo)*ax2.get_ylim()[0], (1-buffer_labelpo)*ax2.get_ylim()[1])
        ax2.text(x_clipped, y_clipped, spec, color=col, fontsize=fontsize_labels, ha='center', va='center', bbox=bbox_labels)
    for x, y, spec, col in text_data_ax3:
        x_clipped = np.clip(x, (1+buffer_labelpo)*ax3.get_xlim()[0], (1-buffer_labelpo)*ax3.get_xlim()[1])
        y_clipped = np.clip(y, (1+buffer_labelpo)*ax3.get_ylim()[0], (1-buffer_labelpo)*ax3.get_ylim()[1])
        ax3.text(x_clipped, y_clipped, spec, color=col, fontsize=fontsize_labels, ha='center', va='center', bbox=bbox_labels)
    for x, y, spec, col in text_data_ax4:
        x_clipped = np.clip(x, (1+buffer_labelpo)*ax4.get_xlim()[0], (1-buffer_labelpo)*ax4.get_xlim()[1])
        y_clipped = np.clip(y, (1+buffer_labelpo)*ax4.get_ylim()[0], (1-buffer_labelpo)*ax4.get_ylim()[1])
        ax4.text(x_clipped, y_clipped, spec, color=col, fontsize=fontsize_labels, ha='center', va='center', bbox=bbox_labels)
    
    # Finalise and save figures
    if lines_scheme == "list":
        handles = [plt.Line2D([0], [0], linestyle=ls, color='black', label=val) for val, ls in linestyle_legend.items()]
        ax1.legend(handles=handles, loc='best', title=linestyles_by)
        ax2.legend(handles=handles, loc='best', title=linestyles_by)
        ax3.legend(handles=handles, loc='best', title=linestyles_by)
        ax4.legend(handles=handles, loc='best', title=linestyles_by)
    fig1.savefig(os.path.join(output_dir, f"{filename_root}_q_p.{filetype}"), dpi=200)
    fig2.savefig(os.path.join(output_dir, f"{filename_root}_q_axial_strain.{filetype}"), dpi=200)
    fig3.savefig(os.path.join(output_dir, f"{filename_root}_volumetric_axial_strain.{filetype}"), dpi=200)
    fig4.savefig(os.path.join(output_dir, f"{filename_root}_pconf_axial_strain.{filetype}"), dpi=200)
    plt.close()