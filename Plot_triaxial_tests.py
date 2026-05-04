import os
import sys
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
import seaborn as sns
from itertools import cycle
sys.path.append("03_lab_management\Python_soil_analysis\Functions")  
from General_functions import Update_df, Ensure_dir
from graph_parameters import Set_graph_params, linestyles, markers



def normalize_column_name(name: str) -> str:
    name = name.strip()
    replacements = {
        '�': 'e', 'é': 'e', 'è': 'e', 'ê': 'e', 'à': 'a', 'ù': 'u', 'ô': 'o',
        '[': '', ']': '', '(': '', ')': '', '/': '_', '\\': '_', ' ': '_',
        '-': '_', '.': '', ':': '', '"': '', "'": '', ' ': '_'
    }
    for old, new in replacements.items():
        name = name.replace(old, new)
    while '__' in name:
        name = name.replace('__', '_')
    return name.strip('_').lower()


def find_header_line(lines):
    for idx, line in enumerate(lines):
        if 'Date/heure' in line or 'Pression (kPa)' in line or "Temps_Ecoule (s)" in line:
            return idx, line
    raise ValueError('Could not find the header line in the .res file.')


def read_res_file(res_path: str) -> pd.DataFrame:
    path = Path(res_path)
    if not path.exists():
        raise FileNotFoundError(f'The RES file was not found: {path}')

    with path.open('r', encoding='utf-8', errors='replace') as handle:
        lines = handle.readlines()

    header_idx, header_line = find_header_line(lines)
    tokens = header_line.strip().split('	')
    if tokens[0].startswith('['):
        tokens[0] = tokens[0].lstrip('[ ').strip()
    if len(tokens) >= 3 and tokens[2].endswith(']'):
        tokens[2] = tokens[2].rstrip(' ]').strip()

    columns = [normalize_column_name(tok) for tok in tokens if tok.strip()]
    first_data_line = lines[header_idx + 1].rstrip('\n')
    data_fields = first_data_line.split('	')
    if len(columns) > len(data_fields):
        columns = columns[: len(data_fields)]
    elif len(columns) < len(data_fields):
        columns += [f'column_{i}' for i in range(len(columns), len(data_fields))]

    from io import StringIO
    data_text = ''.join(lines[header_idx + 1:])
    df = pd.read_csv(
        StringIO(data_text),
        sep='	',
        header=None,
        names=columns,
        decimal=',',
        na_values=['NaN', 'FALSE'],
        keep_default_na=True,
        engine='python'
    )

    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col].str.replace(',', '.', regex=False), errors='ignore')
            except Exception:
                pass

    return df


def get_best_x_column(df: pd.DataFrame):
    for name in ['num_enreg', 'stage', 'date_heure']:
        if name in df.columns:
            return name
    return None


def select_column(df: pd.DataFrame, candidates):
    for name in candidates:
        if name in df.columns:
            return name
    return None


def save_line_plot(df: pd.DataFrame, 
                   x_col: str,
                   y_col: str,
                   title: str,
                   xlabel: str,
                   ylabel: str,
                   output_path: Path,
                   savename: str,
                   filetype: str = 'png',
                   secondary_y_col: str = None,
                   secondary_ylabel: str = None,
                   averaged: bool = False,
                   average_window: int = 10,
                   font = "Times New Roman",
                   figsize = (10, 6)):
    if x_col is None or y_col not in df.columns:
        return

    x = df[x_col] if x_col in df.columns else df.index
    y = df[y_col]

    # Average data if requested
    if averaged:
        y = y.rolling(window=average_window, min_periods=1,).mean()

    # Setup plot
    #PLot figure
    Set_graph_params()
    mpl.rc('font',family=font)

    plt.figure(figsize=figsize)
    plt.plot(x[::average_window], y[::average_window], marker='o', linestyle='-', label=y_col)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)

    if secondary_y_col and secondary_y_col in df.columns:
        ax1 = plt.gca()
        ax2 = ax1.twinx()
        ax2.plot(x[::average_window], df[secondary_y_col][::average_window], marker='s', linestyle='--', color='tab:red', label=secondary_y_col)
        ax2.set_ylabel(secondary_ylabel or secondary_y_col)
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2, loc='best')
    else:
        plt.legend(loc='best')

    output_file = output_path / f"{savename}.{filetype}"
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()
    print(f'Saved plot: {output_file}')


def plot_test_results(df: pd.DataFrame, output_dir: str, base_name: str, filetype: str = 'png', averaged: bool = False, average_window: int = 10):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    x_col = get_best_x_column(df)
    x_label = 'Record' if x_col in ['num_enreg', 'stage'] else 'Time'

    plot_pairs = [
        (['deplacement_mm'], ['volume']),
        (['effort_vertical_kn'], ['pression_kpa']),
        (['pression_laterale_kpa'], []),
        (['tension_alim_v'], [])
    ]

    if x_col is None:
        df = df.reset_index()
        x_col = 'index'
        x_label = 'Index'

    for y_candidates, secondary_candidates in plot_pairs:
        y_col = select_column(df, y_candidates)
        secondary_col = select_column(df, secondary_candidates) if secondary_candidates else None
        if y_col:
            title = f'{base_name} - {y_col.replace("_", " ").title()}'
            ylabel = y_col.replace('_', ' ').title()
            secondary_ylabel = secondary_col.replace('_', ' ').title() if secondary_col else None
            save_line_plot(df, x_col, y_col, title, x_label, ylabel, output_path, savename=f'{base_name}_{y_col}', filetype=filetype, secondary_y_col=secondary_col, secondary_ylabel=secondary_ylabel, averaged=averaged, average_window=average_window)

    if 'pression_kpa' not in df.columns and 'pression_laterale_kpa' in df.columns:
        save_line_plot(df, x_col, 'pression_laterale_kpa', f'{base_name} - Lateral Pressure', x_label, 'Lateral Pressure (kPa)', output_path, savename=f'{base_name}_pression_laterale_1_kpa', filetype=filetype, secondary_y_col=None, secondary_ylabel=None, averaged=averaged, average_window=average_window)


def prompt_for_paths():
    res_file = input('Enter the path to the .res file containing the triaxial test data: ').strip()
    output_dir = input('Enter the path to the folder where plots should be saved: ').strip()
    return res_file, output_dir


def add_plot_to_fig(xs, ys, ax,
                    cols_scheme,
                    cmap=None,
                    cmap_norm=None,
                    cval = None,
                    colour = None,
                    linestyle = None,
                    label=None,
                    ):
    """Adds a plot to an existing figure"""
    if cols_scheme == "palette":
        ax.plot(xs, ys, linestyle=linestyle, label=label, c = cval, cmap = cmap, norm = cmap_norm)
    else:
        ax.plot(xs, ys, linestyle=linestyle, label=label, color=colour)
    

def plot_triaxial_results(ovv: pd.DataFrame, folder_files: str, 
                          output_dir: str = None, 
                          filetype: str = 'png', 
                          font: str = "Times New Roman", 
                          figsize: tuple = (10, 6), 
                          averaged: bool = False, 
                          average_window: int = 10, 
                          filename_root: str = "default",
                          colours_by: str = "SampleID",
                          linestyles_by: str = "SampleId",):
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

    #
    if cols_scheme == "palette":
        ax1.figure.colorbar(sm, label = f"{colours_by}", ax=ax1)
        ax2.figure.colorbar(sm, label = f"{colours_by}", ax=ax2)
        ax3.figure.colorbar(sm, label = f"{colours_by}", ax=ax3)


    # Go through database
    for i, specimen in enumerate(ovv.SampleID):
        
        # Check that test indicated as valid in ovv
        if ovv.Valid.iloc[i]:
            ovv_specimen = ovv[ovv.SampleID == specimen] # selection of df
            res_file = os.path.join(folder_files, ovv.Filename.iloc[i])
            parser = argparse.ArgumentParser(description='Plot soil triaxial test results from a .res file.')
            parser.add_argument('--res-file', help='Path to the .res file containing the data.')
            parser.add_argument('--output-dir', help='Directory where plots will be saved.')
            args, _ = parser.parse_known_args()

            res_file = res_file or args.res_file
            output_dir = output_dir or args.output_dir

            if filename_root != "default":
                base_name = f"{filename_root}_{specimen}" # use this root for naming files instead of sample id
            else:
                base_name = specimen

            if not res_file or not output_dir:
                res_file, output_dir = prompt_for_paths()

            df = read_res_file(res_file)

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
                Update_df(df, "q_kpa", np.array((df["effort_vertical_kn"]-df["effort_vertical_kn"].iloc[0])/ovv.S0_mm2.iloc[i]/1e6, dtype=float), 2)  # 
                Update_df(df, "sigv_kpa", np.array(df["q_kpa"]+df["pression_laterale_kpa"], dtype=float), 2)  # 
                Update_df(df, "peff_kpa", np.array((2*df["pression_laterale_kpa"]+df["sigv_kpa"])/3, dtype=float), 2)  # 
                # Check if internal or external sensor -> TODO
                save_line_plot(df, 'peff_kpa', 'q_kpa', f'{base_name}-q_p', 'Mean pressure [kPa]', 'Deviatoric stress [kPa]', Path(output_dir), savename=f'{base_name}_q_p', filetype=filetype, secondary_y_col=None, secondary_ylabel=None, averaged=averaged, average_window=average_window)
                # Update combined plots for q-p plot
                ax1.plot(df['peff_kpa'], df['q_kpa'], linestyle=line, label=specimen, color=col)
                # add_plot_to_fig(df['peff_kpa'], df['q_kpa'], ax1, cols_scheme, cmap, norm, cval = ovv[colours_by].iloc[i], colour=col, linestyle=line, label=specimen)                    
            # q - axial strain plot
            if 'deplacement_mm' in df.columns:
                if np.isnan(ovv.H0_mm.iloc[i])==False: # can compute axial strain
                    Update_df(df, 'eps_axial', np.array(df['deplacement_mm']/ovv.H0_mm.iloc[i], dtype=float), 2)
                    if 'effort_vertical_kn' in df.columns:
                        save_line_plot(df, 'eps_axial', 'q_kpa', f'{base_name}-q_axial_strain', 'Axial Strain [-]', 'Deviatoric stress (kPa)', Path(output_dir), savename=f'{base_name}_q_axial_strain', filetype=filetype, averaged=averaged, average_window=average_window)
                        #add_plot_to_fig(df['eps_axial'], df['q_kpa'], ax2, cols_scheme, cmap, norm, cval = ovv[colours_by].iloc[i], color=col, linestyle=line, label=specimen)
                        ax2.plot(df['eps_axial'], df['q_kpa'], linestyle=line, label=specimen, color=col)
            # Volumetric strain
            if 'volume' in df.columns and 'deplacement_mm' in df.columns:
                if np.isnan(ovv.V0_mm3.iloc[i])==False: # can compute volumetric strain
                    Update_df(df, 'eps_vol', np.array((df['volume']-ovv.V0_mm3.iloc[i])/ovv.V0_mm3.iloc[i], dtype=float), 2)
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




# Execute the script locally
# overview_address = "C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\95_Memoires_master\\Foret_Felix\\triaxial_cell\\overview_triaxial.xlsx"
# folder_files = "C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\95_Memoires_master\\Foret_Felix\\triaxial_cell"
# filename = "floodpage_NSS_e70_p100_1.res"
# folder_results = Ensure_dir("C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\95_Memoires_master\\Foret_Felix\\triaxial_cell", "Results")
# ovv = pd.read_excel(overview_address)
# plot_triaxial_results(ovv=ovv, output_dir=folder_results, filetype='png')


