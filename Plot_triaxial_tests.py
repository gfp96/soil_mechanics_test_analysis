import os
import sys
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
sys.path.append("C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\99_Ressources\\Old_python_scripts\\python_scripts")  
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
        if 'Date/heure' in line and 'Pression (kPa)' in line:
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


def save_line_plot(df: pd.DataFrame, x_col: str, y_col: str, title: str, xlabel: str, ylabel: str, output_path: Path, savename: str, filetype: str = 'png', secondary_y_col: str = None, secondary_ylabel: str = None):
    if x_col is None or y_col not in df.columns:
        return

    x = df[x_col] if x_col in df.columns else df.index
    y = df[y_col]

    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker='o', linestyle='-', label=y_col)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)

    if secondary_y_col and secondary_y_col in df.columns:
        ax1 = plt.gca()
        ax2 = ax1.twinx()
        ax2.plot(x, df[secondary_y_col], marker='s', linestyle='--', color='tab:red', label=secondary_y_col)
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


def plot_test_results(df: pd.DataFrame, output_dir: str, base_name: str, filetype: str = 'png'):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    x_col = get_best_x_column(df)
    x_label = 'Record' if x_col in ['num_enreg', 'stage'] else 'Time'

    plot_pairs = [
        (['deplacement_mm'], ['volume']),
        (['effort_vertical_1_kn'], ['pression_kpa']),
        (['pression_laterale_1_mpa'], []),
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
            save_line_plot(df, x_col, y_col, title, x_label, ylabel, output_path, savename=f'{base_name}_{y_col}', filetype=filetype, secondary_y_col=secondary_col, secondary_ylabel=secondary_ylabel)

    if 'pression_kpa' not in df.columns and 'pression_laterale_1_mpa' in df.columns:
        save_line_plot(df, x_col, 'pression_laterale_1_mpa', f'{base_name} - Lateral Pressure', x_label, 'Lateral Pressure (MPa)', output_path, savename=f'{base_name}_pression_laterale_1_mpa', filetype=filetype, secondary_y_col=None, secondary_ylabel=None)


def prompt_for_paths():
    res_file = input('Enter the path to the .res file containing the triaxial test data: ').strip()
    output_dir = input('Enter the path to the folder where plots should be saved: ').strip()
    return res_file, output_dir


def plot_triaxial_results(overview_address: str = None, output_dir: str = None, filetype: str = 'png'):
    # get database from overview
    ovv = pd.read_excel(overview_address)
    for i, specimen in enumerate(ovv.Specimen):
        res_file = os.path.join(folder_files, ovv.filename.iloc[i])
        parser = argparse.ArgumentParser(description='Plot soil triaxial test results from a .res file.')
        parser.add_argument('--res-file', help='Path to the .res file containing the data.')
        parser.add_argument('--output-dir', help='Directory where plots will be saved.')
        args, _ = parser.parse_known_args()

        res_file = res_file or args.res_file
        output_dir = output_dir or args.output_dir

        if not res_file or not output_dir:
            res_file, output_dir = prompt_for_paths()

        df = read_res_file(res_file)
        plot_test_results(df, output_dir, specimen)

        # Plot figures specific to triaxial tests
        # q - p plot
        if 'effort_vertical_1_kn' in df.columns and 'pression_kpa' in df.columns:
            Update_df(df, "q_kpa", np.array((df["effort_vertical_1_kn"]-df["effort_vertical_1_kn"].iloc[0])/ovv.Surface.iloc[i], dtype=float), 2)  # 
            Update_df(df, "sigv_kpa", np.array(df["q_kpa"]+df["pression_kpa"], dtype=float), 2)  # 
            Update_df(df, "peff_kpa", np.array((2*df["pression_kpa"]+df["sigv_kpa"])/3, dtype=float), 2)  # 
            # Check if internal or external sensor -> TODO
            save_line_plot(df, 'peff_kpa', 'q_kpa', f'{specimen}-q_p', 'Mean pressure (kPa)', 'Deviatoric stress (kPa)', Path(output_dir), savename=f'{specimen}_q_p', filetype=filetype, secondary_y_col=None, secondary_ylabel=None)
        # q - axial strain plot
        if 'deplacement_mm' in df.columns and 'effort_vertical_1_kn' in df.columns:
            if np.isnan(ovv.H_m.iloc[i])==False: # can compute axial strain
                Update_df(df, 'eps_axial', np.array(df['deplacement_mm']/1e3/ ovv.H_m.iloc[i], dtype=float), 2)
                save_line_plot(df, 'eps_axial', 'q_kpa', f'{specimen}-q_axial_strain', 'Axial Strain [-]', 'Deviatoric stress (kPa)', Path(output_dir), savename=f'{specimen}_q_axial_strain', filetype=filetype)



# if __name__ == '__main__':
#     plot_triaxial_results()



# Execute the script
overview_address = "C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\95_Memoires_master\\Foret_Felix\\triaxial_cell\\overview_triaxial.xlsx"
folder_files = "C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\95_Memoires_master\\Foret_Felix\\triaxial_cell"
filename = "floodpage_NSS_e70_p100_1.res"
folder_results = Ensure_dir("C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\95_Memoires_master\\Foret_Felix\\triaxial_cell", "Results")
plot_triaxial_results(overview_address= overview_address, output_dir=folder_results, filetype='png')


