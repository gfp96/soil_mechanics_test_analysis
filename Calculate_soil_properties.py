import os
import sys
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
sys.path.append("C:\\Users\\gfloo\\OneDrive - UCL\\Documents\\99_Ressources\\Old_python_scripts\\python_scripts")  
from General_functions import Update_df, Ensure_dir
from graph_parameters import Set_graph_params, linestyles, markers

def calculate_soil_properties(df: pd.DataFrame) -> pd.DataFrame:
    