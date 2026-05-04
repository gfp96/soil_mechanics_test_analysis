import os
import sys
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
sys.path.append("/03_lab_management/Python_soil_analysis/Functions")  
from General_functions import Update_df, Ensure_dir, dateparse
from graph_parameters import Set_graph_params, linestyles, markers
from soils import Soil, Clay, Tenerife_volcanic_clay
from water_properties import Water

def calculate_soil_properties(fileloc, filename, sheetname):
    df = pd.read_excel(os.path.join(fileloc, filename), sheet_name=sheetname)
    dflen = df.shape[0]
    dfwidth = df.shape[1]
    w0s = -1*np.ones((dflen, 4), float) # Initial water content: value, error, min, max
    theta0s = -1*np.ones((dflen, 4), float) # Initial volumetric water content: value, error, min, max
    Sw0s = -1*np.ones((dflen, 4), float) # Initial saturation: value, error, min, max
    S0mms = -1*np.ones((dflen, 4), float) # Initial sample section (mm²): value, error, min, max
    V0mms = -1*np.ones((dflen, 4), float) # Initial sample volume (mm³) : value, error, min, max
    rhods = -1*np.ones((dflen, 4), float) # Dry mass density (kg/m³): value, error, min, max
    poro0s = -1*np.ones((dflen, 4), float) # Initial porosity: value, error, min, max
    e0s = -1*np.ones((dflen, 4), float) # Initial void ratio: value, error, min, max
    err_sigv = np.zeros(dflen, float) # error on vertical stress (kPa)

    # Create instance of water class
    w = Water()

    for i, sampleid  in enumerate(df["SampleID"]):
        linedf = df[df["SampleID"] == sampleid]
        if linedf.shape[0] > 1:
            print("Warning: more than one line with sample id "+str(sampleid))
            break
        else: # no duplicate sample id, can analyse file
            if linedf.Dataset.item() == "Tenerife":
                # Declare class instance for Tenerife volcanic clay
                s = Tenerife_volcanic_clay(sampleid, -1)
            else: # default soil class
                s = Soil(sampleid, -1)
            
            # Retrieve basics soil parameters from df
            mass_w = linedf.mapp0_g.item()-linedf.mdf_g.item()  # mass of water in sample [g]
            mass_s = linedf.mdf_g.item()  # mass of dry soil in sample [g]
            # Retrieve errors
            err_mass = linedf.err_mass_g.item()  # error on mass measurements [g]
            err_H_mm = linedf.err_H_mm.item()  # error on length measurements [mm]
            err_D_mm = linedf.err_diam_mm.item()  # error on diameter measurements [mm]
            err_pconf = linedf.err_pconf_kPa.item()  # error on confining pressure measurements [kPa]
            err_F = linedf.err_F_kN.item()  # error on vertical force measurements [N]
            # Compute soil parameters
            # Initial water content
            if mass_w > 0 and mass_s > 0:
                w0s[i, 0] = mass_w / mass_s  # Initial water content
                w0s[i, 1] = w0s[i, 0] * np.sqrt((err_mass/mass_w)**2 + (err_mass/mass_s)**2)  # error on initial water content
                w0s[i, 2] = w0s[i, 0] - w0s[i, 1]  # min initial water content
                w0s[i, 3] = w0s[i, 0] + w0s[i, 1]  # max initial water content
            # Sample dimensions
            if linedf.D0_mm.item() > 0:
                # Initial sample section
                S0mms[i, 0] = np.pi * linedf.D0_mm.item()**2/4  # Initial sample section (mm²)
                S0mms[i, 1] = 2*err_D_mm  # error on initial sample section (mm²)
                S0mms[i, 2] = S0mms[i, 0] - S0mms[i, 1]  # min initial sample section (mm²)
                S0mms[i, 3] = S0mms[i, 0] + S0mms[i, 1]  # max initial sample section (mm²)
                # Initial sample volume
                V0mms[i, 0] = S0mms[i, 0] * linedf.H0_mm.item()  # Initial sample volume (mm³)
                V0mms[i, 1] = V0mms[i, 0] * np.sqrt((S0mms[i, 1]/S0mms[i, 0])**2 + (err_H_mm/linedf.H0_mm.item())**2)  # error on initial sample volume (mm³)
                V0mms[i, 2] = V0mms[i, 0] - V0mms[i, 1]  # min initial sample volume (mm³)
                V0mms[i, 3] = V0mms[i, 0] + V0mms[i, 1]  # max initial sample volume (mm³)
            # If all data available, compute soil properties
            if mass_w > 0 and mass_s > 0 and linedf.D0_mm.item() > 0 and linedf.H0_mm.item() > 0:
                # Initial volumetric water content
                theta0s[i, 0] = mass_w*1e-3/w.rhow / (V0mms[i, 0]*1e-9)  # Initial volumetric water content
                theta0s[i, 1] = theta0s[i, 0] * np.sqrt((err_mass/mass_w)**2 + (V0mms[i, 1]/V0mms[i, 0])**2)  # error on initial volumetric water content
                theta0s[i, 2] = theta0s[i, 0] - theta0s[i, 1]  # min initial volumetric water content
                theta0s[i, 3] = theta0s[i, 0] + theta0s[i, 1]  # max initial volumetric water content
                # Initial dry mass density [kg/m³]
                rhods[i, 0] = mass_s*1e-3 / (V0mms[i, 0]*1e-9)  # Initial dry mass density
                rhods[i, 1] = rhods[i, 0] * np.sqrt((err_mass/mass_s)**2 + (V0mms[i, 1]/V0mms[i, 0])**2)  # error on initial dry mass density
                rhods[i, 2] = rhods[i, 0] - rhods[i, 1]  # min initial dry mass density
                rhods[i, 3] = rhods[i, 0] + rhods[i, 1]  # max initial dry mass density
                # Initial porosity
                poro0s[i, :] = s.Get_n_from_rhod(rhods[i, 0], calculate_ci=True, rhodci=[rhods[i, 2], rhods[i, 3]], rhosci=[s.rhos-s.err_rhos, s.rhos+s.err_rhos])  # Initial porosity
                s.n0 = poro0s[i, 0]  # assign porosity to soil class instance
                s.err_n = poro0s[i, 1]  # assign error on porosity to soil class instance
                s.n = s.n0  # assign porosity to soil class instance
                # Initial void ratio
                e0s[i, :] = s.Get_e_from_n(poro0s[i, 0], calculate_ci=True)  # Initial void ratio
                # Initial saturation
                Sw0s[i, :] = s.Get_Sw_from_thetaw(theta0s[i, 0], calculate_ci=True, thetawci=[theta0s[i, 2], theta0s[i, 3]])  # Initial saturation
            
    # After going through database, updated dataframe
    # Water content, error on water content, min water content, max water content
    Update_df(df, "w0", w0s[:, 0], dfwidth)
    Update_df(df, "err_w0", w0s[:, 1]) 
    Update_df(df, "w0_min", w0s[:, 2])
    Update_df(df, "w0_max", w0s[:, 3])
    # Volumetric water content, error on volumetric water content, min volumetric water content, max volumetric water content
    Update_df(df, "theta0", theta0s[:, 0], dfwidth+1)
    Update_df(df, "err_theta0", theta0s[:, 1])
    Update_df(df, "theta0_min", theta0s[:, 2])
    Update_df(df, "theta0_max", theta0s[:, 3])
    # Saturation, error on saturation, min saturation, max saturation
    Update_df(df, "Sw0", Sw0s[:, 0], dfwidth+2)
    Update_df(df, "err_Sw0", Sw0s[:, 1])
    Update_df(df, "Sw0_min", Sw0s[:, 2])
    Update_df(df, "Sw0_max", Sw0s[:, 3])
    # Initial sample section, error on initial sample section, min initial sample section, max initial sample section
    Update_df(df, "S0_mm2", S0mms[:, 0], dfwidth+3)   
    Update_df(df, "err_S0_mm2", S0mms[:, 1])
    Update_df(df, "S0_mm2_min", S0mms[:, 2])
    Update_df(df, "S0_mm2_max", S0mms[:, 3])
    # Initial sample volume, error on initial sample volume, min initial sample volume, max initial sample volume
    Update_df(df, "V0_mm3", V0mms[:, 0], dfwidth+4)
    Update_df(df, "err_V0_mm3", V0mms[:, 1])
    Update_df(df, "V0_mm3_min", V0mms[:, 2])
    Update_df(df, "V0_mm3_max", V0mms[:, 3])
    # Dry mass density, error on dry mass density, min dry mass density, max dry mass density
    Update_df(df, "rhod_kgm3", rhods[:, 0], dfwidth+5)
    Update_df(df, "err_rhod_kgm3", rhods[:, 1])
    Update_df(df, "rhod_kgm3_min", rhods[:, 2])
    Update_df(df, "rhod_kgm3_max", rhods[:, 3])
    # Porosity, error on porosity, min porosity, max porosity
    Update_df(df, "poro0", poro0s[:, 0], dfwidth+6)
    Update_df(df, "err_poro0", poro0s[:, 1])
    Update_df(df, "poro0_min", poro0s[:, 2])
    Update_df(df, "poro0_max", poro0s[:, 3])
    # Void ratio, error on void ratio, min void ratio, max void ratio
    Update_df(df, "e0", e0s[:, 0], dfwidth+7)
    Update_df(df, "err_e0", e0s[:, 1])
    Update_df(df, "e0_min", e0s[:, 2])
    Update_df(df, "e0_max", e0s[:, 3])

    # Save to new excel file
    df.to_excel(os.path.join(fileloc, filename[:-5] + "_with_properties.xlsx"), index=False)


