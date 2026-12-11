from gfp_prog_tools.soils import Soil

input_file = "C:\\Users\\floodpage\\OneDrive - UCL\\Documents\\02_Excalibur\\07_Soil_parameters\\North_Sea_Sand_granulometry.xlsx"
output_file = "C:\\Users\\floodpage\\OneDrive - UCL\\Documents\\02_Excalibur\\07_Soil_parameters\\Plot_Particle_size_distribution"
s = Soil("NSS")
s.plot_granulometry(input_file, "ToPlot", output_file, fmt="pdf")

