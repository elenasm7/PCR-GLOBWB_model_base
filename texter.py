
# import numpy as np
# import netCDF4 as nc
#%%
import xarray as xr
import matplotlib.pyplot as plt

# %%
import xarray as xr
import matplotlib.pyplot as plt

point = dict(lat=52.10, lon=5.18, method="nearest")

def first_var(ds):
    return ds[list(ds.data_vars)[0]]

fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, sharex=True, figsize=(9, 7), gridspec_kw={"height_ratios": [1, 2]}
)

# read in the data
storLow_richards_2 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_efficieny_updates_core1_3_test2/netcdf/storLowTotal_dailyTot_output.nc')
storUpp_richards_2 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_efficieny_updates_core1_3_test2/netcdf/storUppTotal_dailyTot_output.nc')
precipitation = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_warmedup/netcdf/precipitation_dailyTot_output.nc')
evap = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_warmedup/netcdf/totalEvaporation_dailyTot_output.nc')
d_runoff = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_warmedup/netcdf/directRunoff_dailyTot_output.nc')

storLow = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_warmedup/netcdf/storLowTotal_dailyTot_output.nc')
storUpp = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_warmedup/netcdf/storUppTotal_dailyTot_output.nc')

storLow_richards_3 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_multilayer_test_refactor/netcdf/storLowTotal_dailyTot_output.nc')
storUpp_richards_3 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_multilayer_test_refactor/netcdf/storUppTotal_dailyTot_output.nc')
storLow_richards_4 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_multilayer_test_2/netcdf/storLowTotal_dailyTot_output.nc')
storUpp_richards_4 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_multilayer_test_2/netcdf/storUppTotal_dailyTot_output.nc')

# fluxes
p = first_var(precipitation).sel(**point)
losses = -(first_var(evap).sel(**point) + first_var(d_runoff).sel(**point))

p_s = p.to_series()
losses_s = losses.to_series()
ax_top.bar(p_s.index, p_s.values, width=1, label="Precipitation", color='#2660A4')
ax_top.bar(losses_s.index, losses.values, width=1, label="Evaporation + direct runoff (−)", color='#BF0A36')
# ax_top.bar(series.index, series.values, width=1)
ax_top.axhline(0, color="grey", linewidth=0.5)
ax_top.set_ylabel("Flux [m/day]")
ax_top.set_title("Fluxes at the selected cell")
ax_top.legend()



# upper layer
storUpp_richards_4["upper_soil_storage"].sel(**point).plot(ax=ax_bot, label="Upper - Richards' Multilayer 2", color='#2A2D34')
storUpp_richards_3["upper_soil_storage"].sel(**point).plot(ax=ax_bot, label="Upper - Richards' refactor", color='#A3E7FC')
storUpp_richards_2["upper_soil_storage"].sel(**point).plot(ax=ax_bot, label="Upper - Richards' 3 test", color='#06D6A0')

storUpp["upper_soil_storage"].sel(**point).plot(ax=ax_bot, label="Upper - Original", color='#FB62F6')

# lower layer
storLow_richards_4["lower_soil_storage"].sel(**point).plot(ax=ax_bot, linestyle="--", label="Lower - Richards' Multilayer 2", color='#2A2D34')
storLow_richards_3["lower_soil_storage"].sel(**point).plot(ax=ax_bot, linestyle="--", label="Lower - Richards' refactor", color='#2660A4')
storLow_richards_2["lower_soil_storage"].sel(**point).plot(ax=ax_bot, linestyle="--", label="Lower - Richards' 3 test", color='#009B72')

storLow["lower_soil_storage"].sel(**point).plot(ax=ax_bot, linestyle="--", label="Lower - Original", color='#C879FF')

ax_bot.set_ylabel("Soil storage [m]")
ax_bot.set_xlabel("Date")
ax_bot.set_title("Soil storage at the selected cell")
ax_bot.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)

plt.tight_layout()
plt.show()

# %%
