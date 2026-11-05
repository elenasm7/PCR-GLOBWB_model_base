
# import numpy as np
# import netCDF4 as nc
#%%
import xarray as xr
import matplotlib.pyplot as plt
# #read in the data
storLow_richards_2 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_extended/netcdf/storLowTotal_dailyTot_output.nc')
storUpp_richards_2 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_extended/netcdf/storUppTotal_dailyTot_output.nc')
print(storLow_richards_2.lat.values.min(), storLow_richards_2.lat.values.max(), 
      storLow_richards_2.lon.values.min(), storLow_richards_2.lon.values.max())


#storLow_richards_1 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards/netcdf/storLowTotal_dailyTot_output.nc')
#storUpp_richards_1 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards/netcdf/storUppTotal_dailyTot_output.nc')
#print(storLow_richards_1.lat.values.min(), storLow_richards_1.lat.values.max(), 
      #storLow_richards_1.lon.values.min(), storLow_richards_1.lon.values.max())


storLow = xr.open_dataset('../data/output/30arcminutes/pcrglobwb/netcdf/storLowTotal_dailyTot_output.nc')
storUpp = xr.open_dataset('../data/output/30arcminutes/pcrglobwb/netcdf/storUppTotal_dailyTot_output.nc')
print(storLow.lat.values.min(), storLow.lat.values.max(), 
      storLow.lon.values.min(), storLow.lon.values.max())

# print(storUpp.dimensions["lat"])

point = dict(lat=52.10, lon=5.18, method="nearest")

fig, ax = plt.subplots(figsize=(9, 5))

# upper layer
storUpp_richards_2["upper_soil_storage"].sel(**point).plot(ax=ax, label="Upper - Richards (run 2)")
# storUpp_richards_1["upper_soil_storage"].sel(**point).plot(ax=ax, label="Upper - Richards (run 1)")
storUpp["upper_soil_storage"].sel(**point).plot(ax=ax, label="Upper - original")

# lower layer
storLow_richards_2["lower_soil_storage"].sel(**point).plot(ax=ax, linestyle="--", label="Lower - Richards (run 2)")
# storLow_richards_1["lower_soil_storage"].sel(**point).plot(ax=ax, linestyle="--", label="Lower - Richards (run 1)")
storLow["lower_soil_storage"].sel(**point).plot(ax=ax, linestyle="--", label="Lower - original")

ax.set_ylabel("Soil storage [m]")
ax.set_title("Soil storage at the selected cell")
ax.legend()
plt.show()



print(ds.time.values.min(), ds.time.values.max())

#2022-01-01T00:00:00.000000000 2022-01-30T00:00:00.000000000
# %%
import xarray as xr
import matplotlib.pyplot as plt
# #read in the data
storLow_richards_3 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_test/netcdf/storLowTotal_dailyTot_output.nc')
storUpp_richards_3 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_test/netcdf/storUppTotal_dailyTot_output.nc')
storLow_richards_3_2 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_warmedup/netcdf/storLowTotal_dailyTot_output.nc')
storUpp_richards_3_2 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards_warmedup/netcdf/storUppTotal_dailyTot_output.nc')

#print(storLow_richards_2.lat.values.min(), storLow_richards_2.lat.values.max(), 
#      storLow_richards_2.lon.values.min(), storLow_richards_2.lon.values.max())


#storLow_richards_1 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards/netcdf/storLowTotal_dailyTot_output.nc')
#storUpp_richards_1 = xr.open_dataset('../data/output/30arcminutes/pcrglobwb_richards/netcdf/storUppTotal_dailyTot_output.nc')
#print(storLow_richards_1.lat.values.min(), storLow_richards_1.lat.values.max(), 
      #storLow_richards_1.lon.values.min(), storLow_richards_1.lon.values.max())


#storLow = xr.open_dataset('../data/output/30arcminutes/pcrglobwb/netcdf/storLowTotal_dailyTot_output.nc')
#storUpp = xr.open_dataset('../data/output/30arcminutes/pcrglobwb/netcdf/storUppTotal_dailyTot_output.nc')
#print(storLow.lat.values.min(), storLow.lat.values.max(), 
#      storLow.lon.values.min(), storLow.lon.values.max())

# print(storUpp.dimensions["lat"])

point = dict(lat=52.10, lon=5.18, method="nearest")

fig, ax = plt.subplots(figsize=(9, 5))

# upper layer
storUpp_richards_3["upper_soil_storage"].sel(**point).plot(ax=ax, label="Upper - Richards (run 2)")
storUpp_richards_3_2["upper_soil_storage"].sel(**point).plot(ax=ax, label="Upper - Richards (run 2)")
# storUpp_richards_1["upper_soil_storage"].sel(**point).plot(ax=ax, label="Upper - Richards (run 1)")
#storUpp["upper_soil_storage"].sel(**point).plot(ax=ax, label="Upper - original")

# lower layer
storLow_richards_3["lower_soil_storage"].sel(**point).plot(ax=ax, linestyle="--", label="Lower - Richards (run 2)")
storLow_richards_3_2["lower_soil_storage"].sel(**point).plot(ax=ax, linestyle="--", label="Lower - Richards (run 2)")
# storLow_richards_1["lower_soil_storage"].sel(**point).plot(ax=ax, linestyle="--", label="Lower - Richards (run 1)")
#storLow["lower_soil_storage"].sel(**point).plot(ax=ax, linestyle="--", label="Lower - original")

ax.set_ylabel("Soil storage [m]")
ax.set_title("Soil storage at the selected cell")
ax.legend()
plt.show()



#print(storLow_richards_3.time.values.min(), storLow_richards_3.time.values.max())
# %%
import numpy as np

kSatLow_numpy = np.array([0.2]*10)
satVolMoistContLow_numpy = np.array([8]*10)
resVolMoistContLow_numpy = np.array([7]*10)
kSatUpp_numpy = np.array([0.2]*10)
satVolMoistContUpp_numpy = np.array([8]*10)
resVolMoistContUpp_numpy = np.array([7]*10)
# alpha = np.array([0.5]*10)
# n = np.array([0.2]*10)
# m = np.array([1-1/n]*10)
# neta = np.array([0.02]*10)
# Ss = np.array([0.1]*10)

alpha = 0.5
n = 0.2
m = 1-1/n
neta = 0.02
Ss = 0.1

#creating dictionaries to hopefully make this easier to check types
Vars_low = {'Ks':kSatLow_numpy, 'thetaS':satVolMoistContLow_numpy, 
            'thetaR':resVolMoistContLow_numpy,
            'alpha':alpha,
            'n':n,
            'm':m,
            'neta':neta,
            'Ss':Ss}
Vars_Upp = {'Ks':kSatUpp_numpy, 'thetaS':satVolMoistContUpp_numpy, 
            'thetaR':resVolMoistContUpp_numpy,
            'alpha':alpha,
            'n':n,
            'm':m,
            'neta':neta,
            'Ss':Ss}

any_ints = any(isinstance(Vars_low[v], (float, np.float32)) for v in Vars_low.keys())
print([isinstance(Vars_low[v], (float, np.float32)) for v in Vars_low.keys()])
      
if any_ints: 
      print("Was here")
      pLow=np.array([]) #Characteristics of lower layer.
      for i in range(10):
            pars={}
            #move these to the ini file
            #pars['thetaR']=0.218
            #pars['thetaS']=0.520
            pars['alpha']= alpha
            pars['n']=n
            pars['m']=m
            #pars['Ks']=0.316
            pars['neta']=neta
            pars['Ss']=Ss    
            a=np.array([pars])
            a[0]['Ks']=kSatLow_numpy[i]
            a[0]['thetaS']=satVolMoistContLow_numpy[i]
            a[0]['thetaR']=resVolMoistContLow_numpy[i]
            pLow=np.hstack((pLow,a))

      pUpp=np.array([]) #Characteristics of upper layer.
      for i in range(10):
            pars={}
            #move these to the ini file
            #pars['thetaR']=0.218
            #pars['thetaS']=0.520
            pars['alpha']=alpha
            pars['n']=n
            pars['m']=m
            #pars['Ks']=0.316
            pars['neta']=neta
            pars['Ss']=Ss     
            b=np.array([pars])
            b[0]['Ks']=kSatUpp_numpy[i]
            b[0]['thetaS']=satVolMoistContUpp_numpy[i]
            b[0]['thetaR']=resVolMoistContUpp_numpy[i]
            pUpp=np.hstack((pUpp,b))
else:
      print("messed up")
      pLow=np.hstack(Vars_low)
      pUpp=np.hstack(Vars_Upp)

print(pUpp)
# %%

# the hstack didn't work for the else above, so looking at another option
layer_li = []
for i in range(10):
      n_dict = {}
      for vars in Vars_Upp.keys():
            if isinstance(Vars_Upp[vars], (float, np.float32)):
                  n_dict[vars] = Vars_Upp[vars]
            else:
                  n_dict[vars] = Vars_Upp[vars][i]
      layer_li=np.hstack((layer_li,n_dict))

print(layer_li)

# %%
