# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 16:07:09 2020

@author: Elena Morais 

This is refactored work originally by Joren. A seperate Code file with the 
Richard's model, unsaturated zone temperature and the energy balance included.

"""

import numpy as np
import pcraster as pcr
from dataclasses import dataclass, fields, replace 
from scipy.integrate import odeint
from scipy import optimize
# from typing import Tuple
import multiprocessing as mp

import logging
logger = logging.getLogger(__name__)

#physical constants
RHO_A = 1.2 #[kg/m^3] Density of air.
RHO_S = 1600 #[kg/m^3] Density for dry sand, Python Handbook
RHO_W = 1000 #[kg/m^3]; density of water
CP = 1012 #[J/kg/K] Specific heat of air (isobaric)
CS = 800 #[J/kg/K] Specific heat for dry sand, Python Handbook
CW = 4186 #
LAMBDA = 2.5*1e6 #[J/kg]; Specific latent heat
SIGMA=5.67*1e-8 #Wm^-2K^-4; Stephan-Boltzmann constant

#solver settings
NEWTON_DT=0.2 #[K] Temperature step, for Newton-Raphson #oldname: dT

@dataclass
class SoilParams():
    #all attributes are per cell + layer
    alpha: np.ndarray         #van Genuchten alpha
    n: np.ndarray             #van Genuchten n
    m: np.ndarray             #van Genuchten n
    neta: np.ndarray          #pore-connectivity (tortuosity) exponent in the Mualem–van Genuchten conductivity
    Ss: np.ndarray            #van Genuchten specific storage [1/m].
    Ks: np.ndarray            #saturated conductivity
    thetaR: np.ndarray        #residual moisture content
    thetaS: np.ndarray        #saturated moisture content
    l_sat: np.ndarray         #heat conductivity of fully saturated soil
    l_dry: np.ndarray         #heat conductivity of completely dry soil

    def __post_init__(self):
        #checking to make sure that all of the attributes are the same size (e.g. same number of layers)
        lengths = {f.name: len(getattr(self, f.name)) for f in fields(self)}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"Mismatched lengths: {lengths}")

    def slice_soil_chars(self,slc):
        '''
        This function takes the dictonary of soil characteristiCS
        and the slice indeces to return a new dict with the correct
        slices of the data we have.
        '''
        sliced_params = {field.name: getattr(self, field.name)[slc] for field in fields(self)}
        return replace(self, **sliced_params)

@dataclass
class GeometryParams():
    dz: np.ndarray              #layer thickness
    z: np.ndarray               #[m]; Depth of the boundaries (z[-1] is surface, z[0] is bottom)
    layerfractions: np.ndarray  #[fractions]; Used for conversion between the 2 PCR-GlobWB layers and the flexible layers.
    n: np.ndarray               #shape of the arrays

@dataclass
class BoundaryCond():
    qBot: np.ndarray            #[m/day]; Fixed bottom flux (None for free drainage)
    psiTop: np.ndarray          #[m]; Fixed matrix potential at the top. If there is water on the top; eg. 0.3.
    psiBot: np.ndarray          #[m]; Fixed matrix potential at the bottom.

@dataclass
class TimeSettings():
    dt_richards: int #[h]; timestep for the Richards model
    tstepsRich: int #min 2 in dt hours. Timestep at which the result is evaluated.
    # energy balance related time vars
    dt_short: int
    SW_fractions: np.ndarray
    Tair_list: np.ndarray

    @property
    def t(self) -> np.ndarray: #Number of days per integration of Richards Model
        return np.linspace(0,self.dt_richards/24,self.tstepsRich)

    def __post_init__(self):
        l = 24 / self.dt_short
        if self.dt_richards % self.dt_short != 0:
            raise ValueError(f"not-multiple error (dt_richards: {self.dt_richards} & dt_short: {self.dt_short})")
        if 24 % self.dt_short != 0: #ensure it's evenly dividable
            raise ValueError(f"dt_short doesn't evaluate to a whole number: {24 / self.dt_short}")
        if self.SW_fractions.size != l or self.Tair_list.size != l:
            raise ValueError(f"energy balance lists are not the correct length.")
        if not np.isclose(np.sum(self.SW_fractions), 1.0):
            raise ValueError(f"SW_fractions are not summing up to 1, {np.sum(self.SW_fractions)}")


def initialiseRichards(self):
    msg = 'Begin initialisation Richards model!'
    logger.info(msg)

    #Dimensions of the original basin
    self.basin_shape = np.shape(pcr.pcr2numpy(self.parameters.kSatUpp, np.nan))
    
    #Convert relevant variables to numpy and Flatten Input Data:
    kSatUpp_numpy = pcr.pcr2numpy(self.parameters.kSatUpp, np.nan).flatten()
    kSatLow_numpy = pcr.pcr2numpy(self.parameters.kSatLow, np.nan).flatten()
    satVolMoistContUpp_numpy = pcr.pcr2numpy(self.parameters.satVolMoistContUpp, np.nan).flatten()
    satVolMoistContLow_numpy = pcr.pcr2numpy(self.parameters.satVolMoistContLow, np.nan).flatten()
    resVolMoistContUpp_numpy = pcr.pcr2numpy(self.parameters.resVolMoistContUpp, np.nan).flatten()
    resVolMoistContLow_numpy = pcr.pcr2numpy(self.parameters.resVolMoistContLow, np.nan).flatten()
    thickUpp = pcr.pcr2numpy(self.parameters.thickUpp, np.nan).flatten()
    thickLow = pcr.pcr2numpy(self.parameters.thickLow, np.nan).flatten()
    storUpp_numpy = pcr.pcr2numpy(self.storUpp, np.nan).flatten()
    storLow_numpy = pcr.pcr2numpy(self.storLow, np.nan).flatten()
    #van Genuchten variables
    vgAlpha_numpy = pcr.pcr2numpy(self.vanGenuchtenAlpha, np.nan).flatten()
    vgN_numpy = pcr.pcr2numpy(self.vanGenuchtenN, np.nan).flatten()
    vgNeta_numpy = pcr.pcr2numpy(self.vanGenuchtenNeta, np.nan).flatten() #pore-connectivity (tortuosity) exponent
    vgSs_numpy = pcr.pcr2numpy(self.vanGenuchtenSsat, np.nan).flatten() #van Genuchten specific storage [1/m]
    vgM_numpy = 1 - 1 / vgN_numpy
    
    #Number of cells
    self.nCells = len(kSatUpp_numpy)
    
    #MODEL DIMENSIONS

    #Depth:
    dzUpp_numpy = thickUpp.flatten()
    dzLow_numpy = thickLow.flatten()
    
    #ADDED FOR MULTIPLE LAYERS: START
    dz_pcr = np.vstack((dzLow_numpy, dzUpp_numpy)) #[m]; Thickness of soil layers in PCR-GlobWB.
    #Added for Layer Boundaries
    z_Tot = dz_pcr.sum(axis=0) #[m]; Total thickness of all soil layers together.
    
    #if evaluates as true will pass the first section (2 layers), else is for multilayer
    if self.layerFactorRichards>0:
        layerfractions = np.zeros((self.numberOfSoilLayers,int(self.layerFactorRichards*self.numberOfSoilLayers),self.nCells))
        for i in range(2):
            for j in range(self.layerFactorRichards):
                layerfractions[i, i*self.layerFactorRichards+j,:] = 1/self.layerFactorRichards
        
        dz = np.array([np.dot(layerfractions[:,:,i].T, dz_pcr[:,i]) for i in range(self.nCells)]).T
        z = np.zeros(self.nCells)
        for i in range(len(dz[:,0])):
            z = np.vstack((z,dz[:i+1,:].sum(axis=0)))
    
    else:
        validUpp = dzUpp_numpy[dzUpp_numpy > 0] # removing where the thickness is zero (which would remove all layers)
        BoundUpp = np.argmax((self.layerBoundariesRichards>=float(np.nanmin(validUpp))) & (self.layerBoundariesRichards<=float(np.nanmax(validUpp)))) #Index where boundary of the upper layer is.
        BoundUpp_all = (self.layerBoundariesRichards>=np.nanmin(validUpp)) & (self.layerBoundariesRichards<=np.nanmax(validUpp)) 
        BoundUpp_all[BoundUpp] = 0 #Other boundaries in range of upper soil thickness are deleted.
        self.layerBoundariesRichards = self.layerBoundariesRichards[BoundUpp_all==False]

        validZ_Tot = z_Tot[z_Tot > 0] #same as the upper layer
        BoundLow = np.argmax((self.layerBoundariesRichards>=np.nanmin(validZ_Tot)) & (self.layerBoundariesRichards<=np.nanmax(validZ_Tot))) #Index were boundary of the lower layer is
        BoundLow_all = (self.layerBoundariesRichards>=np.nanmin(validZ_Tot)) & (self.layerBoundariesRichards<=np.nanmax(validZ_Tot))
        BoundLow_all[BoundLow] = 0 #Other boundaries in range of lower soil thickness are deleted.
        self.layerBoundariesRichards = self.layerBoundariesRichards[BoundLow_all==False]
        
        #Give every cell the appropriate thicknesses.
        self.layerBoundariesRichards = np.array([ self.layerBoundariesRichards,]*self.nCells).T
        self.layerBoundariesRichards[BoundUpp,:] = dzUpp_numpy
        self.layerBoundariesRichards[BoundLow,:] = z_Tot
        
        z= self.layerBoundariesRichards[-1,:] - self.layerBoundariesRichards
        z=np.flip(z, axis=0) #[m]; Depth of the boundaries (z[-1] is surface, z[0] is bottom)
        dz=z[1:,:]-z[:-1,:] #[m]; Thickness of the layers.
        
        layerfractions=np.zeros((self.numberOfSoilLayers,len(dz),self.nCells)) #[fractions]; Used for conversion between the 2 PCR-GlobWB layers and the flexible layers.
        for j in range(len(dz)):
            if j<BoundLow-BoundUpp:
                i=0
            else:
                i=1
            logger.info(f"{layerfractions[i, j, :].shape}, {dz[j, :].shape}, {dz_pcr[i, :].shape}")
            layerfractions[i, j,:]=dz[j,:]/dz_pcr[i,:]
        self.layerFactorRichards=BoundLow-BoundUpp #Number of layers in which the lowest PCR-GlobWB layer is divided.
        
        msg='Using layerBoundariesRichards'
        logger.info(msg)
        msg='number of layers: {}'.format(len(dz[:,0]))
        logger.info(msg)
        
        #ADDED FOR MULTIPLE LAYERS: STOP
    
    #Shape of the arrays (axis=0 is soil layers, axis=1 is number of cells.)
    n=np.array([len(dz), self.nCells])

    self.geop = GeometryParams(dz=dz,z=z,layerfractions=layerfractions,n=n)

    #Time: (Richards + ENERGY BALANCE)
    self.time_settings = TimeSettings(dt_richards=self.timestepRichards,
                                    tstepsRich=self.tstepsRichards,
                                    dt_short=self.dTShortRichards, 
                                    SW_fractions=self.SWFractionsRichards,
                                    Tair_list=self.TairRichards)
    
    # soil property constants for thermal conductivity
    l_sat=1.38*np.ones((len(z)-1, self.nCells)) #[W/m^2/K] for Silt Loam from Lu and Dong, 2015. --> Update this in a later version!
    l_dry=0.218*np.ones((len(z)-1, self.nCells))  #[W/m^2/K] for Silt Loam from Lu and Dong, 2015. --> Update this in a later version!

    #initalizing upper and lower layer characteristiCS dict
    pLow = {'alpha':vgAlpha_numpy,
            'n':vgN_numpy,
            'm':vgM_numpy,
            'neta':vgNeta_numpy,
            'Ss':vgSs_numpy,
            'Ks':kSatLow_numpy,
            'thetaS':satVolMoistContLow_numpy,
            'thetaR':resVolMoistContLow_numpy}
    pUpp = {'alpha':vgAlpha_numpy,
            'n':vgN_numpy,
            'm':vgM_numpy,
            'neta':vgNeta_numpy,
            'Ss':vgSs_numpy,
            'Ks':kSatUpp_numpy,
            'thetaS':satVolMoistContUpp_numpy,  #[-]; Saturated moisture content of every layer and cell.
            'thetaR':resVolMoistContUpp_numpy} #[-]; Residual moisture content of every layer and cell.
    
    # using pLow.keys since they both have the same keys
    p={key: np.vstack(([pLow[key],]*self.layerFactorRichards, [pUpp[key],]*(len(dz)-self.layerFactorRichards))) for key in pLow.keys()} #Dictionary with soil characteristiCS.
    p['l_sat'] = l_sat
    p['l_dry'] = l_dry
    # theta_soil=1.-self.thetaS #[-]; Soil fraction #move this to later

    self.p=SoilParams(**p)

    #VEGETATION TYPES: (moved to runRichards for the time being — only place currently accessed)
    # global veg_alpha #, veg, Kcrop, ra_factor, evap_fraction, rootfraction
    
    #INITIAL VALUES AND BOUNDARY CONDITIONS
    #IV TEMPERATURE
    #Initial soil temperature
    self.soiltemperature=280.*np.ones((n[0], self.nCells, 1)) #[K]; Array with soil temperature
    
    #IV RICHARDS
    qBot = np.array([None,]*self.nCells) #[m/day]; Fixed bottom flux (None for free drainage)
    psiTop = np.array([None,]*self.nCells) #[m]; Fixed matrix potential at the top. If there is water on the top; eg. 0.3.
    psiBot = np.array([None,]*self.nCells) #[m]; Fixed matrix potential at the bottom.
    self.bc = BoundaryCond(qBot=qBot,psiTop=psiTop,psiBot=psiBot)
    
    storTot = np.vstack((storLow_numpy, storUpp_numpy)) #Initial storage in the subsurface
    self.storTotRich = np.array([np.dot(self.geop.layerfractions[:,:,i].T, storTot[:,i]) for i in range(self.nCells)]).T #Coversion to multiple layers.
    
    msg='Initialisation Richards model finished!'
    logger.info(msg)
    return self

def runRichards(self, meteo, groundwater):
    
    #CONVERSION TO NUMPY
    msg='Starting run with Richards model'
    logger.info(msg)
    
    Tair=pcr.pcr2numpy(meteo.temperature, np.nan)
    cloudCover=pcr.pcr2numpy(meteo.cloudCover, np.nan)
    vaporPressure=pcr.pcr2numpy(meteo.vaporPressure, np.nan)
    rsw=pcr.pcr2numpy(meteo.rsw, np.nan)
    
    storGroundwater=pcr.pcr2numpy(groundwater.storGroundwater, np.nan)
    
    infiltration_numpy=pcr.pcr2numpy(self.infiltration, 0.)
    storUpp_numpy=pcr.pcr2numpy(self.storUpp, np.nan)
    storLow_numpy=pcr.pcr2numpy(self.storLow, np.nan)
    actTranspiUpp_numpy=pcr.pcr2numpy(self.actTranspiUpp, np.nan)
    actTranspiLow_numpy=pcr.pcr2numpy(self.actTranspiLow, np.nan)
    actBareSoilEvap_numpy=pcr.pcr2numpy(self.actBareSoilEvap, np.nan)
    
    msg='Converting to numpy completed! We can start to run the model.'
    logger.info(msg)
    
    #%% INITIALISATION
    
    #Flatten the input
    infiltration_numpy=infiltration_numpy.flatten()
    actTranspiUpp_numpy=actTranspiUpp_numpy.flatten()
    actTranspiLow_numpy=actTranspiLow_numpy.flatten()
    actBareSoilEvap_numpy=actBareSoilEvap_numpy.flatten()
    storUpp_numpy=storUpp_numpy.flatten()
    storLow_numpy=storLow_numpy.flatten()
    storGroundwater=storGroundwater.flatten()
    
    cloudCover=cloudCover.flatten()
    vaporPressure=vaporPressure.flatten()
    S0 = rsw.flatten()
    Tair = Tair.flatten()
    Tair += 273.15 #To convert to Kelvin
    
    #Check NaN index:
    #Some cells are masked or do not take part in the model. These are not included in the computation.
    nanindexUpp = np.isnan(storUpp_numpy)
    nanindexLow = np.isnan(storLow_numpy)
    if (nanindexUpp == nanindexLow).all():
        msg='nanindex Upp == Low'
        logger.info(msg)
    else:
        msg = 'ERROR!!... nanindexUpp!=Low'
        logger.warning(msg)
        
    nanindex = np.nonzero(nanindexUpp)[0]
    nanindex = nanindex-np.arange(len(nanindex)) #The index changes if more values are inserted. This is the correction for this.
    
    #New n corrected for NaN-values.
    n1 = self.geop.n.copy()
    n1[1] = n1[1]-np.sum(nanindexUpp)
    
    #Remove NaN values:
    Tair = Tair[nanindexUpp==False]
    vaporPressure = vaporPressure[nanindexUpp==False]
    S0 = S0[nanindexUpp==False]
    cloudCover = cloudCover[nanindexUpp==False]
    
    #COMPUTE MODEL INPUT:
    
    #Surface Energy Balance Input
    ra=69 #For Grass--> update this and make in mobile in a later version.
       
    RH = ComputeRH(vaporPressure, Tair)#[]; Relative humidity--> update this in a later version.
    RH[RH>1.] = 0.99 #Since different data to compute the relative humidity, sometimes it reaches unrealistic values.

    veg_alpha = np.full(self.nCells, 0.25)  # [-]; Albedo (reference grass)
    S0 = S0*(1-veg_alpha[nanindexUpp==False])*24*3600 #[J/m^2]; Incoming short wave solar radiation in a day.
    
    #Richards Equation Input
    storTot_old = np.array([np.dot(self.geop.layerfractions[:,:,i]>0, self.storTotRich[:,i]) for i in range(self.nCells)]).T
    storTot_old_real = np.vstack((storLow_numpy, storUpp_numpy))
    diff = storTot_old_real-storTot_old #Check if there is a difference the input from PCR-GlobWB and my input. Sometimes there is a small change--> is water extracted somewhere else?
    diff = np.array([np.dot(self.geop.layerfractions[:,:,i].T, diff[:,i]) for i in range(self.nCells)]).T
    
    #Correct for possible different initial conditions.
    self.storTotRich += diff #Difference is added, to correct for this.
    
    #Correct for empty layers.            
    no_stor = self.storTotRich[:, nanindexUpp==False]<0
    if np.array(no_stor).any():
        msg='Start storage is empty in some cells!'
        logger.warning(msg)
        diff = -self.storTotRich[:, nanindexUpp==False]*no_stor
        diff = diff.sum(axis=0)
        self.storTotRich[:, nanindexUpp==False][no_stor] = 0
        j = 1 
        no_stor = no_stor.sum(axis=0)>0
        while np.array(diff>0).any():
            if j>self.geop.n[0]:
                msg='Layers are completely empty!!!!'
                logger.warning(msg)
                diff=0
            else:
                self.storTotRich[:, nanindexUpp==False][-j,no_stor] -= diff[no_stor]
                no_stor = self.storTotRich[:, nanindexUpp==False][-j,:]<0
                if np.array(no_stor).any():
                    diff = -self.storTotRich[:, nanindexUpp==False][-j,:]*no_stor
                    self.storTotRich[:, nanindexUpp==False][-j,no_stor] = 0
                    j += 1
                else: 
                    diff = 0
    
    #Evaporation
    plantevap=np.vstack((actTranspiLow_numpy, actTranspiUpp_numpy+actBareSoilEvap_numpy))
    if np.array(plantevap>storTot_old_real).any(): #Check if evaporation is more than available water.
        msg='Too much evaporation!'
        logger.warning(msg)
        plantevap[plantevap>storTot_old_real]-=plantevap[plantevap>storTot_old_real]-storTot_old_real[plantevap>storTot_old_real] #Decrease evaporation.
    
    plantevap=np.array([np.dot(self.geop.layerfractions[:,:,i].T, plantevap[:,i]) for i in range(self.nCells)]).T #[m]; Evaporation per layer
    plantevap=plantevap[:,nanindexUpp==False]
    
    ETpm=plantevap.sum(axis=0) #[m]; Total evaporation per cell
    
    #Added for 3H
    Ts=np.ones((len(self.time_settings.SW_fractions), sum(nanindexUpp==False)))*Tair #[K]; Skin temperature
    Rn=np.zeros((len(self.time_settings.SW_fractions), sum(nanindexUpp==False))) #[J/m^2]; Net Radiation
    H=np.zeros((len(self.time_settings.SW_fractions), sum(nanindexUpp==False))) #[J/m^2]; Sensible Heat Flux
    G=np.zeros((len(self.time_settings.SW_fractions), sum(nanindexUpp==False))) #[J/m^2]; Ground Heat Flux
    Sn=np.zeros((len(self.time_settings.SW_fractions), sum(nanindexUpp==False))) #[J/m^2]; Net Incoming Shortwave Radiation
    Ln=np.zeros((len(self.time_settings.SW_fractions), sum(nanindexUpp==False))) #[J/m^2]; Net Outgoing Longwave Radiation
    LE=np.zeros((len(self.time_settings.SW_fractions), sum(nanindexUpp==False))) #[J/m^2]; Latent Heat Flux.
    
    #Add a daily cycle to climatological input.
    S0_3H=S0*self.time_settings.SW_fractions #3 hourly incoming shortwave
    Tair_3H=Tair+self.time_settings.Tair_list.T #3 hourly air temperature
    ETpm_3H=ETpm*self.time_settings.SW_fractions #3 hourly latent heat

    theta0=self.storTotRich[:,nanindexUpp==False]/self.geop.dz[:,nanindexUpp==False] #[-]; Soil moisture content.
    theta0=theta0+self.p.thetaR[:, nanindexUpp==False]
    
    #Correct for possible oversaturated layers.
    excess=np.zeros(self.geop.n) #[m]; spill from oversaturated layers. Some layers were initially oversaturated due to the addition of diff.

    #New Fix
    theta0=np.insert(theta0, nanindex, np.nan, axis=1)
    oversaturated=theta0>self.p.thetaS #Check if there is too much water in some cells!
    watercontent=(theta0-self.p.thetaR)*self.geop.dz
    theta0[oversaturated]=self.p.thetaS[oversaturated]
    self.storTotRich=(theta0-self.p.thetaR)*self.geop.dz
    excess[oversaturated]+=watercontent[oversaturated]-self.storTotRich[oversaturated]
    theta0=theta0[:,nanindexUpp==False]
    
    qTop=-infiltration_numpy #[m/day] Infiltration flux.
    
    #Define empty arrays for interflow and saturation excess
    interflow=np.zeros((int(self.geop.n[0]/2),n1[1])) #[m]
    satexcess=np.zeros((int(self.geop.n[0]/2),n1[1])) #[m]
        
    theta_run=theta0 #Soil moisture content for during the model, to keep the initial conditions for comparison.
        
    #Heat Function Input
    T0=self.soiltemperature[:,nanindexUpp==False, -1].reshape(n1) #[K]; Initial soil temperature
    T_avg=T0
    
    #%% RUN MODEL
    '''
    SURFACE ENERGY BALANCE
    '''
    p_se_1 = self.p.slice_soil_chars(np.s_[:, ~nanindexUpp])
    psi0=inv_thetaFun(theta0, p_se_1) #[m]; Compute matric potential
    psi0=psi0.flatten() #Fluxmodel needs flattened input.
    q =fluxModel2(psi0,n1,p_se_1,qTop[nanindexUpp==False],self.bc.qBot, self.bc.psiTop[nanindexUpp==False],self.bc.psiBot[nanindexUpp==False], self.geop.z[:,nanindexUpp==False], T0); #Compute fluxes before model run.
    qOutUpp=q[self.layerFactorRichards,:] #[m/day]; Outflow upper layer at specific time steps (check for percUpp)
    qOutLow=q[0,:] #[m/day]; Outflow lower layer at specific time steps (check for percLow)
    psi0=psi0.reshape(n1)
    
    i_last=0 #Index of last time the Richards model was run, needed for the second loop.
    
    for i in range(len(self.time_settings.SW_fractions)): #Loop for Energy Balance
        Ts[i,:] = optimize.newton(func=radiation_f2, x0=Ts[i,:], fprime=radiation_deriv2, args=(Tair_3H[i,:], T0[-1,:], RH, cloudCover, S0_3H[i,:], ra, self.time_settings.dt_short, self.geop.dz[-1, nanindexUpp==False], theta_run, p_se_1.thetaS, p_se_1.l_sat, p_se_1.l_dry, ETpm_3H[i,:]), maxiter=150)
        Rn[i,:], H[i,:], LE[i,:], G[i,:], Sn[i,:], Ln[i,:] = ComputeFluxes2(Ts[i,:], Tair_3H[i,:], T0[-1,:], RH, cloudCover, S0_3H[i,:], ra, self.time_settings.dt_short, self.geop.dz[-1, nanindexUpp==False], theta_run, p_se_1.thetaS, p_se_1.l_sat, p_se_1.l_dry, ETpm_3H[i,:])
        
# =============================================================================
#         '''
#         HEAT EQUATION: could also be placed in main loop (commented out)
#         '''
#         T0=T0.flatten() #Input data odeint has to be flattened.
#         T1 = odeint(heatFun3,T0,t,args=(q, z[:,nanindexUpp==False], CW, CS, theta_run, theta_soil[:, nanindexUpp==False], l_sat[:,nanindexUpp==False], l_dry[:,nanindexUpp==False], n1, self.time_settings.dt_richards), mxstep=1000)
#         T1=T1[-1,:].reshape(n1)
#         T0=T1
# =============================================================================
        
        if int((i+1)*self.time_settings.dt_short)%self.time_settings.dt_richards==0: #Loop for Richards Model
            msg='Run model at t={}h'.format(int((i+1)*self.time_settings.dt_short))
            logger.info(msg)
            
            #Subtract Evaporation.
            #theta_top_new=(self.storTotRich[:, nanindexUpp==False]-plantevap*SW_fractions[i_last:i+1].sum())/dz[:,nanindexUpp==False]
            #%% WEIRD ERROR
            
            theta_top_new=self.storTotRich[:, nanindexUpp==False]-plantevap*self.time_settings.SW_fractions[i_last:i+1].sum()
            
            #Check if storage is not negative due to evaporation and translate this to other layers.
            no_stor=theta_top_new<0
            if np.array(no_stor).any():
                msg='Layers are empty in some cells!'
                logger.warning(msg)
                diff=-theta_top_new*no_stor
                diff=diff.sum(axis=0)
                theta_top_new[no_stor]=0
                j=1
                no_stor=no_stor.sum(axis=0)>0
                while np.array(diff>0).any():
                    if j>self.geop.n[0]:
                        msg='Layers are completely empty!!!!'
                        logger.warning(msg)
                        diff=0
                    else:
                        theta_top_new[-j,no_stor]-=diff[no_stor]
                        no_stor=theta_top_new[-j,:]<0
                        if np.array(no_stor).any():
                            diff=-theta_top_new[-j,:]*no_stor
                            theta_top_new[-j,no_stor]=0
                            j+=1
                        else: 
                            diff=0

            i_last=i+1 #Update index of Richards run.
            
            theta_top_new=theta_top_new/self.geop.dz[:,nanindexUpp==False]
            theta_top_new=theta_top_new+self.p.thetaR[:, nanindexUpp==False] #[-]; New soil moisture content

            ##### call the new funtion here --- trying to make this usable for both methods of Richards' #####
            if self.richardsImplementation == 'head_based':
                theta, q0, q = Richards_headbased_solver(self,n1,theta_top_new,p_se_1,qTop,T0, nanindexUpp)
            else:
                raise ValueError(f"richardsImplementation set to incorrect value: {self.richardsImplementation} is not a recognized option")

            #Make a list of the percolation (to check the waterbalance) from pre-solver
            qOutUpp=np.vstack((qOutUpp, q0[self.layerFactorRichards,:]))
            qOutLow=np.vstack((qOutLow, q0[0,:]))
            
            #Make a list of the percolation (to check the waterbalance)
            qOutUpp=np.vstack((qOutUpp, q[self.layerFactorRichards,:]))
            qOutLow=np.vstack((qOutLow, q[0,:]))
            
            '''
            HEAT EQUATION: can be placed in EB loop, but it makes it a little slower.
            '''
            
            #Added for 3H
            #T0[-1, :]=np.nanmean(Ts[i_last:i,:], axis=0) #Give the skin temperature as input for upper layer.
            T0[-1, :] = Ts[i,:]
            T0 = T0.flatten(order='F') #Input data odeint has to be flattened.
            theta_soil = 1 - p_se_1.thetaS
            T1 = odeint(heatFun3,T0,self.time_settings.t,args=(q, self.geop.z[:,nanindexUpp==False], CW, CS, theta, 
                                            theta_soil, 
                                            p_se_1.l_sat, 
                                            p_se_1.l_dry, n1, self.time_settings.dt_richards),  
                                            mxstep=10000) #ml=1, mu=2,
            #T1 = odeint(heatFun4,T0,t,args=(q, z[:,nanindexUpp==False], CW, CS, theta, theta_soil[:, nanindexUpp==False], l_sat[:,nanindexUpp==False], l_dry[:,nanindexUpp==False], n1, self.time_settings.dt_richards, Ts[i_last:i,:].mean(axis=0)), mxstep=1000)
            T1=T1[-1,:].reshape(n1,order='F')
            T0=T1
            T_avg=np.dstack((T_avg, T1))
            
            #T_avg=np.dstack((T_avg, T0))
            
            theta=np.insert(theta, nanindex, np.nan, axis=1)
        
            #check for oversaturation:
            #New check:
            oversaturated=theta>self.p.thetaS
            watercontent=(theta-self.p.thetaR)*self.geop.dz
            theta[oversaturated]=self.p.thetaS[oversaturated]
            self.storTotRich=(theta-self.p.thetaR)*self.geop.dz
            excess[oversaturated]+=watercontent[oversaturated]-self.storTotRich[oversaturated]

            #New input for the next loop.
            theta_run=theta[:, nanindexUpp==False]
    
    #%% POST PROCESSING
    
    #Compute temperature difference Ts-Tair at 6am and 6pm (check daily cycle!)
    tempDeficit_6AM=Ts[1,:]-Tair_3H[1,:]
    tempDeficit_6PM=Ts[-3,:]-Tair_3H[-3,:]
    
    T1=np.insert(T1, nanindex, np.nan, axis=1)
    T_avg=np.insert(T_avg, nanindex, np.nan, axis=1) 
    
    '''
    WB CHECK
    '''
    
    #ADDED FOR FIXING RICHARDS: START
    watercontent0=theta0*self.geop.dz[:,nanindexUpp==False]-plantevap
    watercontent=theta[:,nanindexUpp==False]*self.geop.dz[:,nanindexUpp==False]
    
    #Compute the percolation that must have taken place.
    percTot=np.zeros(n1)
    percTot[-1,:]=-(watercontent0[-1,:]-watercontent[-1,:]-qTop[nanindexUpp==False]-excess[:,nanindexUpp==False][-1,:])
    for layer in range(2, n1[0]+1):
        percTot[-layer,:]=-(watercontent0[-layer,:]-watercontent[-layer,:]-percTot[-layer+1,:]-excess[:,nanindexUpp==False][-layer,:])
    
    percUpp=percTot[self.layerFactorRichards,:]
    
    #percLow=percTot[0,:] #percLow is now taken from the total water balance, but this is also possible.
            
    percUpp=np.insert(percUpp, nanindex, np.nan)
    #percLow=np.insert(percLow, nanindex, np.nan)
    
    #Compute saturation excess and infiltration.
    interflow=excess[:self.layerFactorRichards,:]
    satexcess=excess[self.layerFactorRichards:,:]

    interflow=interflow.sum(axis=0)
    satexcess=satexcess.sum(axis=0)
    
    #Translate the new storage to the two layer PCR_GlobWB storage
    storTot_new=np.array([np.dot(self.geop.layerfractions[:,:,i]>0, self.storTotRich[:,i]) for i in range(self.nCells)]).T
    storUpp_new=storTot_new[1,:]
    storLow_new=storTot_new[0,:]
    
    #Check again if there is no oversaturation...
    storCapUpp = pcr.pcr2numpy(self.parameters.storCapUpp, np.nan).flatten()
    oversaturated=storUpp_new>storCapUpp
    if oversaturated.any():
        msg='OVERSATURATED!'
        logger.warning(msg)
        
        satexcess[oversaturated]+=storUpp_new[oversaturated]-storCapUpp[oversaturated]
        storUpp_new[oversaturated]=storCapUpp[oversaturated]
    
    #New percLow for Groundwater Error:
    percLow=-(storUpp_numpy[nanindexUpp==False]+storLow_numpy[nanindexUpp==False]-storUpp_new[nanindexUpp==False]-storLow_new[nanindexUpp==False]-qTop[nanindexUpp==False]-ETpm-interflow[nanindexUpp==False]-satexcess[nanindexUpp==False])
    percLow=np.insert(percLow, nanindex, np.nan)
    
    #Translate the new temperature to the two layer PCR_GlobWB storage
    #SoilTemp=np.array([np.dot(self.geop.layerfractions[:,:,i], T1[:,i]) for i in range(self.nCells)]).T #Take the average over all layers in specific fractions for the temperature in both cells.
    T_avg=np.nanmean(T_avg,axis=2)
    SoilTemp=np.array([np.dot(self.geop.layerfractions[:,:,i], T_avg[:,i]) for i in range(self.nCells)]).T #Take the average over all layers in specific fractions for the temperature in both cells.
    SoilTempUpp=SoilTemp[1,:]
    SoilTempLow=SoilTemp[0,:]

    #Take the total daily energy flux.
    Rn=np.sum(Rn, axis=0)
    Sn=np.sum(Sn, axis=0)
    Ln=np.sum(Ln, axis=0)
    H=np.sum(H, axis=0)
    G=np.sum(G, axis=0)
    
    #Insert nan-values back in the right place.
    tempDeficit_6AM=np.insert(tempDeficit_6AM, nanindex, np.nan)
    tempDeficit_6PM=np.insert(tempDeficit_6PM, nanindex, np.nan)
    Rn=np.insert(Rn, nanindex, np.nan)
    Sn=np.insert(Sn, nanindex, np.nan)
    Ln=np.insert(Ln, nanindex, np.nan)
    H=np.insert(H, nanindex, np.nan)
    G=np.insert(G, nanindex, np.nan)
    ETpm=np.insert(ETpm, nanindex, np.nan)
    plantevap=np.insert(plantevap, nanindex, np.nan, axis=1)

    #Give everything the right shape.
    storUpp_new=storUpp_new.reshape(self.basin_shape)
    storLow_new=storLow_new.reshape(self.basin_shape)
    percUpp=percUpp.reshape(self.basin_shape)
    percLow=percLow.reshape(self.basin_shape)
    interflow=interflow.reshape(self.basin_shape)
    satexcess=satexcess.reshape(self.basin_shape)
    
    SoilTempUpp=SoilTempUpp.reshape(self.basin_shape)
    SoilTempLow=SoilTempLow.reshape(self.basin_shape)
    tempDeficit_6AM=tempDeficit_6AM.reshape(self.basin_shape)
    tempDeficit_6PM=tempDeficit_6PM.reshape(self.basin_shape)
    
    Rn=Rn.reshape(self.basin_shape)
    H=H.reshape(self.basin_shape)
    G=G.reshape(self.basin_shape)
    Ln=Ln.reshape(self.basin_shape)
    Sn=Sn.reshape(self.basin_shape)
    ETpm=ETpm.reshape(self.basin_shape)
    actBareSoilEvap_numpy=actBareSoilEvap_numpy.reshape(self.basin_shape)
    
    #Recompute the evaporation...
    plantevap=np.array([np.dot(self.geop.layerfractions[:,:,i]>0, plantevap[:,i]) for i in range(self.nCells)]).T
    plantevapUpp=plantevap[1,:].reshape(self.basin_shape)-actBareSoilEvap_numpy
    plantevapLow=plantevap[0,:].reshape(self.basin_shape)
    
    #Translate to Energy
    LE=ETpm*LAMBDA*RHO_W
    
    #Give everything the unit W/m^2
    timeunit1=24*3600
    Rn=Rn/timeunit1
    H=H/timeunit1
    G=G/timeunit1
    Ln=Ln/timeunit1
    LE=LE/timeunit1
    
    from scipy.stats import describe
    '''
    This part here was mainly for debugging. Could be used as future logging statements.
    '''
# =============================================================================
#     print('The New Ts:')
#     print(describe(Ts.mean(axis=0)))
#     
#     print('Evap difference:')
#     planttotal=np.sum(plantevap, axis=0)
#     print(describe(ETpm.flatten()[nanindexUpp==False]-planttotal[nanindexUpp==False], nan_policy='omit'))
#     
# =============================================================================
# =============================================================================
#     #ADDED FOR FIXING RICHARDS
#     print('Water Balance gap:')
#     planttotal=np.sum(plantevap, axis=0)
#     WB=storUpp_numpy.flatten()[nanindexUpp==False]+storLow_numpy.flatten()[nanindexUpp==False]-storUpp_new.flatten()[nanindexUpp==False]-storLow_new.flatten()[nanindexUpp==False]-qTop[nanindexUpp==False]-planttotal[nanindexUpp==False]+percLow.flatten()[nanindexUpp==False]-interflow.flatten()[nanindexUpp==False]-satexcess.flatten()[nanindexUpp==False]
#     print(describe(WB,nan_policy='omit'))
#     
#     print('Water Balance Upp:')
#     WB_Upp=storUpp_numpy.flatten()[nanindexUpp==False]-storUpp_new.flatten()[nanindexUpp==False]-qTop[nanindexUpp==False]-plantevapUpp.flatten()[nanindexUpp==False]-actBareSoilEvap_numpy.flatten()[nanindexUpp==False]+percUpp.flatten()[nanindexUpp==False]-satexcess.flatten()[nanindexUpp==False]
#     print(describe(WB_Upp,nan_policy='omit'))
#     
#     print('Water Balance Low:')
#     WB_Low=storLow_numpy.flatten()[nanindexUpp==False]-storLow_new.flatten()[nanindexUpp==False]-percUpp.flatten()[nanindexUpp==False]-plantevapLow.flatten()[nanindexUpp==False]+percLow.flatten()[nanindexUpp==False]-interflow.flatten()[nanindexUpp==False]
#     print(describe(WB_Low,nan_policy='omit'))
# =============================================================================
    
# =============================================================================
#     print('StorCapUpp: exceeded?')
#     SC_Upp=storUpp_new.flatten()[nanindexUpp==False]-storCapUpp[nanindexUpp==False]
#     print(describe(SC_Upp,nan_policy='omit'))
# =============================================================================
    
    #Check if the found percolation is physical.
    qOutUpp=qOutUpp[1:,:]
    qOutLow=qOutLow[1:,:]
    tol=1e-5
    indexUpp=(percTot[self.layerFactorRichards,:]<=qOutUpp.max(axis=0)+tol)*(qOutUpp.min(axis=0)-tol<=percTot[self.layerFactorRichards,:])
    if (indexUpp==False).any():
        msg='WB deviation in percUpp!'
        logger.warning(msg)
        
    indexLow=(qOutLow.min(axis=0)-tol<=percLow.flatten()[nanindexUpp==False]) * (percLow.flatten()[nanindexUpp==False]<=qOutLow.max(axis=0)+tol)
    if (indexLow==False).any():
        msg='WB deviation in percLow!'
        logger.warning(msg)
    
    msg='PercUpp Correct:{}; PercLow Correct:{}'.format(np.sum(indexUpp), np.sum(indexLow))
    logger.info(msg)
    
    percLow=-percLow
    percUpp=-percUpp
                      
    #%% CONVERSION TO PCRASTER
    
    #Update the new values:
    self.storUpp=pcr.numpy2pcr(pcr.Scalar, np.asarray(storUpp_new.tolist()), np.nan) #To list conversion is needed since array is masked or something? Has to be fixed in next version!
    self.storLow=pcr.numpy2pcr(pcr.Scalar, np.asarray(storLow_new.tolist()), np.nan)
    self.percUpp=pcr.numpy2pcr(pcr.Scalar, np.asarray(percUpp.tolist()), np.nan)
    self.percLow=pcr.numpy2pcr(pcr.Scalar, np.asarray(percLow.tolist()), np.nan)

    self.soilTempUpp=pcr.numpy2pcr(pcr.Scalar, np.asarray(SoilTempUpp.tolist()), np.nan)
    self.soilTempLow=pcr.numpy2pcr(pcr.Scalar, np.asarray(SoilTempLow.tolist()), np.nan)
    self.tempDeficit_6AM=pcr.numpy2pcr(pcr.Scalar, np.asarray(tempDeficit_6AM.tolist()), np.nan)
    self.tempDeficit_6PM=pcr.numpy2pcr(pcr.Scalar, np.asarray(tempDeficit_6PM.tolist()), np.nan)
    
    self.longWaveRad=pcr.numpy2pcr(pcr.Scalar, np.asarray(Ln.tolist()), np.nan)
    self.netSW=pcr.numpy2pcr(pcr.Scalar, np.asarray(Sn.tolist()), np.nan)
    self.netRad=pcr.numpy2pcr(pcr.Scalar, np.asarray(Rn.tolist()), np.nan)
    self.latentHF=pcr.numpy2pcr(pcr.Scalar, np.asarray(LE.tolist()), np.nan)
    self.sensibleHF=pcr.numpy2pcr(pcr.Scalar, np.asarray(H.tolist()), np.nan)
    self.groundHF=pcr.numpy2pcr(pcr.Scalar, np.asarray(G.tolist()), np.nan)
    self.soiltemperature=np.expand_dims(T1, axis=2)
    self.actTranspiUpp=pcr.numpy2pcr(pcr.Scalar, np.asarray(plantevapUpp.tolist()), np.nan)
    self.actTranspiLow=pcr.numpy2pcr(pcr.Scalar, np.asarray(plantevapLow.tolist()), np.nan)
    self.actBareSoilEvap=pcr.numpy2pcr(pcr.Scalar, np.asarray(actBareSoilEvap_numpy.tolist()), np.nan)
    
    self.interflow=pcr.numpy2pcr(pcr.Scalar, np.asarray(interflow.tolist()), np.nan)
    self.satExcess=pcr.numpy2pcr(pcr.Scalar, np.asarray(satexcess.tolist()), np.nan)
     
    #Set everything to zero what has not yet been included in the model.
    self.capRiseUpp=pcr.min(0., self.capRiseUpp)
    
    #Keep positive and negative fluxes seperate:
    self.capRiseLow=pcr.min(0., self.percLow)*-1.
    self.percLow=pcr.max(0., self.percLow)
    
    msg='Succesfull Run!'
    logger.info(msg)    
                
    return self
    
#ADDED FOR MULTIPROCESSING: START
def solve(cell_args):
    '''
    Works only for 2 layers system
    '''
    psi2, t_cell, p_cell, qTop_cell, qBot_cell, psiTop_cell, psiBot_cell, z_cell, T0_cell, n_cell = cell_args
    return odeint(RichardsModel_dz2, psi2.flatten(), t_cell, args=(n_cell, p_cell, qTop_cell, qBot_cell, psiTop_cell, psiBot_cell, z_cell, T0_cell), mxstep=10000)
#ADDED FOR MULTIPROCESSING: STOP          

def Richards_headbased_solver(self,n1,theta_top_new,p_se_1,qTop,T0, nanindexUpp):
    psi0=inv_thetaFun(theta_top_new, p_se_1) #[m]; compute matrix potential
    
    #Check flux beforehand
    q0 =fluxModel2(psi0,n1,p_se_1,qTop[nanindexUpp==False],self.bc.qBot,self.bc.psiTop[nanindexUpp==False],self.bc.psiBot[nanindexUpp==False], self.geop.z[:,nanindexUpp==False], T0); #[m/day]; Compute the new fluxes.
        
    if self.numberOfCoresRichards>1:
    #Multicorerprocessing!
    #Send everything to self.
        #global psi0_mp, t_mp, p_mp, qTop_mp,qBot_mp, psiTop_mp, psiBot_mp,z_mp,T0_mp, n2 #Global variables to use for multiprocessing.
        p_m = p_se_1
        z_m = self.geop.z[:, nanindexUpp==False]
        qTop_m = qTop[nanindexUpp==False]
        qBot_m = self.bc.qBot[nanindexUpp==False]
        psiTop_m = self.bc.psiTop[nanindexUpp==False]
        psiBot_m = self.bc.psiBot[nanindexUpp==False]

        cell_args = [ 
            (psi0[:, i], self.time_settings.t, p_m.slice_soil_chars(np.s_[:, [i]]), qTop_m[i], qBot_m[i], psiTop_m[i], psiBot_m[i], z_m[:, [i]], T0[:, [i]], (n1[0], 1))
            for i in range(n1[1])
        ]

        # psi1 = list(map(solve, cell_args))
        # with mp.Pool(self.numberOfCoresRichards) as pool:
        psi1 = list(map(solve, cell_args))
            #psi1 = pool.map(solve, cell_args)

        psi1=np.asarray(psi1)
        psi=psi1[:,1,:].T #Give the output the correct shape.
    
    else:
        #In case only one core is provided, run the model normally.
        psi0=psi0.flatten(order='F')
        psi1=odeint(RichardsModel_dz2,psi0,self.time_settings.t,args=(n1, p_se_1, qTop[nanindexUpp==False],self.bc.qBot,self.bc.psiTop[nanindexUpp==False],self.bc.psiBot[nanindexUpp==False],self.geop.z[:,nanindexUpp==False], T0),ml=1,mu=1, mxstep=10000); #,ml=1,mu=1
        psi=psi1[-1,:].reshape(n1,order='F')
        
    theta=thetaFun(psi, p_se_1) #[-]; Compute new soil moisture content.
    
    #Compute the new fluxes
    q =fluxModel2(psi,n1,p_se_1,qTop[nanindexUpp==False],self.bc.qBot,self.bc.psiTop[nanindexUpp==False],self.bc.psiBot[nanindexUpp==False], self.geop.z[:,nanindexUpp==False], T0); #[m/day]; Compute the new fluxes. 

    return theta, q0, q

def RichardsModel_dz2(psi,t,n,p,qTop,qBot,psiTop,psiBot, z, T):
 
    psi = psi.reshape(n,order='F')
    zMid = np.hstack(z[:-1, :] + (z[1::,:]-z[:-1,:])/2).reshape(n) #Compute midpoint of each cell
    dz = np.abs(np.hstack([zMid[0,:]-z[0,:], (zMid[1::,:]-zMid[:-1,:]).flatten(), z[-1,:]-zMid[-1,:]])).reshape((n[0]+1,n[1])) #Compute distance between midpoint (location of fluxes)
    
    Se = np.where(psi>=0.,1.,(1+abs(psi*p.alpha)**p.n)**(-p.m))
    # Basic properties:
    C=CFun(psi,p,Se)

    # initialize vectors:
    q=np.zeros((n[0]+1, n[1]))

    # Upper boundary
    if np.isnan(qTop).any():
        flooded=np.isnan(qTop)
        KTop=KFun1(np.zeros(np.sum(flooded))+psiTop[flooded],p.slice_soil_chars(np.s_[n[0]-1, flooded]), T[n[0]-1, flooded])
        q[n[0],flooded]=-KTop*((psiTop[flooded]-psi[n[0]-1,flooded])/(dz[-1,flooded]*2)+1)
        q[n[0],np.isfinite(qTop)]=qTop[np.isfinite(qTop)]
    else:
        q[n[0],:]=qTop

    # Internal nodes
    i=np.arange(0,n[0]-1)
    Knodes=KFun1(psi,p,T,Se)
    Kmid=(Knodes[i+1,:]+Knodes[i,:])/2.0
    j=np.arange(1,n[0])
    
    q[j]=-Kmid*((psi[i+1,:]-psi[i,:])/dz[j,:]+1.0)

    # Lower boundary
    if np.array([qBot==None]).all():
        #if psiBot is None:
        if np.array([psiBot==None]).all():
            # Free drainage
            q[0,:]=-Knodes[0,:] #reusing the above since it's the same
        else:
            # Type 1 boundary
            KBot=KFun1(np.zeros(1)+psiBot,p.slice_soil_chars(0), T[0])
            q[0,:]=-KBot*((psi[0]-psiBot)/(dz[0,:]*2)+1.0)
    else:
        # Type 2 boundary
        q[0,]=qBot

    # Continuity
    i=np.arange(0,n[0])
    
    #ADDED FOR PERCOLATION
    dz1=z[1:,:]-z[:-1,:] #For psi the thickness of entire layer is needed!
    dpsidt=((-(q[i+1,:]-q[i,:])/dz1[i,:])/C).flatten(order='F').astype(float)
    
    return dpsidt

def heatFun3(T, t, q, z, Cw, Cs, thetaW, thetaS, l_sat, l_dry, n, dt):
    T = T.reshape(n,order='F')
    l=ThermalConduct(thetaW[1:-1,:], thetaS[1:-1,:], l_sat[1:-1,:], l_dry[1:-1,:], T[1:-1,:])
    l*=dt*3600
    heat_cap=heatcapacity1(thetaW[1:-1,:], thetaS[1:-1,:], T[1:-1,:])

    zMid = np.hstack(z[:-1, :] + (z[1::,:]-z[:-1,:])/2).reshape(n) #Compute midpoint of each cell
    #Compute distance between midpoint (location of fluxes)
    dz = np.abs(np.hstack([zMid[0,:]-z[0,:], 
                           (zMid[1::,:]-zMid[:-1,:]).flatten(), 
                           z[-1,:]-zMid[-1,:]])).reshape((n[0]+1,n[1])) 
    
    Ew = (T)*Cw*thetaW
    Es = (T)*Cs*thetaS
    E = Ew + Es
    i=np.arange(1,n[0]-1)
    
    deltaT = T[i+1,:]-2*T[i,:]+T[i-1,:]
    deltaE = 0.5*(Ew[i-1,:]-Ew[i,:])/dz[i-1,:] + 0.5*(Ew[i,:]-Ew[i+1,:])/dz[i,:]
    
    conduc = deltaT/(dz[i-1,:]*dz[i,:]) *l/heat_cap #Conduction
    convec = deltaE * -q[i,:]/heat_cap #Convection
    dTdt = np.vstack([(conduc-convec)[0:1], conduc-convec, np.zeros(n[1])])
    return dTdt.flatten(order='F')

def fluxModel2(psi,n,p,qTop,qBot,psiTop,psiBot, z, T):
    psi = psi.reshape(n)
    
    zMid = np.hstack(z[:-1, :] + (z[1::,:]-z[:-1,:])/2).reshape(n) #Midpoint of each layer
    dz = np.abs(np.hstack([zMid[0,:]-z[0,:], (zMid[1::,:]-zMid[:-1,:]).flatten(), z[-1,:]-zMid[-1,:]])).reshape((n[0]+1,n[1])) #Distance between midpoints.
    
    # initialize vectors:
    q=np.zeros((n[0]+1, n[1]))

    # Upper boundary
    if np.isnan(qTop).any():
        flooded=np.isnan(qTop)
        KTop=KFun1(np.zeros(np.sum(flooded))+psiTop[flooded],p.slice_soil_chars(np.s_[n[0]-1, flooded]), T[n[0]-1, flooded])
        q[n[0],flooded]=-KTop*((psiTop[flooded]-psi[n[0]-1,flooded])/(dz[-1,flooded]*2)+1)
        q[n[0],np.isfinite(qTop)]=qTop[np.isfinite(qTop)]
    else:
        q[n[0],:]=qTop

    # Lower boundary
    if np.array([qBot==None]).all():
        if np.array([psiBot==None]).all():
            # Free drainage
            KBot=KFun1(np.zeros(n[1])+psi[0,:],p.slice_soil_chars(0), T[0])
            q[0,:]=-KBot
        else:
            # Type 1 boundary
            KBot=KFun1(np.zeros(1)+psiBot,p.slice_soil_chars(0), T[0])
            q[0,:]=-KBot*((psi[0]-psiBot)/(dz[0,:]*2)+1.0)
    else:
        # Type 2 boundary
        q[0,]=qBot
        
    # Internal nodes
    i=np.arange(0,n[0]-1)
    Knodes=KFun1(psi,p,T)
    Kmid=(Knodes[i+1,:]+Knodes[i,:])/2.0
    j=np.arange(1,n[0])
    q[j]=-Kmid*((psi[i+1,:]-psi[i,:])/dz[j,:]+1.0)
    return q

#CHANGED FOR FIXING RICHARDS
def thetaFun(psi,pars):
    '''
    Formula 3 from Van Genuchten 1980.
    Returns theta
    '''
    # if psi is under 0.
    Se_low_psi = (1+abs(psi*pars.alpha)**pars.n)**(-pars.m)
    # if psi is above 0.
    const_hi_psi=CFun(psi, pars)*psi #To include oversaturation.

    #theta as array
    theta = np.where(psi>=0.,
             pars.thetaR+(pars.thetaS-pars.thetaR)*1.+const_hi_psi, #To include oversaturation.
             pars.thetaR+(pars.thetaS-pars.thetaR)*Se_low_psi+0.)
    return theta

def inv_thetaFun(theta,pars):
    '''
    Comput psi from theta. Inverse thetaFun
    '''
    theta=np.maximum(theta, pars.thetaR + 1e-8) #To make sure it does not become imaginary
    Se=(theta-pars.thetaR)/(pars.thetaS-pars.thetaR)

    psi = np.where(Se>=1,0,-1*((Se**(-1/pars.m)-1)**(1/pars.n)/pars.alpha))
    return psi
    
def CFun(psi,pars,Se=None):
    '''
    How much psi change as theta changes. Van Genuchten.
    '''
    if Se is None:
        Se = np.where(psi>=0.,1.,(1+abs(psi*pars.alpha)**pars.n)**(-pars.m))
    dSedh=pars.alpha*pars.m/(1-pars.m)*Se**(1/pars.m)*(1-Se**(1/pars.m))**pars.m
    return Se*pars.Ss+(pars.thetaS-pars.thetaR)*dSedh

def KFun1(psi,pars,T,Se=None):
    '''
    Unsaturated Hydraulic Conductivity.
    '''
    if Se is None:
        Se = np.where(psi>=0.,1.,(1+abs(psi*pars.alpha)**pars.n)**(-pars.m))
    Ks_temp = np.where(T<=273.15,0.,pars.Ks)
    if not Ks_temp.any():
        return Ks_temp #No flow if it freezes!
    return Ks_temp*Se**pars.neta*(1-(1-Se**(1/pars.m))**pars.m)**2

def heatcapacity1(theta,thetaS, T):
    # for if frozen — if not using mod. constants
    ci=2027 #[J/kg/K]Specifici heat ice; source: https://www.engineeringtoolbox.com/ice-thermal-properties-d_576.html
    rho_i=927#[kg/m^2] density ice

    hc1=np.where(T<=273.15,ci*rho_i*theta+CP*RHO_A*(thetaS-theta)+CS*RHO_S*(1-thetaS),CW*RHO_W*theta+CP*RHO_A*(thetaS-theta)+CS*RHO_S*(1-thetaS)) 
    return hc1

def ThermalConduct(theta_top, thetaS, l_sat, l_dry, T):
    '''
    Based on Jules model, simple linear.
    '''
    l_ice=2.25 #[W/m/K] #Include freezing!
    Ks=np.where(T<=273.15,(l_ice-l_dry)*(theta_top/thetaS)+l_dry,(l_sat-l_dry)*(theta_top/thetaS)+l_dry)
    return Ks

#EB FUNCTIONS
def Gflux(Ts, T_soil, timeunit, dz, Ks):
    '''
    Compute Ground Heat flux.
    '''
    G=Ks*(Ts-T_soil)/dz*timeunit
    return G

def longWave_out2(Ts, Tair, RH, cloudfraction, timeunit):
    '''
    Physical Hydrology, Dingman; p. 261.
    '''
    
    e_s=0.6108*np.exp(17.27*(Tair-273.15)/(237.3+(Tair-273.15))) 
    e_a=RH*e_s
    epsilon_a=(1-0.84*cloudfraction)*(0.83-0.18*np.exp(-1.54*e_a))+0.84*cloudfraction #Emissivity air.
    
    epsilon_s=0.975 #Emissivity soil; https://www.engineeringtoolbox.com/radiation-heat-emissivity-d_432.html
    
    Ln=epsilon_s*epsilon_a*SIGMA*Tair**4-epsilon_s*SIGMA*Ts**4
    Ln=Ln*timeunit
    
    return -Ln

def computeH(Tair, Ts, ra, timeunit):
    H=-RHO_A*CP*(Tair-Ts)/(ra)*timeunit
    return H

def ComputeRH(vaporPressure,Tair):
    '''
    Teten's equation.
    '''
    e_s=0.6108*np.exp(17.27*(Tair-273.15)/(237.3+(Tair-273.15)))
    return vaporPressure/e_s

def ComputeFluxes2(Ts, T_air, T_soil, RH, cloudfraction, Sin, ra, dt, dz, theta, thetaS, l_sat, l_dry, LE):
    '''
    Returns Energy Fluxes in Energy Balance.
    '''
    timeunit=dt*3600 #[s]
    Lout = longWave_out2(Ts, T_air, RH, cloudfraction, timeunit)

    H = computeH(T_air, Ts, ra, timeunit)
    Ks = ThermalConduct(theta[-1], thetaS[-1], l_sat[-1], l_dry[-1], T_soil)
    G = Gflux(Ts, T_soil, timeunit, dz, Ks)
    Rn = Sin - Lout
    #LE=LE*dt/24 #Give it the right unit
    
    return Rn, H, LE, G, Sin, Lout

def radiation_f2(Ts, T_air, T_soil, RH, cloudfraction, Sin, ra, dt, dz, theta, thetaS, l_sat, l_dry, LE):
    '''
    Energy Balance (for Newton-Raphson)
    '''
    
    Rn, H, LE, G, Sin, _ = ComputeFluxes2(Ts, T_air, T_soil, RH, cloudfraction, Sin, ra, dt, dz, theta, thetaS, l_sat, l_dry, LE)
    
    return Rn-H-G-RHO_W*LAMBDA*LE

def radiation_deriv2(Ts, T_air, T_soil, RH, cloudfraction, Sin, ra, dt, dz, theta, thetaS, l_sat, l_dry, LE):
    '''
    Simple erivative Energy Balance (for Newton-Raphson)
    '''
    f = radiation_f2(Ts-NEWTON_DT, T_air, T_soil, RH, cloudfraction, Sin, ra, dt, dz, theta, thetaS, l_sat, l_dry, LE)
    fdT = radiation_f2(Ts+NEWTON_DT, T_air, T_soil, RH, cloudfraction, Sin, ra, dt, dz, theta, thetaS, l_sat, l_dry, LE)

    return (fdT-f)/(2*NEWTON_DT)
