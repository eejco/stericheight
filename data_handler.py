import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs

from tqdm import tqdm
from itertools import compress
from gsw import density

# load pre-built data classes
from .utils import Utils as utls

# all data can be accessed at
# https://drive.google.com/drive/folders/1vnZtue8enMPdxsyXcBxdoVPEc1BGGF6W?usp=sharing

data_folder = '../data/'
# GRACE DATA
# source: http://www2.csr.utexas.edu/grace/RL06_mascons.html
FNAME_DATA_CSR = data_folder + 'GRACE/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc'
FNAME_MASK_CSR = data_folder + 'GRACE/CSR_GRACE_GRACE-FO_RL06_Mascons_v02_OceanMask.nc'
FNAME_DATA_JPL = data_folder + 'GRACE/data/TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06_V2/GRCTellus.JPL.200204_202205.GLO.RL06M.MSCNv02CRI.nc'
FNAME_MASK_JPL = data_folder + 'GRACE/LAND_MASK.CRI.nc'
FNAME_DATA_GAD = data_folder + 'GRACE/CSR_GRACE_GRACE-FO_RL06_Mascons_GAD-component_v02.nc'
FNAME_MASK_GAD = data_folder + 'GRACE/CSR_GRACE_GRACE-FO_RL06_Mascons_v02_OceanMask.nc'

# INDICES
FNAME_SAM = data_folder + 'SAM/SAM.txt'
FNAME_AAO = data_folder + 'SAM/AO.txt'
FNAME_IPO = data_folder + 'IPO/ipo.nc'

# DOTA DATA
# source: O. Dragomir et. al. 2021
FNAME_EGM = data_folder + 'DOT/dot_all_30bmedian_egm2008_sig3.nc' #'DOT/dot_all_30bmedian_egm08.nc'
FNAME_GOCO = data_folder + 'DOT/dot_all_30bmedian_goco05c_sig3.nc'
FNAME_EIG = data_folder + 'DOT/dot_all_30bmedian_eigen6s4v2_sig3.nc'

# SLA DATA source: aviso
FNAME_AVISO = data_folder + 'AVISO/dt_antarctic_multimission_sea_level_uv_20130401_20190731.nc'
FNAME_SLA_1 = data_folder + 'sla_southern_ocean_1_deg-nc_2025-02-11_2234/sla_southern_ocean_1_deg.nc'
FNAME_SLA_025 = data_folder + 'sla_southern_ocean_1_deg-nc_2025-02-11_2234/sla_southern_ocean_025_deg.nc'

# ERA5 DATA
# source: https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-single-levels-monthly-means?tab=form
FNAME_ERA = data_folder + 'ERA5/adaptor.mars.internal-1638887045.5747485-31674-12-a0391d02-7a74-4339-bb51-ea9d5feee59a.nc'
FNAME_ERA_GLOBAL = data_folder + 'ERA5/adaptor.mars.internal-1646140903.8330684-30797-17-d0d3e080-97c3-4464-a8b7-ae01799cbcdd.nc'

# MEOP
ROOT = '../data/MEOP_2024/media/disk2/roquet/MEOP_public/MEOP-CTD_2024-03-08/'
FNAME_PROFILES = ROOT + 'list_profiles.csv'
FNAME_TAGS = ROOT + 'list_tags.csv'
FNAME_DEPLOYMENTS = ROOT + 'list_deployments.csv'
FNAME_SPIRA = '../data/qc_profile_ds_2dbar.nc'
MAXZ = 300


# BATHYMETRY DATA
FNAME_GEBCO = data_folder + 'GEBCO/gebco_2021_sub_ice_n-50.0_s-90.0_w-180.0_e180.0.nc'

# PROCESSED DATA
PROCESSED_FOLDER =  data_folder

# Area of analysis
LAT_MIN = -81.75 #from dota
LAT_MAX = -50.25 #-50.25 #from dota

# Other constants
RHO = 1028 #kgm-3
G = 9.81 #ms-2


class GEBCO():
    def __init__(self,coarsen_factor=40):
        ds = xr.open_dataset(FNAME_GEBCO)
        ds = ds.rename({'lat':'latitude','lon':'longitude'})
        ds = ds.coarsen(latitude=coarsen_factor,longitude=coarsen_factor).mean()

        self.ds = ds

class Index():
    def __init__(self, type='SAM', start=None, end=None):
        """
        type = 'SAM' or 'AAO'
        """
        def open_txt(fname):
            data = np.genfromtxt(fname,skip_header=1,skip_footer=1,usecols=(1,2,3,4,5,6,7,8,9,10,11,12))
            years = np.repeat(np.genfromtxt(fname,skip_header=1,skip_footer=1,usecols=(0),dtype='int'),12)
            months = np.tile(np.arange(1,13),len(data))
            time = [pd.Timestamp(y,m,1) for y,m in zip (years,months)]
            data = data.reshape(np.size(data))
            return xr.DataArray(data,coords={'time': time})
        
        if type=='SAM':
            da = open_txt(FNAME_SAM)
        elif type=='AAO':
            da = open_txt(FNAME_AAO)
        elif type=='IPO':
            da = xr.open_dataarray(FNAME_IPO)
        else:
            print('Invalid index type')
            return None
        
        start = start or da.time[0]
        end = end or da.time[-1]

        self.da = da.sel(time=slice(start,end))

class DOT():
    # 
    def __init__(self, ver='goco',start=None,end=None):
        """ 
        ver = 'egm', 'goco' or 'eigen'
        """
        ds = self.__load(ver)
        
        # convert to cm
        dot_cm = ds.dot * 100
        
        # reorganise dims
        dot_cm = dot_cm.transpose("time","latitude","longitude")

        # assign to dataset with info
        ds['dot'] = dot_cm.assign_attrs({'description':'dynamic ocean topography (original)','units':'cm'})
        
        if (start is not None) and (end is not None):
            print('cropping DOT to {0} to {1}'.format(start,end))
            ds = ds.sel(time = slice(start,end))
            
        # mean over whole dataset timespan to compare with oanas
        mdt = ds.dot.mean('time',skipna=True)
        ds['mdt'] = mdt.assign_attrs({'description':'mean dynamic topography','units':'cm'})
        
        # anomalies wrt grid square mean
        dota = ds.dot - ds.mdt
        ds['dota'] = dota.assign_attrs({'description': 'dot anomaly wrt time mean per grid square', 'units': 'cm'})
        
        # add trends
        ds = ds.assign(dot_trend=utls.get_fit(ds.dot, 'time', 1))
        ds = ds.assign(dota_trend=utls.get_fit(ds.dota, 'time', 1))
        
        # store
        self.ds = ds
        
    def __load(self,ver): 
        # load data into xarrays
        if ver == "goco":
            data = xr.open_dataset(FNAME_GOCO)
        elif ver =="egm":
            data = xr.open_dataset(FNAME_EGM)
        elif ver == "eig" or ver == "eigen":
            data = xr.open_dataset(FNAME_EIG)
        else:
            print("Data must be one of 'grace', 'egm' or 'eigen'")
        return data
    
    def plot_dota_section(self,time,lat):
        #plot at one lat as well to check anomal is being calculated correctly
        fig, ax = plt.subplots(2,1,figsize=(16,6))
        
        self.ds.dot.interp(time=time).interp(latitude=lat).plot(ax=ax[0],label='DOT at {}'.format(time))
        self.ds.ref.interp(latitude=lat).plot(ax=ax[0],label='MDT (Jan-04 to Dec-09)')
        self.ds.dota.interp(time=time).interp(latitude=lat).plot(ax=ax[1],label='DOTA at {}'.format(time))

        ax[0].legend()
        ax[0].grid()
        ax[1].legend()
        ax[1].grid()
        return fig
        
class SLA():
    # deg = 1 or 0.25
    def __init__(self,deg):
        if deg == 1:
            fname = FNAME_SLA_1
        elif deg == 0.25:
            fname = FNAME_SLA_025
        else:
            ValueError('bad resolution')
            exit

        
        da = xr.open_dataarray(fname)

        # flip y axs as it's descending
        da = da.sortby('latitude')

        self.da_initial = da

        # timestamp is set to last day of month. set to the first for consistency
        da = da.resample(time='1MS').mean()

        # convert to cm
        da = da * 100
        da.attrs = {'units':'cm'}
        
        # store
        self.da = da
    
class AVISO():
    def __init__(self):
        
        ds = xr.open_dataset(FNAME_AVISO)
        
        # assign coordinates
        ds=ds.assign_coords({'latitude':ds.latitude,'longitude':ds.longitude})
        
        # remove errors
        ds = ds.where(ds.sla<100,drop=True).where(ds.sla>-100,drop=True)
        
        # make monthly
        ds=ds.resample(time='1MS').mean()
        
        # convert to cm
        ds['sla'] = ds.sla * 100
        
        # add trend
        ds = ds.assign(trend=utls.get_fit(ds.sla, 'time', 1))
        
        # store
        self.ds = ds
         
class GRACE():
    def __init__(self,from_file=True,source='CSR',store_raw=False):
        
        if source=='CSR':
            fname = FNAME_DATA_CSR
            fname_mask = FNAME_MASK_CSR
            fname_saved = PROCESSED_FOLDER + 'GRACE_CSR.nc'
        elif source=='JPL':
            fname = FNAME_DATA_JPL
            fname_mask = FNAME_MASK_JPL
            fname_saved = 'GRACE_JPL.nc'
        elif source=='GAD':
            fname= FNAME_DATA_GAD
            fname_mask = FNAME_MASK_CSR
            fname_saved = 'GRACE_GAD.nc'
            
        if from_file:
            self.ds = xr.open_dataset(fname_saved)
        else:
     
            # load data into xarrays
            ds = xr.open_dataset(fname)
            ds_landmask = xr.open_dataset(fname_mask)

            # store
            if store_raw:
                self.ds_raw = ds
                self.landmask = ds_landmask

            # apply land mask
            ds = ds.where(1-ds_landmask.land_mask, drop=True) if source=='JPL' else ds.where(ds_landmask.LO_val, drop=True)

            # smooth before trimming
            ds['lwe_thickness_smoothed'] = ds.lwe_thickness.rolling(lat=19,lon=46).mean()

            if store_raw:
            # store global ds
                self.ds_global = ds

            # trim to area of analysis
            # do time later as we need to decode julian time
            ds = ds.sel(lat=slice(LAT_MIN,LAT_MAX))

            # all lat/lon vaues are 0-360
            ds = utls.lon_360_to_180(ds,'lon').rename({'lat': 'latitude'})

            # we also want to change the time units to datetimes so we can work more easily with them in xarray
            # (ONLY IF USING CSR)
            ds['time'] = ds.time.assign_attrs({"units": "days since 2002-01-01"})
            ds = xr.decode_cf(ds)
        
            # store whole timeseries
            self.ds_all = ds

            # we want to compare against monthly averages, and since grace is technically daily, resample
            # as the others are monthly averages, get the same for grace
            # MS means it is resampled to the first day of each month. so is exactly in line with other 2
            ds = ds.resample(time='1MS').mean()

            # before trimming time, interpolate in time
            ds['lwe_thickness'] = ds.lwe_thickness.interpolate_na('time',limit=2)

            ds.to_netcdf(fname_saved)

            self.ds = ds

    def plot_times(self):
        # plot all eha over time to get a better idea of how gappy data is
        # seems it would be a bad idea to interp esp. over 2017 since variation is so large. uncertainty would be big
        mds = self.ds.mean(dim='latitude').mean(dim='longitude')
        fig, ax = plt.subplots(figsize=(16,4))
        ax.plot(mds.time,mds.lwe_thickness,'x',label='unsmoothed')
        ax.plot(mds.time,mds.lwe_thickness_smoothed,'x',label='smoothed')
        ax.legend()
        ax.grid()
        
    def plot_mean(self, gbl=False):
        # plot all eha over time to get a better idea of how gappy data is
        ds = self.ds_all if gbl else self.ds
        mds = ds.mean(['latitude','longitude'])
        fig, ax = plt.subplots(figsize=(16,4))
        ax.plot(mds.time,mds.lwe_thickness,label='unsmoothed')
        ax.plot(mds.time,mds.lwe_thickness_smoothed,label='smoothed')
        ax.legend()
        ax.grid()
        
class ERA5():
    def __init__(self):#,start,end):
        # load in data
        ds = xr.open_dataset(FNAME_ERA_GLOBAL)
        
        # rename msl to mslp as this is confusing
        ds = ds.rename({'msl':'mslp'})
        
        # flip along latitude so it increasing
        ds = ds.sortby('latitude')
        
        # store whole timeseries
        self.ds_all = ds
        
        # crop to time of analysis
        #ds = ds.sel(time=slice(start,end))
        
        # average over the global ocean
        mslp = ds.mslp.mean(('latitude','longitude'))
        ds['mslp'] = mslp.assign_attrs({'description':'global average pressure','units':'Pa'})
        
        msl = 100 * ds.mslp * (1 / (RHO * G))
        ds['msl'] = msl.assign_attrs({'description': 'global sea level due to atmospheric pressure','units':'cm'})
        
        # reference
        ref = ds.mslp.mean()
        ds['reference']  = ref.assign_attrs({'description': 'mean global sea level pressure','units':'Pa'})
        
        # anomalies
        mslpa = ds.mslp - ds.reference
        ds['mslpa'] = mslpa.assign_attrs({'description': 'mean global sea level pressure anomaly wrt time mean','units':'Pa'})

        # convert to sea level equivalent and turn into cm
        msla = 100 * ds.mslpa * (1 / (RHO * G))
        ds['msla'] = msla.assign_attrs({'description': 'mean global sea level anomaly due to atmospheric pressure','units':'cm'})
        
        # change longitude coords to -180 to 180
        ds = utls.lon_360_to_180(ds,'longitude')
        
        # add trend
        ds = ds.assign(msla_trend=utls.get_fit(ds.msla, 'time', 1))
               
        # store ds
        self.ds = ds

class MEOP():

    def __init__(self,extent):

        self.extent = extent

        #expand extent to capture more profiles
        expand_lon = 5
        expand_lat = 5
        self.expanded_extent = [extent[0]-expand_lon,
                                extent[1]+expand_lon,
                                extent[2]-expand_lat,
                                extent[3]+expand_lat]

        # read deployments and trim to area we care about
        self.deployments = pd.read_csv(FNAME_DEPLOYMENTS)
        #deployments = deployments[deployments.LATITUDE < -30]

        # read profiles and trim to latitudes we care about
        profiles_ = pd.read_csv(FNAME_PROFILES)
        profiles_ = profiles_[self.is_in(profiles_,self.expanded_extent)]
        profiles_ = profiles_[(~np.isnan(profiles_.N_TEMP))&(~np.isnan(profiles_.N_PSAL))].reset_index(drop=True)

        self.profile_codes=profiles_.SMRU_PLATFORM_CODE.unique()

    def is_in(self,profile,extent):
        return ((profile.LATITUDE <= extent[3]) & 
                (profile.LATITUDE >= extent[2]) &
                (profile.LONGITUDE <= extent[1]) &
                (profile.LONGITUDE >= extent[0])
        )
    
    def load_profiles_for_spira(self,pressure_axis=np.arange(0,1002,2),gph=False):
        def calc_gpha(t,s,p,maxz=300):
            #try:
            crop = lambda da: da[p<maxz]
            rho = density.rho(crop(s),crop(t),crop(p))
            rho_ref = density.rho(35,0,crop(p))

            vs = (1/rho - 1/rho_ref)/9.82
            pres_pa = crop(p) * 10000

            #vs = vs.assign_coords({'PRES_PA':pres_pa})
            return np.trapezoid(vs,pres_pa) #vs.integrate('PRES_PA').item()
            # except:
            #     return np.nan
         # define methods to retrieve info one each profile
        deployment = lambda platform: str.split(platform,'-')[0]
        country = lambda platform: str(self.deployments[self.deployments.DEPLOYMENT_CODE == deployment(platform)].COUNTRY.item())
        folder = lambda platform: ROOT + country(platform) + '/DATA/'
        filename = lambda platform: platform + '_all_prof.nc'

        # gather profiles in desired area, discard others
        coords = {
            'pres': {'dims':'pres','data':pressure_axis},
            'time': {'dims':'time','data':[]},
            'lat': {'dims':'time','data':[]},
            'lon': {'dims':'time','data':[]}
        }
        data_vars = {
            'profile_code': {'dims':'time','data':[]},
            'temp': {'dims':['time','pres'],'data':[]},
            'psal': {'dims':['time','pres'],'data':[]},
            'dsource': {'dims':'time','data':[]}
        }
        if gph:
            data_vars.update({
            'gph': {'dims':['time'],'data':[]}
            })
        
        for pc in tqdm(self.profile_codes):
            if pc == 'wd15-970BAT-18':
                print('skipping dodgy profile wd15-970BAT-18')
            elif pc == 'ct128-700BAT-12':
                print('skipping dodgy profile ct128-700BAT-12')
            else:
                fname = folder(pc)+filename(pc)
                self.store_fname = fname
                ds = xr.open_dataset(fname)

                in_area = self.is_in(ds,self.extent)

                if any(in_area):
                    for n in ds.N_PROF.where(in_area,drop=True):
                        ds_ = ds.sel(N_PROF=int(n))
                        t = ds_.TEMP_ADJUSTED
                        s = ds_.PSAL_ADJUSTED
                        p = ds_.PRES_ADJUSTED

                        #filter for quality
                        qc_test = lambda qc: qc.astype(str).astype(int) == 1
                        qc_filter = qc_test(ds_.TEMP_QC) & qc_test(ds_.PSAL_QC) & qc_test(ds_.PRES_QC)

                        if np.any(qc_filter):
                            #filter for quality
                            p = p.where(qc_filter,drop=True)
                            t = t.where(qc_filter,drop=True)
                            s = s.where(qc_filter,drop=True)

                            self.sample=t
                            self.sample_ds = ds_
                            #interpolate
                            t = np.interp(pressure_axis,p,t,left=np.nan, right=np.nan)
                            s = np.interp(pressure_axis,p,s,left=np.nan, right=np.nan)

                            if not (np.all(np.isnan(t)) or np.all(np.isnan(s))):
                                
                                coords['time']['data'].append(np.datetime64(ds_.JULD.item().strftime('%Y-%m-%dT%H:%M:%S')))
                                data_vars['profile_code']['data'].append(pc)
                                coords['lat']['data'].append(ds_.LATITUDE.item())
                                coords['lon']['data'].append(ds_.LONGITUDE.item())
                                data_vars['dsource']['data'].append('MEOP-')
                                data_vars['temp']['data'].append(t)
                                data_vars['psal']['data'].append(s)

                                if gph:
                                    data_vars['gph']['data'].append(calc_gpha(t,s,pressure_axis))

        self.ds = xr.Dataset.from_dict({
            'dims':['time','pres'],
            'coords':coords,
            'data_vars':data_vars})


    def load_profiles(self, profile_code=None, pressure_axis=None, depth_average=False, to_ds=False):
        def calc_gpha(t,s,p,maxz):
            try:
                crop = lambda da: da.where(p<maxz,drop=True)
                rho = density.rho(crop(s),crop(t),crop(p))
                rho_ref = density.rho(35,0,crop(p))

                vs = (1/rho - 1/rho_ref)/9.82
                pres_pa = crop(p) * 10000

                vs = vs.assign_coords({'PRES_PA':pres_pa})
                return vs.integrate('PRES_PA').item()
            except:
                return np.nan

        # define methods to retrieve info one each profile
        deployment = lambda platform: str.split(platform,'-')[0]
        country = lambda platform: str(self.deployments[self.deployments.DEPLOYMENT_CODE == deployment(platform)].COUNTRY.item())
        folder = lambda platform: ROOT + country(platform) + '/DATA/'
        filename = lambda platform: platform + '_all_prof.nc'

        # gather profiles in desired area, discard others
        profiles = []
        self.example_profile = None
        for pc in tqdm(self.profile_codes if profile_code==None else [profile_code]):
            fname = folder(pc)+filename(pc)
            ds = xr.open_dataset(fname)

            in_area = self.is_in(ds,self.extent)

            if any(in_area):
                for n in ds.N_PROF.where(in_area,drop=True):
                    ds_ = ds.sel(N_PROF=int(n))
                    t = ds_.TEMP_ADJUSTED
                    s = ds_.PSAL_ADJUSTED
                    p = ds_.PRES_ADJUSTED

                    #filter for quality
                    qc_test = lambda qc: qc.astype(str).astype(int) == 1
                    qc_filter = qc_test(ds_.TEMP_QC) & qc_test(ds_.PSAL_QC) & qc_test(ds_.PRES_QC)

                    if np.any(qc_filter):
                        #print(str(qc_filter.values.sum()) + ' out of ' + str(len(p)) + ' retained')
                        p = p.where(qc_filter,drop=True)
                        t = t.where(qc_filter,drop=True)
                        s = s.where(qc_filter,drop=True)

                        if not (np.all(np.isnan(t)) or np.all(np.isnan(s))):
                            coords = {'pressure': p}
                            tempp = [xr.DataArray(t, coords=coords)] if not depth_average else t[p < max(pressure_axis)].mean()
                            psall = [xr.DataArray(s, coords=coords)] if not depth_average else s[p < max(pressure_axis)].mean()
                            vars = {'platform':pc,
                                    'latitude':ds_.LATITUDE.item(),
                                    'longitude':ds_.LONGITUDE.item(),
                                    'time':np.datetime64(ds_.JULD.item().strftime('%Y-%m-%dT%H:%M:%S')),
                                    'filename':fname,
                                    'temperature': tempp,
                                    'salinity': psall,
                                    # 'pressure_qc':[xr.DataArray(p_qc,coords=coords)],
                                    # 'temperature_qc':[xr.DataArray(t_qc,coords=coords)],
                                    # 'salinity_qc':[xr.DataArray(s_qc,coords=coords)],
                                    'gph':calc_gpha(t,s,p,MAXZ),
                                    'nlevels':len(p)
                            }
                            profiles.append(vars)

        df = pd.DataFrame(profiles).set_index('time')
        df['month'] = df.index.month

        # prepare common pressure dimension
        if pressure_axis is None:
            allpres = np.concatenate([p[0].pressure for p in df.temperature])
            values, counts = np.unique(allpres[~np.isnan(allpres)], return_counts=True)
            pressure_df = pd.DataFrame(counts,values)
            self.pressure_axis= pressure_df[(pressure_df>1000).to_numpy().transpose().flatten()].index.to_numpy()
        else:
            self.pressure_axis=pressure_axis

        self.df = df
        return df

    def get_season(self,season):
        if season == 'summer':
            return self.df[self.df.month.isin([1,2,3])]
        elif season == 'autumn':
            return self.df[self.df.month.isin([4,5,6])]
        elif season == 'winter':
            return self.df[self.df.month.isin([7,8,9])]
        elif season == 'spring':
            return self.df[self.df.month.isin([10,11,12])]
        else:
            ValueError('No such season as {}. Please choose [summer, autumn, winter, spring]'.format(season))


    def filter_profiles(self,start,end):
        filtered_profiles=[]
        for p in self.profiles:
            if (p.time >= start) and (p.time < end):
                filtered_profiles.append(p)

        return filtered_profiles
    
    def plot_monthly_profiles(self,year):
        fig, ax = plt.subplots(2,5,figsize=(16,6))

        ax = ax.flat
        for m in [2,3,4,5,6,7,8,9,10,11]:
            fp=self.filter_profiles(pd.Timestamp(year,m,1),pd.Timestamp(year,m+1,1))
            for p in fp:
                ax[m-2].plot(p.ds.temperature,p.ds.pressure*-1)

            ax[m-2].set_ylim([-800,0])
            ax[m-2].set_xlim([-2,1.5])
            ax[m-2].set_title('month={0}, n_profiles={1}'.format(m,len(fp)))

    def plot_ts_for_years(self,years):
        fig, ax = plt.subplots(1,4,figsize=(18,4))

        for i,y in enumerate(years):
            idx = (np.equal(years,y))
            for profile in list(compress(self.profiles,idx)):
                im=ax[i].scatter(profile.ds.salinity,profile.ds.temperature,5,profile.ds.pressure,vmin=0,vmax=500)
                ax[i].set_title(str(y))
                ax[i].set_ylim([-2.4,1.4])
                ax[i].set_xlim([33,34.75])

    def grid_profiles(self,lons,lats,lonwindow=None,latwindow=None):

        if (lonwindow is None) and (latwindow is None):
            if (len(lons) > 1) and (len(lats) > 1):
                lonwindow = (lons[1] - lons[0])/2
                latwindow = (lats[1] - lats[0])/2
            else:
                ValueError('lon and lat insufficient length to compute lat and lon windows: please provide')

        def get_in(df,lat,lon):
            return df[(df.longitude > lon - lonwindow) &
                    (df.longitude < lon + lonwindow) &
                    (df.latitude > lat - latwindow) &
                    (df.latitude < lat + latwindow)]

        def resample(df_in):
            df = df_in.resample('MS').mean(numeric_only=True)
            count = df_in.resample('MS').count()
            return df.dropna(), count[count > 0].dropna()

        def create_ds(df,df_ct,lat,lon):
            time = df.index.to_numpy()
            data_vars={}
            def add_var(name):
                data_vars['profile_'+name]=(["longitude","latitude","time"], np.expand_dims(df[name].to_numpy(),axis=(0,1)))
            add_var('gph')
            add_var('latitude')
            add_var('longitude')
            data_vars['profile_cnt']=(["longitude","latitude","time"], np.expand_dims(df_ct['gph'].to_numpy(),axis=(0,1)))
            return xr.Dataset(
                data_vars = data_vars,
                coords=dict(
                    longitude=(["longitude"], [lon]),
                    latitude=(["latitude"], [lat]),
                    time=(["time"],time),
                    )
                )
                
        def build_ds(lat,lon):
            data_ = get_in(self.df,lat,lon)

            if len(data_) > 0:
                data, ct = resample(data_)
                ds = create_ds(data,ct,lat,lon)
            else:
                ds = None

            return ds

        dses = []
        for lon in tqdm(lons):
            for lat in lats:
                ds = build_ds(lat,lon)
                if ds is not None:
                    dses.append(ds)
                # tmp_dses = list(map(build_ds,lats,[lon for _ in lats]))
                # ds_for_lon = xr.merge(list(filter(lambda item: item is not None, tmp_dses)))
                # dses = dses + [ds_for_lon]

        print('merging...')
        self.gridded_profiles = xr.merge(dses)

    def dissect_month(self,ts,background_da,ns_section_lat=140,tmin=-2.2,tmax=-0.9,smin=33.8,smax=34.8):

        # in order to combine many profiles to create a transect, we need to interpolate them onto the same vertical grid
        # create a pressure index using the most commonly occurring values for profiles
        allpres = np.concatenate([p.ds.pressure.to_numpy() for p in self.profiles])
        values, counts = np.unique(allpres[~np.isnan(allpres)], return_counts=True)
        pressure_df = pd.DataFrame(counts,values)
        pressure_axis= pressure_df[(pressure_df>1000).to_numpy().transpose().flatten()].index.to_numpy()

        # function to take a profile and turn it into a ds with uniform z-axis and tagged with the longitude
        def reindex_profile(profile,dim='longitude'):
            return profile.ds \
                    .rename({'N_LEVELS':'pressure'}) \
                    .dropna(dim='pressure',how='all') \
                    .interp(coords={'pressure':pressure_axis}) \
                    .assign_coords({dim:profile.get(dim)}) \
                    .expand_dims(dim)
        
        # Set up figre
        fig = plt.figure(figsize=(24,14))
        axs=[]

        gs = fig.add_gridspec(3,6)

        # Restrict data to within our chosen month
        print('Preparing data...')
        profiles = self.filter_profiles(ts,ts+pd.DateOffset(months=1))
        profiles_df = self.df[(self.df.index > ts) & (self.df.index < ts+pd.DateOffset(months=1))]

        # Extract profile data
        dses = []
        for p in tqdm(profiles):
            if not (np.all(np.isnan(p.ds.temperature)) and np.all(np.isnan(p.ds.salinity))):
                dses.append(reindex_profile(p))

        ds = xr.merge(dses)

        # Get data for selected transect
        print('Preparing data for n-s transect...')
        dses_transect = []
        for p in tqdm(profiles):
            if not (np.all(np.isnan(p.ds.temperature)) and np.all(np.isnan(p.ds.salinity))):
                if (p.longitude > (ns_section_lat - 0.2)) and (p.longitude < (ns_section_lat + 0.2)):
                    dses_transect.append(reindex_profile(p,dim='latitude'))

        ds_transect = xr.merge(dses_transect)

        print('Creating figures...')
        # FIG A) SLA + PROFILE LOCATION
        axs.append(fig.add_subplot(gs[0,0:4],projection=ccrs.Mercator()))

        im=pfns.sp(ax=axs[0],da=background_da.sel(time=ts),extent=self.extent,vmax=10)
        axs[0].scatter(profiles_df.longitude, profiles_df.latitude, transform=ccrs.PlateCarree())
        axs[0].set_title(ts)
        cbar = plt.colorbar(im, label='SLA')

        axs[0].add_patch(mpatches.Rectangle(xy=[ns_section_lat-0.2, self.extent[2]],
                                    width=0.4,
                                    height=self.extent[3]-self.extent[2],
                                    facecolor='none', edgecolor='r',
                                    transform=ccrs.PlateCarree()))

        # FIG B) COASTAL TRANSECT
        axs.append(fig.add_subplot(gs[1,0:4]))
        ds.temperature.plot.contourf(ax=axs[1],x='longitude',y='pressure',vmin=tmin,vmax=tmax,cmap='magma')
        axs[1].invert_yaxis()
        axs[1].set_xlabel('Longitude')
        axs[1].set_ylabel('Pressure/dbar')

        # FIG C) MEAN TEMPERATURE PROFILE
        axs.append(fig.add_subplot(gs[0:2,4]))

        for lon in ds.longitude:
            ds_ = ds.sel(longitude=lon)
            axs[2].plot(ds_.temperature,ds_.pressure,color='thistle')
        ds_mean=ds.mean('longitude')
        axs[2].plot(ds_mean.temperature,ds_mean.pressure,color='mediumvioletred')
        axs[2].invert_yaxis()
        axs[2].set_ylabel('Pressure')
        axs[2].set_xlabel('Temperature')
        axs[2].set_xlim([tmin,tmax])

        # FIG d) MEAN salinity PROFILE
        axs.append(fig.add_subplot(gs[0:2,5]))

        for lon in ds.longitude:
            ds_ = ds.sel(longitude=lon)
            axs[3].plot(ds_.salinity,ds_.pressure,color='lightblue')
        ds_mean=ds.mean('longitude')
        axs[3].plot(ds_mean.salinity,ds_mean.pressure,color='steelblue')
        axs[3].invert_yaxis()
        axs[3].set_ylabel('Pressure')
        axs[3].set_xlabel('Salinity')
        axs[3].set_xlim([smin,smax])

        # FIG E) T-S PLOT
        axs.append(fig.add_subplot(gs[2,0:2]))
        for profile in profiles:
            im=axs[4].scatter(profile.ds.salinity,profile.ds.temperature,5,profile.ds.pressure,vmin=0,vmax=500,cmap='winter')
        axs[4].set_ylim([tmin,tmax])
        axs[4].set_xlim([smin,smax])
        cbar = plt.colorbar(im, label='Pressure')

        # FIG F) N-S Transect Temperature
        axs.append(fig.add_subplot(gs[2,2:4]))
        ds_transect.temperature.plot.contourf(ax=axs[5],x='latitude',y='pressure',vmin=tmin,vmax=tmax,cmap='magma')
        axs[5].invert_yaxis()
        axs[5].set_xlabel('Latitude')
        axs[5].set_ylabel('Pressure/dbar')
        axs[5].set_title('N-S transect at {}E'.format(ns_section_lat))

        # FIG F) N-S Transect Salinity
        axs.append(fig.add_subplot(gs[2,4:6]))
        ds_transect.salinity.plot.contourf(ax=axs[6],x='latitude',y='pressure',vmin=smin,vmax=smax)
        axs[6].invert_yaxis()
        axs[6].set_xlabel('Latitude')
        axs[6].set_ylabel('Pressure/dbar')
        axs[6].set_title('N-S transect at {}E'.format(ns_section_lat))

        print('Rendering..')

        plt.tight_layout()

    def reindex_profiles(self,df=None,pressure_axis=None):
        if pressure_axis is None:
            pressure_axis = self.pressure_axis

        def reindex_single_profile(profile,time):
            return profile \
                    .swap_dims({'N_LEVELS':'pressure'}) \
                    .dropna(dim='pressure',how='all') \
                    .interp(coords={'pressure':pressure_axis}) \
                    .assign_coords({'time':time,'latitude':latitude}) \
                    .expand_dims('time')
        if df is None:
            df = self.df
        #remove duplicates
        #not very nice.. think about this more later
        filtered_df = df[~df.index.duplicated(keep='first')]

        print('reindexing temps..')
        temps_list = [reindex_single_profile(p[0],l) for p,l in zip(filtered_df.temperature, filtered_df.index)]
        print('reindexing psals...')
        psal_list = [reindex_single_profile(p[0],l) for p,l in zip(filtered_df.salinity, filtered_df.index)]

        print('merging...')
        temp_da = xr.merge(temps_list).TEMP_ADJUSTED
        psal_da = xr.merge(psal_list).PSAL_ADJUSTED

        return temp_da, psal_da, filtered_df

    #def add_spira(self):

class Profiles():
    def __init__(self,extent):

        self.extent = extent

    def load_profiles(self):

        xr.set_options(use_new_combine_kwarg_defaults=True)

        dspira = xr.open_dataset(FNAME_SPIRA)
        
        # drop dodgy profs
        print('dropping dodgy profs from spira...')
        dspira = dspira.drop_sel(n_prof=[598956,598957,598958])
        dspira = dspira.swap_dims({'n_prof':'time'}).drop_vars(['mlp','asal','ctemp','rho','n_prof','dsource'])
        dspira = utls.crop_to_extent(dspira,self.extent)

        meop=MEOP(extent=self.extent)
        meop.load_profiles_for_spira()

        # get new seals data (recorded after Spira cutoff date)
        seals = meop.ds.sortby('time').sel(time=slice(dspira.time[-1],pd.Timestamp(2026,1,1))).drop_vars(['profile_code','dsource'])

        # filter silly values
        seals = seals.where(~((seals.psal < 30) | (seals.psal > 36)))

        seals25 = seals.where(seals.pres < 25,drop=True)
        seals300 = seals.where(seals.pres < 300,drop=True)

        # make sure there is a value above 25dbar
        keep = []
        for t in seals.time:
            tmp25 = seals25.sel(time=t)
            tmp300 = seals300.sel(time=t)
            boo25 = np.any(~np.isnan(tmp25.temp) & ~np.isnan(tmp25.psal))
            boo300 = (~np.isnan(tmp300.temp) & ~np.isnan(tmp300.psal)).sum() > 5
            keep.append(boo25.item() & boo300.item())

        print('kept {0} of {1} profiles'.format(np.array(keep).sum(),len(seals.time)))

        seals_valid = seals.where(xr.DataArray(data=keep,coords={'time':seals.time}),drop=True)
        #seals_valid = seals_valid.assign(dsource=seals_valid.dsource.isel(pres=0))

        self.spira = dspira
        self.seals = seals_valid
        self.ds = xr.concat([dspira,seals_valid],dim='time')#_valid.drop_duplicates('time')],join='outer')

        return self.ds

if __name__ == '__main__':
    dot = DOT('egm')
    t = dot.ds.time.to_numpy()
    print("Retrieved DOT data from {0} to {1}".format(t[0],t[-1]))
