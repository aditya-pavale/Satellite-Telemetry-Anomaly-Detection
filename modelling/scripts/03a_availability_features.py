# Builds the trailing-window availability features (samples in (t-2min, t] and age of the last sample at or before t)
# for channels 45 and 33. Writes av_channel_45_cnt.npy / _age.npy and the same for channel 33 in the working directory.
# Edit B (raw channel folder) to your path. Uses only past samples, so a ground station could compute it in real time.

import zipfile, pickle, numpy as np, pandas as pd
B = "../pipeline/channels/"   # raw channel zip files (see pipeline/channels/README.md)
t0=np.datetime64('2000-01-01T00:00:00'); n=2106000
rows_t=np.arange(n,dtype=np.int64)*120           # seconds of each dataset row
for c in ["channel_45","channel_33"]:
    z=zipfile.ZipFile(B+c+'.zip'); df=pickle.load(z.open(z.namelist()[0]))
    ts=pd.to_datetime(df.index,utc=True).tz_localize(None).values.astype('datetime64[s]')
    sec=np.sort((ts-t0).astype('int64'))
    hi=np.searchsorted(sec,rows_t,side='right')          # samples with time <= t
    lo=np.searchsorted(sec,rows_t-120,side='right')      # samples with time <= t-120
    cnt=(hi-lo).astype(np.int16)                         # samples in (t-120, t]
    lastidx=hi-1
    age=np.where(lastidx>=0,rows_t-sec[np.clip(lastidx,0,None)],10**7).astype(np.float32)
    np.save('av_%s_cnt.npy'%c,cnt); np.save('av_%s_age.npy'%c,age)
    print(c,'mean cnt',cnt.mean().round(3),'share zero',(cnt==0).mean().round(4),flush=True)
