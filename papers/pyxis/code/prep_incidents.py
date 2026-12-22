"""Displacements (km east, north) from the initial planning point to the find location, Yosemite 2000-2010.
python prep_incidents.py FOUND.json IPP.json > ../data/incidents.csv   (layers 0 and 1 of the feature service YOSAR_MissingPersonData_v1, outSR=4326)"""
import json,sys,math
F,I=[{x['attributes']['SARNumber']:x for x in json.load(open(p))['features']} for p in sys.argv[1:3]]
print('year,east_km,north_km')
for k in sorted(F):
    if k in I and F[k].get('geometry') and I[k].get('geometry'):
        a,b=F[k]['geometry'],I[k]['geometry'];print(F[k]['attributes']['IncidYear'],f"{(a['x']-b['x'])*111.32*math.cos(math.radians(37.8)):.4f}",f"{(a['y']-b['y'])*110.99:.4f}",sep=',')
