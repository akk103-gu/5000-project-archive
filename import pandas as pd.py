import pandas as pd
import requests
from io import StringIO

url = "https://sdmx.oecd.org/public/rest/data/OECD.ELS.SPD,DSD_SOCX_AGG@DF_PUB_FAM,1.0/.A..PT_B1GQ..C+_T.TP512+TP521+TP522+TP523.?startPeriod=2000&endPeriod=2015&dimensionAtObservation=AllDimensions"
response = requests.get(url)

df = pd.read_csv(StringIO(response.text))

df.to_csv("")
df.style