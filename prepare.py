"""Extract only the modeled columns of the archived SPSS file."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pyreadstat

source = Path(sys.argv[1])
if sha256(source.read_bytes()).hexdigest() != 'e77276a728c79badb2fc86efbd924df71a16daad2e4e1477959c4262e5e1c71b':
    raise SystemExit('Expected the registered Data.sav from OSF jgs57.')
items = np.load('models/joint.npz')['items'].tolist()
data, _ = pyreadstat.read_sav(str(source), usecols=items)
data = data[items]
assert data.shape == (224, 114) and data.count().sum() == 25312
Path('input').mkdir(exist_ok=True)
data.to_csv('input/responses.csv', index=False)
print('Extracted 25,312 observed responses.')
