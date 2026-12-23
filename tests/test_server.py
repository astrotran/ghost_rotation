import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

SERVER = Path(__file__).resolve().parents[1] / 'GHOST_V0_3_server.py'


def launch(*args, code=0):
    result = subprocess.run([sys.executable, str(SERVER), *map(str,args)],
                            env={**os.environ, 'DISPLAY':'', 'MPLBACKEND':'TkAgg'},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout


def test_headless_batch_resume_and_failure(tmp_path):
    folder = tmp_path / 'lc'
    folder.mkdir()
    out = folder / 'results'
    t = np.arange(0,25,.04)
    for sector, period in [(3,2.),(6,3.)]:
        pd.DataFrame(dict(time=t,flux=1+.02*np.sin(2*np.pi*t/period))).to_csv(
            folder/f'L 34-26_{sector}_120.0.csv',index=False)
    (folder/'Bad_6_120.csv').write_text('not a light curve')
    args = ['--input',folder,'--methods','GLS','--segment','full_sector','--output',out]
    launch(*args,'--dry-run')
    assert len(pd.read_csv(out/'inventory.csv')) == 3
    launch(*args,'--workers',2,'--plots',code=1)
    stars = pd.read_csv(out/'stars.csv').set_index('member_id')
    assert stars.loc['L 34-26','n_sectors_used'] == 2
    assert abs(stars.loc['L 34-26','prot_std']-np.sqrt(.5)) < .04
    assert len(list((out/'distributions').glob('*.png'))) == 1
    assert pd.read_csv(out/'issues.csv').member_id.tolist() == ['Bad']
    assert '2 reused' in launch(*args,'--resume',code=1)
    pd.testing.assert_frame_equal(stars,pd.read_csv(out/'stars.csv').set_index('member_id'))
    assert '0 reused' in launch(*args,'--resume','--pmax','8',code=1)


def test_manifest_ids(tmp_path):
    t = np.arange(0,25,.04)
    pd.DataFrame(dict(time=t,flux=1+.02*np.sin(2*np.pi*t/2))).to_csv(tmp_path/'a.csv',index=False)
    manifest = tmp_path/'map.csv'
    manifest.write_text('path,member_id,sector\na.csv,5213167330349528064,6\n')
    launch('--manifest',manifest,'--output',tmp_path/'results','--methods','LS')
    star = pd.read_csv(tmp_path/'results/stars.csv',dtype={'member_id':str}).iloc[0]
    assert star.member_id == '5213167330349528064'
    assert np.isnan(star.prot_std)
