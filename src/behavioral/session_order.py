"""Load the checksum-pinned original two-sequence workbook.

The workbook is not distributed here. Its order code 1=AB, 2=BA was
established by the collaborator; it is not inferred from the file itself.
"""
from pathlib import Path
import hashlib
import numpy as np
from src.behavioral.crossover import contrast, sensitivity

SOURCE_SHA256 = '6255d3215a4b2b4dd820f6c86f30a3d5e00e47ad78aebfd7ee73dbdb18c8371a'


EXPECTED = ['ID','EARNB','sucB','EARNA','SUCA','EXPA','EXPB','VAR00002']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_data(src):
    assert Path(src).is_file() and not Path(src).is_symlink()
    assert digest(src)==SOURCE_SHA256,'STOP: workbook SHA changed; re-audit before continuing'
    from openpyxl import load_workbook
    wb = load_workbook(src, read_only=True, data_only=True)
    try:
        arr = [list(row) for row in wb.worksheets[0].iter_rows(min_row=1,max_row=61,min_col=1,max_col=8,values_only=True)]
    finally:
        wb.close()
    assert len(arr)==61 and arr[0]==EXPECTED
    assert all(len(row)==8 for row in arr)
    assert not any(value is None or value == '' for row in arr for value in row)
    data={key:np.array([float(row[j]) for row in arr[1:]],dtype=float) for j,key in enumerate(EXPECTED)}
    assert np.array_equal(data['ID'],np.arange(1,61))
    assert all(np.array_equal(x,np.round(x)) for x in data.values())
    assert np.array_equal(np.sort(data['VAR00002']),np.r_[np.ones(30),np.full(30,2)])
    for c in ('A','B'):
        explosion=data['EXPA'] if c=='A' else data['EXPB']
        success=data['SUCA'] if c=='A' else data['sucB']
        assert np.array_equal(explosion+success,np.full(60,30.))
        assert (explosion>=0).all() and (explosion<=30).all()
    for v in ('EARNA','EARNB'):
        assert np.isfinite(data[v]).all() and (data[v]>=0).all()
        # Data entries divisible by 50, but this is NOT proof of a per-pump reward rule.
        assert np.all(data[v]%50==0)
    return data


def analyse(src, include_sensitivity=False):
    data = load_data(src)
    order = data['VAR00002'].astype(int)
    out = {}
    for name, a, b in (('bursts',data['EXPA'],data['EXPB']),('recorded_earnings',data['EARNA'],data['EARNB'])):
        out[name] = {'main':contrast(a,b,order)}
        if include_sensitivity:
            out[name]['sensitivity'] = sensitivity(a,b,order)
    out['earnings_status'] = 'Recorded workbook values; payout rule and trial-level reconciliation remain unresolved.'
    return out
