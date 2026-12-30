"""python export.py XLOG_DIR DATA_DIR: runs XLOG's lab.py unchanged for January 2013 and keeps its predictions"""
import sys, runpy, numpy as np
x, d = sys.argv[1:3]; sys.path.insert(0, x); sys.argv = ['lab.py', d, '2013']
g = runpy.run_path(x + '/lab.py')
np.savez(d + '/pred.npz', truth=g['yE'], block=g['blk'], disc=np.hypot(*np.meshgrid(g['g'], g['g'], indexing='ij')) <= 1500, **{k.split()[0]: v for k, v in g['pred'].items()})
