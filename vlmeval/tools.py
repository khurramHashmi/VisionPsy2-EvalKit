import os.path as osp

from vlmeval.smp import dump, load, localize_df


def LOCALIZE(fname, new_fname=None):
    """Write a copy of a base64-image table whose images are decoded to files on disk."""
    if new_fname is None:
        new_fname = fname.replace('.tsv', '_local.tsv')
    dname = osp.splitext(osp.basename(fname))[0]
    data_new = localize_df(load(fname), dname)
    dump(data_new, new_fname)
    print(f'The localized version of data file is {new_fname}')
    return new_fname
