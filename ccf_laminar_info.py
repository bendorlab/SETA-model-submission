import numpy as np
import nrrd
import re
import pandas as pd

from pathlib import Path


root_dir = Path('D:\\AllenBrainTemplate')
streamlines, header = nrrd.read(root_dir / 'laplacian_10.nrrd')
structure_tree = pd.read_csv(root_dir / 'ccf_structure_tree.csv', index_col=0)
annotations = np.load(root_dir / 'annotation_volume_10um_by_index.npy')


def get_layer_name(acronym):
    
    try:
        layer = int(re.findall(r'\d+', acronym)[0])
        if layer == 3:
            layer = 0
        return layer
    except IndexError:
        return 0
    
def get_structure_ids(df, annotations):
    
    x = (df.anterior_posterior_ccf_coordinate.values / 10).astype('int')
    y = (df.dorsal_ventral_ccf_coordinate.values / 10).astype('int')
    z = (df.left_right_ccf_coordinate.values / 10).astype('int')
    
    x[x < 0] = 0
    y[y < 0] = 0
    z[z < 0] = 0

    structure_ids = annotations[x, y, z] - 1 # annotation volume is Matlab-indexed
    
    return structure_ids


def add_lamina_from_ccf(df):
    df = df.copy()
    x = (df.anterior_posterior_ccf_coordinate.values / 10).astype('int')
    y = (df.dorsal_ventral_ccf_coordinate.values / 10).astype('int')
    z = (df.left_right_ccf_coordinate.values / 10).astype('int')

    cortical_depth = streamlines[x, y, z]

    df['cortical_depth'] = 0

    df.loc[df.anterior_posterior_ccf_coordinate > 0, 'cortical_depth'] = cortical_depth
   
    structure_ids = get_structure_ids(df, annotations)
    structure_acronyms = structure_tree.loc[structure_ids].acronym

    layers = [get_layer_name(acronym) for acronym in structure_acronyms]
            
    df['cortical_layer'] = layers

    return df
