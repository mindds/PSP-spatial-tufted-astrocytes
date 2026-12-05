### env: cellcomm_py39
# spatialdata = 0.2.5.post0
# spatialdata_io = 0.1.5
# patialdata_xenium_explorer = 0.1.7
import os
import matplotlib
import spatialdata as sd
import spatialdata_io
import spatialdata_xenium_explorer
import spatialdata_plot

from spatialdata import transform
from spatialdata_io.readers.xenium import xenium_aligned_image
from spatialdata.transformations import (
    Affine,
    Identity,
    MapAxis,
    Scale,
    Sequence,
    Translation,
    get_transformation,
    get_transformation_between_coordinate_systems,
    set_transformation,
)

from tifffile import imread
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm
from spatialdata.models import get_channels
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.measure import find_contours
from skimage.measure import regionprops
from shapely.geometry import Polygon
from shapely.affinity import translate
import pandas as pd
# Create a GeoDataFrame from the shapes
from geopandas import GeoDataFrame

### use multi cores
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial

print(sd.__version__)
print(spatialdata_io.__version__)
print(spatialdata_xenium_explorer.__version__)

_shared_labeled_image = None

def init_worker(labeled):
    global _shared_labeled_image
    _shared_labeled_image = labeled

def process_region(region_label):
    print(f"Running label {region_label} on PID {multiprocessing.current_process().pid}")
    
    mask = _shared_labeled_image == region_label
    coords = find_contours(mask, 0.5)
    polygons = [Polygon(c[:, ::-1]) for c in coords]  # (y, x) -> (x, y)
    return polygons

samp_2_path = {
    'd2034_BA20': "../Data/Xenium_raw/output-XETG00392__0086158__Region_1__20251124__210618",
    'd1895_BA20': "../Data/Xenium_raw/output-XETG00392__0086158__Region_2__20251124__210618",
    'd2423_BA20': "../Data/Xenium_raw/output-XETG00392__0086161__Region_1__20251124__210618",
    'd1991_BA20': "../Data/Xenium_raw/output-XETG00392__0086161__Region_2__20251124__210618",
    'd2034_Striatum': "../Data/Xenium_raw/output-XETG00411__0085587__Region_1__20251120__195442",
    'd1895_Striatum': "../Data/Xenium_raw/output-XETG00411__0085587__Region_2__20251120__195443",
    'd2423_Striatum': "../Data/Xenium_raw/output-XETG00411__0085915__Region_1__20251120__195443",
    'd1991_Striatum': "../Data/Xenium_raw/output-XETG00411__0085915__Region_2__20251120__195443"
}
samp_2_id = {
    'd2034_BA20': 'd2034_BA20_86158R',
    'd1895_BA20': 'd1895_BA20_86158L',
    'd2423_BA20': 'd2423_BA20_86161R',
    'd1991_BA20': 'd1991_BA20_86169L',
    'd2034_Striatum': 'd2034_Striatum_85587R',
    'd1895_Striatum': 'd1895_Striatum_85587L',
    'd2423_Striatum': 'd2423_Striatum_85915R',
    'd1991_Striatum': 'd1991_Striatum_85915L'
}
matrix_fpath = '/autofs/space/mindds_001/projects/spatial_psp_xenium5K/Data/Immunofluorescence'
mask_fpath = '/autofs/space/mindds_001/projects/spatial_psp_xenium5K/Data/MASK_cell_bodies_AT8'
fpath = '/autofs/space/mindds_001/projects/spatial_psp_xenium5K/Data/MASK_polygons'
fmask_name = 'AT8_cells' 
mask_name = 'AT8_cell_bodies'

def process_masks(donor_id):
    data_path = samp_2_path[donor_id]
    fname = samp_2_id[donor_id]
    outdir = Path(fpath) / fname
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Xenium data for {donor_id} from {data_path} ...")
    sdata = spatialdata_io.xenium(data_path, aligned_images=False)

    alignment_matrix_path = Path(os.path.join(matrix_fpath, f"{fname}_matrix.csv"))
    immunofluorescence_path = Path(os.path.join(mask_fpath, f"{fname}_{fmask_name}.ome.tif"))
    sdata["IF_image_matched"] = xenium_aligned_image(
        image_path=immunofluorescence_path,
        alignment_file=alignment_matrix_path,
        dims=("c", "y", "x"),
    )
    sdata["IF_image_matched_transform"] = transform(sdata["IF_image_matched"], to_coordinate_system="global")

    ### Extract mask
    mask_image = sdata["IF_image_matched_transform"][0, :, :] ###choose channel here
    mask_names = [mask_name]
    mask_images = [mask_image]

    for mask_name_, image_ in zip(mask_names, mask_images):
        print(f"{donor_id}: Processing {mask_name_} -> writing to {mask_name_}.mask_outline_polygon.geojson")
        image_values = image_.values.copy()
        #if mask_name == 'AT8_mask':
        #    image_values[image_values == 2] = 0
        if donor_id in []: #'ADe4_Donor2805', 'ADe4_Donor2330'
            binary_mask = image_values > 1
        else:
            binary_mask = image_values > 0  # threshold_otsu optional

        labeled_image = label(binary_mask)
        regions = regionprops(labeled_image)
        region_labels = [region.label for region in regions]
        print(f"{donor_id}: Found {len(region_labels)} regions")

        max_workers = 8
        with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker, initargs=(labeled_image,)) as executor:
            results = list(tqdm(executor.map(process_region, region_labels), total=len(region_labels)))

        # Flatten polygons
        polygons = [polygon for sublist in results for polygon in sublist]
        df = pd.DataFrame({'geometry': polygons, 'label': range(len(polygons))})
        gdf = GeoDataFrame(df, geometry='geometry')

        # Apply spatial shift
        x_shift = get_transformation(image_).translation[2]
        y_shift = get_transformation(image_).translation[1]
        print("x_shift: {}, y_shift: {}".format(x_shift, y_shift))

        gdf['geometry'] = gdf['geometry'].apply(lambda geom: translate(geom, xoff=x_shift, yoff=y_shift))

        # Save
        gdf.to_file(os.path.join(fpath, fname, f"{mask_name_}.mask_outline_polygon.geojson"), driver="GeoJSON")
        print(f"{donor_id}: Saved {len(polygons)} polygons for {mask_name_}")

### Loop over donors
for donor in samp_2_path:
    process_masks(donor)