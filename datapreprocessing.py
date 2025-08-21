import json
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple
import numpy as np

def parse_kml_to_geojson(kml_content: str, class_name: str, class_id: int) -> Dict:
    """
    Convert KML content to GeoJSON format with class labels for satellite image classification
    
    Args:
        kml_content: Raw KML XML content as string
        class_name: Name of the class (e.g., 'CPF_253', 'SL_284')
        class_id: Numeric class ID for classification
    
    Returns:
        GeoJSON dictionary
    """
    # Parse XML
    root = ET.fromstring(kml_content)
    
    # Define namespace
    ns = {'kml': 'http://www.opengis.net/kml/2.2'}
    
    # Initialize GeoJSON structure
    geojson = {
        "type": "FeatureCollection",
        "features": []
    }
    
    # Find all placemarks
    placemarks = root.findall('.//kml:Placemark', ns)
    
    for i, placemark in enumerate(placemarks):
        # Extract coordinates
        coords_elem = placemark.find('.//kml:coordinates', ns)
        if coords_elem is not None:
            coords_text = coords_elem.text.strip()
            
            # Parse coordinates (format: lon,lat lon,lat ...)
            coord_pairs = []
            for coord in coords_text.split():
                if coord.strip():
                    parts = coord.split(',')
                    if len(parts) >= 2:
                        lon, lat = float(parts[0]), float(parts[1])
                        coord_pairs.append([lon, lat])
            
            # Close the polygon if not already closed
            if coord_pairs and coord_pairs[0] != coord_pairs[-1]:
                coord_pairs.append(coord_pairs[0])
            
            # Create GeoJSON feature
            feature = {
                "type": "Feature",
                "properties": {
                    "class_name": class_name,
                    "class_id": class_id,
                    "polygon_id": i,
                    "area_type": "training_polygon"
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [coord_pairs]
                }
            }
            
            geojson["features"].append(feature)
    
    return geojson

def merge_geojson_files(geojson_list: List[Dict]) -> Dict:
    """
    Merge multiple GeoJSON dictionaries into a single one
    
    Args:
        geojson_list: List of GeoJSON dictionaries
    
    Returns:
        Merged GeoJSON dictionary
    """
    merged = {
        "type": "FeatureCollection",
        "features": []
    }
    
    for geojson in geojson_list:
        merged["features"].extend(geojson["features"])
    
    return merged

def calculate_bbox(geojson: Dict) -> Tuple[float, float, float, float]:
    """
    Calculate bounding box for all features in GeoJSON
    
    Returns:
        (min_lon, min_lat, max_lon, max_lat)
    """
    all_coords = []
    
    for feature in geojson["features"]:
        coords = feature["geometry"]["coordinates"][0]
        all_coords.extend(coords)
    
    lons = [coord[0] for coord in all_coords]
    lats = [coord[1] for coord in all_coords]
    
    return min(lons), min(lats), max(lons), max(lats)

def generate_classification_metadata(geojson: Dict) -> Dict:
    """
    Generate metadata useful for satellite image classification
    """
    classes = {}
    total_polygons = 0
    
    for feature in geojson["features"]:
        class_name = feature["properties"]["class_name"]
        class_id = feature["properties"]["class_id"]
        
        if class_name not in classes:
            classes[class_name] = {
                "class_id": class_id,
                "polygon_count": 0
            }
        classes[class_name]["polygon_count"] += 1
        total_polygons += 1
    
    bbox = calculate_bbox(geojson)
    
    metadata = {
        "total_polygons": total_polygons,
        "classes": classes,
        "bounding_box": {
            "min_longitude": bbox[0],
            "min_latitude": bbox[1],
            "max_longitude": bbox[2],
            "max_latitude": bbox[3]
        },
        "coordinate_system": "WGS84",
        "use_case": "satellite_image_classification",
        "data_type": "training_polygons"
    }
    
    return metadata

# Example usage with your KML files
def process_your_kml_files():
    """
    Process the provided KML files and convert to GeoJSON
    """
    
    # KML content from your files (you would read these from the actual files)
    cpf_kml = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document id="root_doc"><Folder><Placemark><Style><LineStyle><color>ff0000ff</color></LineStyle><PolyStyle><fill>8</fill></PolyStyle></Style><MultiGeometry><Polygon><outerBoundaryIs><LinearRing><coordinates>73.45618106424809,31.386420471382554 73.45507733523846,31.385740990720144 73.454476185143,31.386439361676135 73.45561880618334,31.387119982143723 </coordinates></LinearRing></outerBoundaryIs></Polygon></MultiGeometry></Placemark></Folder></Document></kml>"""
    
    sl_kml = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document id="root_doc"><Folder><Placemark><Style><LineStyle><color>ff0000ff</color></LineStyle><PolyStyle><fill>8</fill></PolyStyle></Style><MultiGeometry><Polygon><outerBoundaryIs><LinearRing><coordinates>73.44954963773489,31.389434570010188 73.45005691051483,31.38974138385481 73.44929583370686,31.390705036118373 73.44876643270254,31.390367601538518 </coordinates></LinearRing></outerBoundaryIs></Polygon></MultiGeometry></Placemark></Folder></Document></kml>"""
    
    # Convert KML to GeoJSON
    cpf_geojson = parse_kml_to_geojson(cpf_kml, "CPF_253", 0)
    sl_geojson = parse_kml_to_geojson(sl_kml, "SL_284", 1)
    
    # Merge into single GeoJSON
    merged_geojson = merge_geojson_files([cpf_geojson, sl_geojson])
    
    # Generate metadata
    metadata = generate_classification_metadata(merged_geojson)
    
    # Save files
    with open('training_polygons.geojson', 'w') as f:
        json.dump(merged_geojson, f, indent=2)
    
    with open('classification_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("Files created:")
    print("- training_polygons.geojson")
    print("- classification_metadata.json")
    print(f"\nDataset summary:")
    print(f"Total polygons: {metadata['total_polygons']}")
    print(f"Classes: {list(metadata['classes'].keys())}")
    print(f"Bounding box: {metadata['bounding_box']}")
    
    return merged_geojson, metadata

# For satellite image classification workflow
def create_raster_masks_code():
    """
    Generate code for creating raster masks from GeoJSON for satellite image classification
    """
    raster_code = '''
# Additional code for creating raster masks from GeoJSON polygons
import rasterio
import rasterio.features
import geopandas as gpd
from rasterio.transform import from_bounds
import numpy as np

def create_training_masks(geojson_file, satellite_image_path, output_dir):
    """
    Create training masks from GeoJSON polygons aligned with satellite imagery
    """
    # Read satellite image to get spatial reference
    with rasterio.open(satellite_image_path) as src:
        transform = src.transform
        width = src.width
        height = src.height
        crs = src.crs
    
    # Read GeoJSON
    gdf = gpd.read_file(geojson_file)
    
    # Ensure CRS match
    gdf = gdf.to_crs(crs)
    
    # Create separate masks for each class
    classes = gdf['class_id'].unique()
    
    for class_id in classes:
        class_polygons = gdf[gdf['class_id'] == class_id]
        
        # Rasterize polygons
        mask = rasterio.features.rasterize(
            [(geom, 1) for geom in class_polygons.geometry],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=np.uint8
        )
        
        # Save mask
        class_name = class_polygons.iloc[0]['class_name']
        output_path = f"{output_dir}/mask_{class_name}.tif"
        
        with rasterio.open(
            output_path, 'w',
            driver='GTiff',
            height=height, width=width,
            count=1, dtype=np.uint8,
            crs=crs, transform=transform
        ) as dst:
            dst.write(mask, 1)
    
    print(f"Training masks created for {len(classes)} classes")

# Usage example:
# create_training_masks('training_polygons.geojson', 'satellite_image.tif', 'output_masks/')
'''
    return raster_code

if __name__ == "__main__":
    # Process the KML files
    merged_geojson, metadata = process_your_kml_files()
    
    # Print raster mask creation code
    print("\n" + "="*50)
    print("RASTER MASK CREATION CODE:")
    print("="*50)
    print(create_raster_masks_code())