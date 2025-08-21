#!/usr/bin/env python3
"""
Step 1: Convert KML training data to GeoJSON for Sugarcane Classification
Run this first to prepare your training data
"""

import json
import xml.etree.ElementTree as ET

def convert_kml_to_geojson(kml_file_path, class_name, class_id):
    """
    Convert one KML file to GeoJSON format
    
    Args:
        kml_file_path: Path to your KML file
        class_name: Name of sugarcane class (e.g., "CPF_253", "SL_284")  
        class_id: Number for the class (0, 1, 2, etc.)
    """
    
    # Read the KML file
    with open(kml_file_path, 'r', encoding='utf-8') as file:
        kml_content = file.read()
    
    # Parse the XML
    root = ET.fromstring(kml_content)
    ns = {'kml': 'http://www.opengis.net/kml/2.2'}
    
    # Create GeoJSON structure
    geojson = {
        "type": "FeatureCollection",
        "features": []
    }
    
    # Find all polygons in the KML
    placemarks = root.findall('.//kml:Placemark', ns)
    print(f"Found {len(placemarks)} polygons in {kml_file_path}")
    
    for i, placemark in enumerate(placemarks):
        # Get coordinates
        coords_elem = placemark.find('.//kml:coordinates', ns)
        if coords_elem is not None:
            coords_text = coords_elem.text.strip()
            
            # Convert coordinates to proper format
            coord_pairs = []
            for coord in coords_text.split():
                if coord.strip():
                    parts = coord.split(',')
                    if len(parts) >= 2:
                        lon, lat = float(parts[0]), float(parts[1])
                        coord_pairs.append([lon, lat])
            
            # Make sure polygon is closed
            if coord_pairs and coord_pairs[0] != coord_pairs[-1]:
                coord_pairs.append(coord_pairs[0])
            
            # Create GeoJSON feature
            feature = {
                "type": "Feature",
                "properties": {
                    "class_name": class_name,
                    "class_id": class_id,
                    "polygon_id": f"{class_name}_{i+1}",
                    "crop_type": "sugarcane"
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [coord_pairs]
                }
            }
            
            geojson["features"].append(feature)
    
    return geojson

def merge_all_classes(geojson_files):
    """
    Combine all classes into one GeoJSON file
    """
    merged = {
        "type": "FeatureCollection",
        "features": []
    }
    
    for geojson in geojson_files:
        merged["features"].extend(geojson["features"])
    
    return merged

def print_summary(merged_geojson):
    """
    Print summary of your training data
    """
    total_polygons = len(merged_geojson["features"])
    classes = {}
    
    # Count polygons per class
    for feature in merged_geojson["features"]:
        class_name = feature["properties"]["class_name"]
        if class_name not in classes:
            classes[class_name] = 0
        classes[class_name] += 1
    
    print("\n" + "="*40)
    print("TRAINING DATA SUMMARY")
    print("="*40)
    print(f"Total polygons: {total_polygons}")
    print("Classes:")
    for class_name, count in classes.items():
        print(f"  - {class_name}: {count} polygons")
    print("="*40)

# MAIN EXECUTION
if __name__ == "__main__":
    print("Step 1: Converting KML files to GeoJSON...")
    print("This will prepare your sugarcane training data\n")
    
    # Convert each of your KML files
    # Replace these paths with your actual file paths
    
    print("Converting CPF 253 sugarcane class...")
    cpf_geojson = convert_kml_to_geojson(
        kml_file_path="CPF_253_all_boxes.kml",  # Your first file
        class_name="CPF_253", 
        class_id=0
    )
    
    print("Converting SL 284 sugarcane class...")
    sl_geojson = convert_kml_to_geojson(
        kml_file_path="SL_284_all_boxes.kml",   # Your second file
        class_name="SL_284", 
        class_id=1
    )
    
    # Combine all classes
    print("Merging all classes...")
    merged_geojson = merge_all_classes([cpf_geojson, sl_geojson])
    
    # Save the result
    output_file = "sugarcane_training_data.geojson"
    with open(output_file, 'w') as f:
        json.dump(merged_geojson, f, indent=2)
    
    print(f"Saved training data to: {output_file}")
    
    # Show summary
    print_summary(merged_geojson)
    
    print(f"\n✅ Step 1 Complete!")
    print(f"Next: Download Sentinel-2 data for your area")
    print(f"Your training area is around: 73.45°E, 31.39°N (Pakistan)")

# TO RUN THIS SCRIPT:
# 1. Save this as "step1_convert_kml.py"  
# 2. Put your KML files in the same folder
# 3. Run: python step1_convert_kml.py