#!/usr/bin/env python3
"""
Step 2: Download Multi-temporal Sentinel-2 data for Sugarcane Classification
Downloads 2-3 images from July-August 2024 (peak discrimination period)
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np

def get_area_bounds():
    """
    Get the bounding box of your training area from the GeoJSON file
    """
    with open('sugarcane_training_data.geojson', 'r') as f:
        geojson = json.load(f)
    
    # Extract all coordinates
    all_coords = []
    for feature in geojson['features']:
        coords = feature['geometry']['coordinates'][0]
        all_coords.extend(coords)
    
    # Calculate bounding box
    lons = [coord[0] for coord in all_coords]
    lats = [coord[1] for coord in all_coords]
    
    # Add small padding (about 500m)
    padding = 0.005
    bbox = [
        min(lons) - padding,  # min_lon
        min(lats) - padding,  # min_lat  
        max(lons) + padding,  # max_lon
        max(lats) + padding   # max_lat
    ]
    
    print(f"Your study area bounding box:")
    print(f"[{bbox[0]:.6f}, {bbox[1]:.6f}, {bbox[2]:.6f}, {bbox[3]:.6f}]")
    
    return bbox

def check_requirements():
    """
    Check if required packages are installed
    """
    required_packages = [
        'pystac_client', 'planetary_computer', 'rasterio', 
        'requests', 'numpy'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages. Install them with:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ All required packages are installed")
    return True

def search_multitemporal_data():
    """
    Search for Sentinel-2 data from July-August 2024 (peak sugarcane growth)
    """
    try:
        import pystac_client
        import planetary_computer
    except ImportError:
        print("❌ Please install: pip install pystac-client planetary-computer")
        return None
    
    bbox = get_area_bounds()
    
    print("\n🔍 Searching for multi-temporal Sentinel-2 data...")
    print("📅 Target period: July-August 2024 (peak sugarcane discrimination)")
    
    # Connect to Microsoft Planetary Computer
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1"
    )
    
    # Search for July-August 2024 data
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2024-07-01/2024-08-31",  # July-August 2024
        query={"eo:cloud_cover": {"lt": 25}}  # Less than 25% clouds
    )
    
    items = list(search.get_items())
    
    print(f"Found {len(items)} Sentinel-2 images with <25% clouds")
    
    if items:
        # Sort by date
        items_sorted = sorted(items, key=lambda x: x.datetime)
        
        print("\nAvailable images:")
        for i, item in enumerate(items_sorted):
            date = item.datetime.strftime('%Y-%m-%d')
            cloud_cover = item.properties.get('eo:cloud_cover', 'Unknown')
            print(f"  {i+1}. Date: {date}, Cloud cover: {cloud_cover:.1f}%")
    
    return items_sorted

def select_best_images(items, target_count=3):
    """
    Select the best images for multi-temporal analysis
    """
    if len(items) <= target_count:
        print(f"\n✅ Using all {len(items)} available images")
        return items
    
    # Sort by cloud cover (lowest first)
    items_by_clouds = sorted(items, key=lambda x: x.properties.get('eo:cloud_cover', 100))
    
    # Select images distributed across the time period
    selected_items = []
    
    # Strategy: Take best image from early July, mid-period, and late August
    july_items = [item for item in items_by_clouds if item.datetime.month == 7]
    august_items = [item for item in items_by_clouds if item.datetime.month == 8]
    
    # Select best from July
    if july_items:
        selected_items.append(july_items[0])
    
    # Select best from August  
    if august_items:
        selected_items.append(august_items[0])
    
    # If we need more, add the best remaining image
    if len(selected_items) < target_count:
        remaining_items = [item for item in items_by_clouds if item not in selected_items]
        if remaining_items:
            selected_items.append(remaining_items[0])
    
    print(f"\n🎯 Selected {len(selected_items)} best images for multi-temporal analysis:")
    for i, item in enumerate(selected_items):
        date = item.datetime.strftime('%Y-%m-%d')
        cloud_cover = item.properties.get('eo:cloud_cover', 'Unknown')
        month = item.datetime.strftime('%B')
        print(f"  {i+1}. {date} ({month}) - Cloud cover: {cloud_cover:.1f}%")
    
    return selected_items

def download_multitemporal_data(selected_items):
    """
    Download multiple Sentinel-2 images for multi-temporal analysis
    """
    try:
        import pystac_client
        import planetary_computer
        import rasterio
        from rasterio.warp import transform_bounds
    except ImportError:
        print("❌ Please install required packages first")
        return False
    
    bbox = get_area_bounds()
    
    # Bands for sugarcane classification (vegetation + crop discrimination)
    bands_to_download = {
        'B02': 'blue',
        'B03': 'green', 
        'B04': 'red',
        'B08': 'nir',           # Key for vegetation
        'B05': 'red_edge_1',    # Excellent for crop types
        'B06': 'red_edge_2',    # Crop stress detection
        'B07': 'red_edge_3',    # Chlorophyll content
        'B8A': 'nir_narrow',    # Vegetation structure
        'B11': 'swir_1',        # Water content
        'B12': 'swir_2'         # Crop maturity
    }
    
    # Create main output directory
    main_output_dir = "sentinel2_multitemporal"
    os.makedirs(main_output_dir, exist_ok=True)
    
    downloaded_dates = []
    all_metadata = {}
    
    print(f"\n📡 Downloading {len(selected_items)} multi-temporal images...")
    
    for img_idx, item in enumerate(selected_items):
        signed_item = planetary_computer.sign(item)
        
        date_str = item.datetime.strftime('%Y%m%d')
        cloud_cover = item.properties.get('eo:cloud_cover', 0)
        
        print(f"\n📅 Image {img_idx + 1}/{len(selected_items)}: {date_str}")
        print(f"   Cloud cover: {cloud_cover:.1f}%")
        
        # Create directory for this date
        date_output_dir = os.path.join(main_output_dir, f"date_{date_str}")
        os.makedirs(date_output_dir, exist_ok=True)
        
        downloaded_files = {}
        
        print("   Downloading bands:")
        for band_id, band_name in bands_to_download.items():
            try:
                print(f"     📥 {band_name} ({band_id})...", end="")
                
                # Get the band URL
                band_asset = signed_item.assets[band_id]
                band_url = band_asset.href
                
                # Download and crop to our area
                with rasterio.open(band_url) as src:
                    # Transform bbox to image CRS
                    bbox_transformed = transform_bounds('EPSG:4326', src.crs, *bbox)
                    
                    # Create window for our area
                    window = rasterio.windows.from_bounds(*bbox_transformed, src.transform)
                    
                    # Read the data
                    data = src.read(1, window=window)
                    transform = src.window_transform(window)
                    profile = src.profile.copy()
                    profile.update({
                        'height': data.shape[0],
                        'width': data.shape[1],
                        'transform': transform
                    })
                
                # Save the cropped band
                output_file = os.path.join(date_output_dir, f"{band_name}_{band_id}.tif")
                with rasterio.open(output_file, 'w', **profile) as dst:
                    dst.write(data, 1)
                
                downloaded_files[band_name] = output_file
                print(" ✅")
                
            except Exception as e:
                print(f" ❌ Error: {e}")
        
        # Save metadata for this date
        date_metadata = {
            'date': date_str,
            'cloud_cover': cloud_cover,
            'bbox': bbox,
            'files': downloaded_files,
            'image_index': img_idx
        }
        
        with open(os.path.join(date_output_dir, 'metadata.json'), 'w') as f:
            json.dump(date_metadata, f, indent=2)
        
        downloaded_dates.append(date_str)
        all_metadata[date_str] = date_metadata
    
    # Create overall metadata
    overall_metadata = {
        'download_type': 'multi_temporal',
        'target_period': 'July-August 2024',
        'purpose': 'sugarcane_classification',
        'total_images': len(selected_items),
        'dates': downloaded_dates,
        'bbox': bbox,
        'bands_count': len(bands_to_download),
        'bands_info': {
            'blue': 'B02 - Blue (490nm)',
            'green': 'B03 - Green (560nm)', 
            'red': 'B04 - Red (665nm)',
            'nir': 'B08 - NIR (842nm) - Key for vegetation',
            'red_edge_1': 'B05 - Red Edge (705nm) - Crop discrimination',
            'red_edge_2': 'B06 - Red Edge (740nm) - Stress detection', 
            'red_edge_3': 'B07 - Red Edge (783nm) - Chlorophyll',
            'nir_narrow': 'B8A - NIR Narrow (865nm) - Vegetation structure',
            'swir_1': 'B11 - SWIR (1610nm) - Water content',
            'swir_2': 'B12 - SWIR (2190nm) - Crop maturity'
        },
        'individual_images': all_metadata
    }
    
    with open(os.path.join(main_output_dir, 'multitemporal_metadata.json'), 'w') as f:
        json.dump(overall_metadata, f, indent=2)
    
    print(f"\n✅ Multi-temporal download complete!")
    print(f"📁 Data saved to: {main_output_dir}/")
    print(f"📊 Downloaded {len(selected_items)} images with {len(bands_to_download)} bands each")
    print(f"📅 Dates: {', '.join(downloaded_dates)}")
    
    return main_output_dir

def create_multitemporal_previews():
    """
    Create RGB previews for each date
    """
    try:
        import rasterio
        import numpy as np
        from PIL import Image
        import glob
    except ImportError:
        print("❌ Please install: pip install pillow")
        return
    
    main_dir = "sentinel2_multitemporal"
    if not os.path.exists(main_dir):
        print("❌ No multitemporal data found")
        return
    
    date_folders = glob.glob(os.path.join(main_dir, "date_*"))
    
    print(f"\n🖼️ Creating RGB previews for {len(date_folders)} dates...")
    
    for date_folder in sorted(date_folders):
        date_name = os.path.basename(date_folder)
        
        try:
            # Load RGB bands
            with rasterio.open(f"{date_folder}/red_B04.tif") as r:
                red = r.read(1).astype(np.float32)
            with rasterio.open(f"{date_folder}/green_B03.tif") as g:
                green = g.read(1).astype(np.float32)
            with rasterio.open(f"{date_folder}/blue_B02.tif") as b:
                blue = b.read(1).astype(np.float32)
            
            # Normalize to 0-255
            def normalize_band(band):
                band = np.clip(band, 0, 3000)
                return ((band / 3000) * 255).astype(np.uint8)
            
            rgb = np.stack([normalize_band(red), normalize_band(green), normalize_band(blue)], axis=2)
            
            # Save preview
            preview_path = f"{date_folder}/rgb_preview.png"
            Image.fromarray(rgb).save(preview_path)
            
            print(f"  ✅ {date_name}: rgb_preview.png")
            
        except Exception as e:
            print(f"  ❌ {date_name}: Error - {e}")

def main():
    print("Step 2: Download Multi-temporal Sentinel-2 Data")
    print("="*48)
    print("🌾 Target: 2-3 images from July-August 2024")
    print("🎯 Purpose: Sugarcane classification (CPF_253 vs SL_284)")
    
    # Check if Step 1 was completed
    if not os.path.exists('sugarcane_training_data.geojson'):
        print("❌ Error: sugarcane_training_data.geojson not found!")
        print("Please run Step 1 first.")
        return
    
    print("\n📍 Analyzing your training area...")
    bbox = get_area_bounds()
    
    # Check requirements
    if not check_requirements():
        print("\n📦 TO INSTALL REQUIRED PACKAGES:")
        print("pip install pystac-client planetary-computer rasterio pillow")
        return
    
    # Search for available data
    items = search_multitemporal_data()
    
    if not items:
        print("\n❌ No Sentinel-2 data found for July-August 2024.")
        print("💡 Trying with relaxed cloud cover (35%)...")
        
        # Try with higher cloud threshold
        try:
            import pystac_client
            catalog = pystac_client.Client.open(
                "https://planetarycomputer.microsoft.com/api/stac/v1"
            )
            search = catalog.search(
                collections=["sentinel-2-l2a"],
                bbox=bbox,
                datetime="2024-07-01/2024-08-31",
                query={"eo:cloud_cover": {"lt": 35}}
            )
            items = list(search.get_items())
            
            if items:
                print(f"✅ Found {len(items)} images with <35% clouds")
            else:
                print("❌ No images found even with 35% cloud threshold")
                return
        except:
            return
    
    # Select best images for multi-temporal analysis
    selected_items = select_best_images(items, target_count=3)
    
    if not selected_items:
        print("❌ No suitable images found")
        return
    
    print(f"\n🚀 Ready to download multi-temporal dataset")
    print("="*40)
    
    choice = input("Proceed with download? (y/n): ").strip().lower()
    
    if choice == 'y':
        print("\n📡 Starting multi-temporal download...")
        output_dir = download_multitemporal_data(selected_items)
        
        if output_dir:
            create_multitemporal_previews()
            
            print(f"\n🎉 MULTI-TEMPORAL DATASET READY!")
            print("="*35)
            print(f"📁 Location: {output_dir}/")
            print(f"📅 Images: {len(selected_items)} dates")
            print(f"📊 Bands: 10 per image (30 total)")
            print(f"🎯 Perfect for sugarcane classification!")
            print(f"\n✅ Step 2 Complete!")
            print(f"Next: Run Step 3 to create training masks")
    else:
        print("Download cancelled.")

if __name__ == "__main__":
    main()