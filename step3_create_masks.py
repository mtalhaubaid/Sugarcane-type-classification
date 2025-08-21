#!/usr/bin/env python3
"""
Step 3: Create Training Masks from GeoJSON polygons
This converts your polygon training data into pixel masks aligned with satellite images
"""

import json
import os
import numpy as np
from pathlib import Path

def check_required_data():
    """
    Check if previous steps were completed
    """
    required_files = [
        'sugarcane_training_data.geojson',
        'sentinel2_multitemporal'
    ]
    
    missing = []
    for file in required_files:
        if not os.path.exists(file):
            missing.append(file)
    
    if missing:
        print("❌ Missing required files from previous steps:")
        for file in missing:
            print(f"   - {file}")
        print("\nPlease complete Steps 1 and 2 first.")
        return False
    
    print("✅ Found training data and satellite images")
    return True

def check_requirements():
    """
    Check if required packages are installed
    """
    required_packages = ['rasterio', 'geopandas', 'numpy']
    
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
    
    print("✅ All required packages are available")
    return True

def load_training_polygons():
    """
    Load your sugarcane training polygons
    """
    try:
        import geopandas as gpd
        
        # Load GeoJSON
        gdf = gpd.read_file('sugarcane_training_data.geojson')
        
        print(f"📍 Loaded {len(gdf)} training polygons:")
        
        # Count polygons per class
        class_counts = gdf['class_name'].value_counts()
        for class_name, count in class_counts.items():
            class_id = gdf[gdf['class_name'] == class_name]['class_id'].iloc[0]
            print(f"   - {class_name} (ID: {class_id}): {count} polygons")
        
        return gdf
        
    except Exception as e:
        print(f"❌ Error loading training polygons: {e}")
        return None

def create_masks_for_date(date_folder, training_polygons, output_dir):
    """
    Create training masks for one date
    """
    try:
        import rasterio
        import rasterio.features
        from rasterio.transform import from_bounds
        
        date_name = os.path.basename(date_folder)
        print(f"\n📅 Processing {date_name}...")
        
        # Use any band to get spatial reference (they're all the same)
        reference_file = os.path.join(date_folder, "red_B04.tif")
        
        if not os.path.exists(reference_file):
            print(f"❌ Reference file not found: {reference_file}")
            return None
        
        # Get spatial info from satellite image
        with rasterio.open(reference_file) as src:
            transform = src.transform
            width = src.width
            height = src.height
            crs = src.crs
            bounds = src.bounds
        
        print(f"   📐 Image size: {width} x {height} pixels")
        print(f"   🌍 Coordinate system: {crs}")
        
        # Make sure training polygons match the satellite image CRS
        training_polygons_proj = training_polygons.to_crs(crs)
        
        # Create output directory for this date
        date_output_dir = os.path.join(output_dir, date_name)
        os.makedirs(date_output_dir, exist_ok=True)
        
        # Create masks for each class
        created_masks = {}
        
        for class_name in training_polygons['class_name'].unique():
            class_id = training_polygons[training_polygons['class_name'] == class_name]['class_id'].iloc[0]
            class_polygons = training_polygons_proj[training_polygons_proj['class_name'] == class_name]
            
            print(f"   🎯 Creating mask for {class_name} ({len(class_polygons)} polygons)...", end="")
            
            # Rasterize polygons to create mask
            mask = rasterio.features.rasterize(
                [(geom, 1) for geom in class_polygons.geometry],
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=np.uint8
            )
            
            # Count pixels
            pixel_count = np.sum(mask == 1)
            
            if pixel_count > 0:
                # Save mask
                mask_filename = f"mask_{class_name}.tif"
                mask_path = os.path.join(date_output_dir, mask_filename)
                
                # Save with same spatial reference as satellite image
                with rasterio.open(
                    mask_path, 'w',
                    driver='GTiff',
                    height=height, width=width,
                    count=1, dtype=np.uint8,
                    crs=crs, transform=transform
                ) as dst:
                    dst.write(mask, 1)
                
                created_masks[class_name] = {
                    'file': mask_path,
                    'pixel_count': int(pixel_count),
                    'class_id': int(class_id)
                }
                
                print(f" ✅ ({pixel_count} pixels)")
            else:
                print(f" ❌ (0 pixels - polygons outside image?)")
        
        # Create combined mask (all classes)
        print("   🎯 Creating combined mask...", end="")
        
        combined_mask = np.zeros((height, width), dtype=np.uint8)
        
        for class_name in training_polygons['class_name'].unique():
            class_id = training_polygons[training_polygons['class_name'] == class_name]['class_id'].iloc[0]
            class_polygons = training_polygons_proj[training_polygons_proj['class_name'] == class_name]
            
            # Rasterize with class ID as value
            class_mask = rasterio.features.rasterize(
                [(geom, class_id + 1) for geom in class_polygons.geometry],  # +1 to avoid 0
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=np.uint8
            )
            
            # Add to combined mask
            combined_mask = np.where(class_mask > 0, class_mask, combined_mask)
        
        # Save combined mask
        combined_path = os.path.join(date_output_dir, "mask_combined.tif")
        with rasterio.open(
            combined_path, 'w',
            driver='GTiff',
            height=height, width=width,
            count=1, dtype=np.uint8,
            crs=crs, transform=transform
        ) as dst:
            dst.write(combined_mask, 1)
        
        total_training_pixels = np.sum(combined_mask > 0)
        print(f" ✅ ({total_training_pixels} total pixels)")
        
        # Create metadata for this date
        date_metadata = {
            'date': date_name,
            'image_size': {'width': width, 'height': height},
            'coordinate_system': str(crs),
            'bounds': bounds,
            'masks_created': created_masks,
            'combined_mask': combined_path,
            'total_training_pixels': int(total_training_pixels)
        }
        
        # Save metadata
        with open(os.path.join(date_output_dir, 'mask_metadata.json'), 'w') as f:
            json.dump(date_metadata, f, indent=2)
        
        return date_metadata
        
    except Exception as e:
        print(f"❌ Error processing {date_folder}: {e}")
        return None

def create_training_masks():
    """
    Create training masks for all dates
    """
    print("Step 3: Creating Training Masks")
    print("="*35)
    
    # Load training polygons
    training_polygons = load_training_polygons()
    if training_polygons is None:
        return False
    
    # Find all date folders
    multitemporal_dir = "sentinel2_multitemporal"
    date_folders = [d for d in os.listdir(multitemporal_dir) 
                   if d.startswith('date_') and 
                   os.path.isdir(os.path.join(multitemporal_dir, d))]
    
    if not date_folders:
        print("❌ No date folders found in sentinel2_multitemporal/")
        return False
    
    date_folders.sort()
    print(f"🗓️ Found {len(date_folders)} dates to process:")
    for folder in date_folders:
        print(f"   - {folder}")
    
    # Create output directory
    masks_output_dir = "training_masks"
    os.makedirs(masks_output_dir, exist_ok=True)
    
    # Process each date
    all_metadata = {}
    
    for date_folder in date_folders:
        date_path = os.path.join(multitemporal_dir, date_folder)
        date_metadata = create_masks_for_date(date_path, training_polygons, masks_output_dir)
        
        if date_metadata:
            all_metadata[date_folder] = date_metadata
    
    # Create overall metadata
    overall_metadata = {
        'creation_date': '2024',
        'purpose': 'sugarcane_classification_training',
        'classes': {
            'CPF_253': {'class_id': 0, 'description': 'Sugarcane variety CPF 253'},
            'SL_284': {'class_id': 1, 'description': 'Sugarcane variety SL 284'}
        },
        'dates_processed': len(all_metadata),
        'individual_dates': all_metadata
    }
    
    # Save overall metadata
    with open(os.path.join(masks_output_dir, 'overall_metadata.json'), 'w') as f:
        json.dump(overall_metadata, f, indent=2)
    
    return overall_metadata

def show_summary(metadata):
    """
    Show summary of created training masks
    """
    if not metadata:
        return
    
    print(f"\n🎉 TRAINING MASKS CREATED!")
    print("="*30)
    
    total_pixels = 0
    
    for date_name, date_info in metadata['individual_dates'].items():
        print(f"\n📅 {date_name}:")
        print(f"   📐 Image: {date_info['image_size']['width']} x {date_info['image_size']['height']} pixels")
        print(f"   🎯 Training pixels: {date_info['total_training_pixels']}")
        
        for class_name, class_info in date_info['masks_created'].items():
            print(f"      - {class_name}: {class_info['pixel_count']} pixels")
        
        total_pixels += date_info['total_training_pixels']
    
    print(f"\n📊 SUMMARY:")
    print(f"   🗓️ Dates processed: {metadata['dates_processed']}")
    print(f"   🎯 Total training pixels: {total_pixels}")
    print(f"   📁 Masks saved to: training_masks/")
    
    print(f"\n📁 Your folder structure now:")
    print("   training_masks/")
    for date_name in metadata['individual_dates'].keys():
        print(f"   ├── {date_name}/")
        print(f"   │   ├── mask_CPF_253.tif")
        print(f"   │   ├── mask_SL_284.tif")
        print(f"   │   ├── mask_combined.tif")
        print(f"   │   └── mask_metadata.json")
    print("   └── overall_metadata.json")

def main():
    print("Step 3: Create Training Masks for Multi-temporal Sugarcane Classification")
    print("="*72)
    
    # Check previous steps
    if not check_required_data():
        return
    
    # Check requirements
    if not check_requirements():
        print("\n📦 TO INSTALL REQUIRED PACKAGES:")
        print("pip install rasterio geopandas")
        return
    
    print("🎯 This will create pixel masks from your 39 training polygons")
    print("📡 Aligned with your 3 multi-temporal satellite images\n")
    
    # Create masks
    metadata = create_training_masks()
    
    if metadata:
        show_summary(metadata)
        
        print(f"\n✅ Step 3 Complete!")
        print(f"Next: Step 4 - Extract training pixels and train classifier")
        
        # Quick validation
        training_pixels = sum(
            date_info['total_training_pixels'] 
            for date_info in metadata['individual_dates'].values()
        )
        
        if training_pixels > 1000:
            print(f"🎉 Great! You have {training_pixels} training pixels - perfect for classification!")
        elif training_pixels > 100:
            print(f"👍 You have {training_pixels} training pixels - should work well!")
        else:
            print(f"⚠️  Only {training_pixels} training pixels - might need more training data")
    
    else:
        print("❌ Failed to create training masks")

if __name__ == "__main__":
    main()