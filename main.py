# Sugarcane Type Classification using Sentinel-2 Satellite Imagery
# Complete End-to-End Pipeline

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
import geopandas as gpd
from shapely.geometry import Polygon
import xml.etree.ElementTree as ET
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("🌾 Sugarcane Type Classification Pipeline")
print("="*50)
print("This notebook implements pixel-based classification of sugarcane types")
print("using Sentinel-2 satellite imagery and field-collected ground truth data.\n")

# ==============================================================================
# PART 1: DATA PREPROCESSING AND GROUND TRUTH EXTRACTION
# ==============================================================================

def parse_kml_file(kml_path):
    """
    Parse KML file and extract polygon coordinates
    
    Args:
        kml_path (str): Path to KML file
        
    Returns:
        list: List of polygon coordinates
    """
    tree = ET.parse(kml_path)
    root = tree.getroot()
    
    # Handle KML namespace
    namespace = {'kml': 'http://www.opengis.net/kml/2.2'}
    
    polygons = []
    
    # Find all coordinates in the KML
    for placemark in root.findall('.//kml:Placemark', namespace):
        coordinates_elem = placemark.find('.//kml:coordinates', namespace)
        if coordinates_elem is not None:
            coord_text = coordinates_elem.text.strip()
            coords = []
            for coord_pair in coord_text.split():
                if coord_pair.strip():
                    parts = coord_pair.split(',')
                    if len(parts) >= 2:
                        lon, lat = float(parts[0]), float(parts[1])
                        coords.append([lon, lat])
            
            if len(coords) > 2:  # Valid polygon needs at least 3 points
                polygons.append(coords)
    
    return polygons

def create_sample_sentinel2_data(extent, resolution=10):
    """
    Create sample Sentinel-2 like data for demonstration
    In real implementation, you would load actual Sentinel-2 data
    
    Args:
        extent (tuple): (min_lon, min_lat, max_lon, max_lat)
        resolution (int): Pixel resolution in meters
        
    Returns:
        dict: Dictionary containing band data and metadata
    """
    min_lon, min_lat, max_lon, max_lat = extent
    
    # Calculate image dimensions
    width = int((max_lon - min_lon) * 111000 / resolution)  # Rough conversion
    height = int((max_lat - min_lat) * 111000 / resolution)
    
    print(f"Creating sample Sentinel-2 data with dimensions: {width}x{height}")
    
    # Create synthetic bands (in real scenario, load from Sentinel-2 files)
    bands = {}
    
    # Simulate Sentinel-2 bands with different characteristics for sugarcane types
    np.random.seed(42)  # For reproducible results
    
    # Blue (B2) - 490nm
    bands['B2'] = np.random.normal(1200, 200, (height, width)).astype(np.uint16)
    
    # Green (B3) - 560nm  
    bands['B3'] = np.random.normal(1400, 250, (height, width)).astype(np.uint16)
    
    # Red (B4) - 665nm
    bands['B4'] = np.random.normal(1300, 220, (height, width)).astype(np.uint16)
    
    # Red Edge (B5) - 705nm
    bands['B5'] = np.random.normal(2200, 300, (height, width)).astype(np.uint16)
    
    # Red Edge (B6) - 740nm
    bands['B6'] = np.random.normal(2800, 350, (height, width)).astype(np.uint16)
    
    # Red Edge (B7) - 783nm
    bands['B7'] = np.random.normal(3200, 400, (height, width)).astype(np.uint16)
    
    # NIR (B8) - 842nm
    bands['B8'] = np.random.normal(3800, 450, (height, width)).astype(np.uint16)
    
    # SWIR1 (B11) - 1610nm
    bands['B11'] = np.random.normal(2400, 300, (height, width)).astype(np.uint16)
    
    # SWIR2 (B12) - 2190nm
    bands['B12'] = np.random.normal(1800, 250, (height, width)).astype(np.uint16)
    
    # Create transform for georeferencing
    transform = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    
    return {
        'bands': bands,
        'transform': transform,
        'crs': 'EPSG:4326',
        'width': width,
        'height': height,
        'extent': extent
    }

def calculate_vegetation_indices(bands):
    """
    Calculate vegetation indices from Sentinel-2 bands
    
    Args:
        bands (dict): Dictionary containing band arrays
        
    Returns:
        dict: Dictionary containing vegetation indices
    """
    indices = {}
    
    # Normalized Difference Vegetation Index (NDVI)
    indices['NDVI'] = (bands['B8'].astype(float) - bands['B4'].astype(float)) / \
                      (bands['B8'].astype(float) + bands['B4'].astype(float))
    
    # Enhanced Vegetation Index (EVI)
    indices['EVI'] = 2.5 * ((bands['B8'].astype(float) - bands['B4'].astype(float)) / 
                           (bands['B8'].astype(float) + 6 * bands['B4'].astype(float) - 
                            7.5 * bands['B2'].astype(float) + 1))
    
    # Normalized Difference Red Edge (NDRE)
    indices['NDRE'] = (bands['B8'].astype(float) - bands['B5'].astype(float)) / \
                      (bands['B8'].astype(float) + bands['B5'].astype(float))
    
    # Green NDVI
    indices['GNDVI'] = (bands['B8'].astype(float) - bands['B3'].astype(float)) / \
                       (bands['B8'].astype(float) + bands['B3'].astype(float))
    
    # Red Edge Position (REP) approximation
    indices['REP'] = 700 + 40 * ((bands['B4'].astype(float) + bands['B7'].astype(float))/2 - bands['B5'].astype(float)) / \
                     (bands['B6'].astype(float) - bands['B5'].astype(float))
    
    # Replace inf and nan values
    for key in indices:
        indices[key] = np.nan_to_num(indices[key], nan=0, posinf=1, neginf=-1)
    
    return indices

def extract_pixel_data(satellite_data, polygons, class_label):
    """
    Extract pixel values from satellite data within polygon boundaries
    
    Args:
        satellite_data (dict): Satellite data dictionary
        polygons (list): List of polygon coordinates
        class_label (str): Class label for the polygons
        
    Returns:
        pd.DataFrame: DataFrame containing pixel values and labels
    """
    pixel_data = []
    
    for i, polygon_coords in enumerate(polygons):
        print(f"Processing polygon {i+1}/{len(polygons)} for class {class_label}")
        
        # Create shapely polygon
        polygon = Polygon(polygon_coords)
        
        # Create mask for the polygon
        mask = geometry_mask([polygon], 
                           transform=satellite_data['transform'],
                           out_shape=(satellite_data['height'], satellite_data['width']),
                           invert=True)
        
        # Extract pixel values within the polygon
        indices = np.where(mask)
        
        if len(indices[0]) > 0:  # If polygon contains pixels
            for row, col in zip(indices[0], indices[1]):
                pixel_values = {}
                
                # Extract band values
                for band_name, band_data in satellite_data['bands'].items():
                    pixel_values[band_name] = band_data[row, col]
                
                # Calculate vegetation indices for this pixel
                pixel_bands = {name: np.array([[band_data[row, col]]]) 
                             for name, band_data in satellite_data['bands'].items()}
                pixel_indices = calculate_vegetation_indices(pixel_bands)
                
                for index_name, index_data in pixel_indices.items():
                    pixel_values[index_name] = index_data[0, 0]
                
                pixel_values['class'] = class_label
                pixel_values['polygon_id'] = f"{class_label}_{i}"
                
                pixel_data.append(pixel_values)
    
    return pd.DataFrame(pixel_data)

# ==============================================================================
# PART 2: LOAD AND PROCESS DATA
# ==============================================================================

print("📂 Loading and processing ground truth data...")

# Parse KML files (simulating the content from your provided files)
cpf_polygons = [
    # Simulated coordinates from CPF 253
    [[73.45618106424809, 31.386420471382554], 
     [73.45507733523846, 31.385740990720144], 
     [73.454476185143, 31.386439361676135], 
     [73.45561880618334, 31.387119982143723]],
    [[73.4565880894661, 31.38591014580125], 
     [73.4561938047409, 31.386368666163968], 
     [73.45513500273228, 31.385715517255143], 
     [73.4559939801693, 31.384703156091934]],
    # Add more polygons as needed
]

sl_polygons = [
    # Simulated coordinates from SL 284
    [[73.44954963773489, 31.389434570010188], 
     [73.45005691051483, 31.38974138385481], 
     [73.44929583370686, 31.390705036118373], 
     [73.44876643270254, 31.390367601538518]],
    [[73.44890993088484, 31.389074806603944], 
     [73.44948559999466, 31.389405090642114], 
     [73.44873357564211, 31.390340698305234], 
     [73.4481642767787, 31.390020434755296]],
    # Add more polygons as needed
]

print(f"Loaded {len(cpf_polygons)} polygons for CPF 253")
print(f"Loaded {len(sl_polygons)} polygons for SL 284")

# Calculate extent for all polygons
all_coords = []
for poly_list in [cpf_polygons, sl_polygons]:
    for poly in poly_list:
        all_coords.extend(poly)

lons = [coord[0] for coord in all_coords]
lats = [coord[1] for coord in all_coords]

extent = (min(lons) - 0.001, min(lats) - 0.001, 
          max(lons) + 0.001, max(lats) + 0.001)

print(f"Study area extent: {extent}")

# Create sample Sentinel-2 data
print("\n🛰️ Creating sample Sentinel-2 data...")
sentinel_data = create_sample_sentinel2_data(extent)

# Extract pixel data for each class
print("\n📊 Extracting pixel data from ground truth polygons...")
cpf_data = extract_pixel_data(sentinel_data, cpf_polygons, 'CPF_253')
sl_data = extract_pixel_data(sentinel_data, sl_polygons, 'SL_284')

# Combine datasets
training_data = pd.concat([cpf_data, sl_data], ignore_index=True)

print(f"\n✅ Dataset created successfully!")
print(f"Total samples: {len(training_data)}")
print(f"CPF 253 samples: {len(cpf_data)}")
print(f"SL 284 samples: {len(sl_data)}")

# Display dataset info
print(f"\nDataset shape: {training_data.shape}")
print(f"Features: {list(training_data.columns[:-2])}")  # Exclude class and polygon_id

# ==============================================================================
# PART 3: EXPLORATORY DATA ANALYSIS
# ==============================================================================

print("\n📈 Performing Exploratory Data Analysis...")

# Class distribution
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Exploratory Data Analysis - Sugarcane Types', fontsize=16, fontweight='bold')

# Class distribution
class_counts = training_data['class'].value_counts()
axes[0, 0].pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%')
axes[0, 0].set_title('Class Distribution')

# Feature correlation heatmap
feature_cols = [col for col in training_data.columns if col not in ['class', 'polygon_id']]
correlation_matrix = training_data[feature_cols].corr()
sns.heatmap(correlation_matrix, ax=axes[0, 1], cmap='coolwarm', center=0, 
            square=True, cbar_kws={'shrink': 0.8})
axes[0, 1].set_title('Feature Correlation Matrix')
axes[0, 1].tick_params(axis='both', which='major', labelsize=8)

# NDVI distribution by class
training_data.boxplot(column='NDVI', by='class', ax=axes[1, 0])
axes[1, 0].set_title('NDVI Distribution by Sugarcane Type')
axes[1, 0].set_xlabel('Sugarcane Type')

# EVI vs NDVI scatter plot
for class_name in training_data['class'].unique():
    class_data = training_data[training_data['class'] == class_name]
    axes[1, 1].scatter(class_data['NDVI'], class_data['EVI'], 
                      label=class_name, alpha=0.6)
axes[1, 1].set_xlabel('NDVI')
axes[1, 1].set_ylabel('EVI')
axes[1, 1].set_title('EVI vs NDVI by Sugarcane Type')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

# Statistical summary by class
print("\n📊 Statistical Summary by Class:")
print("="*60)
for class_name in training_data['class'].unique():
    print(f"\n{class_name}:")
    class_data = training_data[training_data['class'] == class_name]
    print(class_data[['NDVI', 'EVI', 'NDRE', 'GNDVI']].describe().round(3))

# ==============================================================================
# PART 4: FEATURE ENGINEERING AND PREPARATION
# ==============================================================================

print("\n🔧 Feature Engineering and Data Preparation...")

# Prepare features and target
feature_columns = [col for col in training_data.columns 
                  if col not in ['class', 'polygon_id']]

X = training_data[feature_columns].copy()
y = training_data['class'].copy()

# Handle any remaining NaN or infinite values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

print(f"Feature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")
print(f"Features used: {feature_columns}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Feature scaling completed")

# ==============================================================================
# PART 5: MODEL TRAINING AND EVALUATION
# ==============================================================================

print("\n🤖 Training Multiple Classification Models...")

# Define models to compare
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
    'SVM (Linear)': SVC(kernel='linear', probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
}

# Store results
results = {}
trained_models = {}

# Train and evaluate each model
for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    
    # Use scaled data for SVM and Logistic Regression, original for Random Forest
    if name in ['SVM (RBF)', 'SVM (Linear)', 'Logistic Regression']:
        X_train_model = X_train_scaled
        X_test_model = X_test_scaled
    else:
        X_train_model = X_train.values
        X_test_model = X_test.values
    
    # Train model
    model.fit(X_train_model, y_train)
    trained_models[name] = model
    
    # Predictions
    y_pred = model.predict(X_test_model)
    y_pred_proba = model.predict_proba(X_test_model)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train_model, y_train, cv=5)
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    print(f"✅ {name} - Accuracy: {accuracy:.3f}, F1: {f1:.3f}, CV: {cv_scores.mean():.3f}(±{cv_scores.std():.3f})")

# ==============================================================================
# PART 6: RESULTS VISUALIZATION
# ==============================================================================

print("\n📊 Creating Model Comparison Visualizations...")

# Create comprehensive results visualization
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Model Performance Comparison - Sugarcane Classification', fontsize=16, fontweight='bold')

# 1. Model comparison bar plot
metrics = ['accuracy', 'precision', 'recall', 'f1_score']
model_names = list(results.keys())

for i, metric in enumerate(metrics):
    if i < 4:  # We have 4 metrics to plot
        row, col = i // 2, i % 2
        values = [results[name][metric] for name in model_names]
        bars = axes[row, col].bar(model_names, values, color=plt.cm.Set3(np.linspace(0, 1, len(model_names))))
        axes[row, col].set_title(f'{metric.replace("_", " ").title()}')
        axes[row, col].set_ylim(0, 1)
        axes[row, col].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            axes[row, col].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                               f'{value:.3f}', ha='center', va='bottom')

# Cross-validation results
cv_means = [results[name]['cv_mean'] for name in model_names]
cv_stds = [results[name]['cv_std'] for name in model_names]
axes[1, 0].errorbar(model_names, cv_means, yerr=cv_stds, fmt='o-', capsize=5)
axes[1, 0].set_title('Cross-Validation Scores')
axes[1, 0].set_ylim(0, 1)
axes[1, 0].tick_params(axis='x', rotation=45)

# Feature importance (for Random Forest)
if 'Random Forest' in trained_models:
    rf_model = trained_models['Random Forest']
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    axes[1, 1].barh(feature_importance['feature'], feature_importance['importance'])
    axes[1, 1].set_title('Feature Importance (Random Forest)')
    axes[1, 1].tick_params(axis='y', labelsize=8)

plt.tight_layout()
plt.show()

# Detailed results table
print("\n📋 Detailed Model Performance Results:")
print("="*80)
results_df = pd.DataFrame(results).T
results_df = results_df[['accuracy', 'precision', 'recall', 'f1_score', 'cv_mean', 'cv_std']]
results_df = results_df.round(4)
print(results_df.to_string())

# Find best model
best_model_name = max(results.keys(), key=lambda x: results[x]['f1_score'])
best_model = trained_models[best_model_name]
print(f"\n🏆 Best performing model: {best_model_name}")
print(f"F1 Score: {results[best_model_name]['f1_score']:.4f}")

# Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Confusion Matrices for All Models', fontsize=16, fontweight='bold')

for i, (name, result) in enumerate(results.items()):
    row, col = i // 2, i % 2
    cm = confusion_matrix(y_test, result['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[row, col], cmap='Blues')
    axes[row, col].set_title(f'{name}')
    axes[row, col].set_xlabel('Predicted')
    axes[row, col].set_ylabel('Actual')

plt.tight_layout()
plt.show()

# Classification reports
print("\n📊 Detailed Classification Reports:")
print("="*60)
for name, result in results.items():
    print(f"\n{name}:")
    print("-" * 30)
    print(classification_report(y_test, result['predictions']))

# ==============================================================================
# PART 7: HYPERPARAMETER TUNING FOR BEST MODEL
# ==============================================================================

print(f"\n🔧 Hyperparameter Tuning for {best_model_name}...")

if best_model_name == 'Random Forest':
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    base_model = RandomForestClassifier(random_state=42)
    X_tune = X_train.values
    
elif 'SVM' in best_model_name:
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
    }
    base_model = SVC(kernel='rbf' if 'RBF' in best_model_name else 'linear', 
                     probability=True, random_state=42)
    X_tune = X_train_scaled
    
else:  # Logistic Regression
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'solver': ['liblinear', 'lbfgs']
    }
    base_model = LogisticRegression(random_state=42, max_iter=1000)
    X_tune = X_train_scaled

# Perform grid search
grid_search = GridSearchCV(base_model, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1)
grid_search.fit(X_tune, y_train)

# Get best model
best_tuned_model = grid_search.best_estimator_
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.4f}")

# Evaluate tuned model
if best_model_name in ['SVM (RBF)', 'SVM (Linear)', 'Logistic Regression']:
    X_test_tune = X_test_scaled
else:
    X_test_tune = X_test.values

y_pred_tuned = best_tuned_model.predict(X_test_tune)
tuned_accuracy = accuracy_score(y_test, y_pred_tuned)
tuned_f1 = f1_score(y_test, y_pred_tuned, average='weighted')

print(f"Tuned model performance:")
print(f"Accuracy: {tuned_accuracy:.4f}")
print(f"F1 Score: {tuned_f1:.4f}")

print("\n✅ Training pipeline completed successfully!")
print("="*60)
print("Summary:")
print(f"• Total samples processed: {len(training_data)}")
print(f"• Best model: {best_model_name}")
print(f"• Best F1 score: {tuned_f1:.4f}")
print(f"• Ready for deployment!")