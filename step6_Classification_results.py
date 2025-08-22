# import rasterio
# import matplotlib.pyplot as plt

# # Open GeoTIFF properly
# with rasterio.open(r"E:\Sugarcane-type-classification\model_artifacts\classification_20240713_svm_rbf.tif") as src:
#     img = src.read(1)  # read first band (classification labels)

# print("✅ Raster loaded:", img.shape)

# plt.imshow(img, cmap="viridis")
# plt.colorbar(label="Class ID")
# plt.title("Sugarcane Classification")
# plt.show()



import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Open GeoTIFF properly
with rasterio.open(r"E:\Sugarcane-type-classification\model_artifacts\classification_20240718_random_forest.tif") as src:
    img = src.read(1)  # first band (classification labels)

print("✅ Raster loaded:", img.shape)

# Show image with discrete colormap
plt.imshow(img, cmap="Set1")  # or cmap="tab10" for nice colors

# Create custom legend
legend_patches = [
    mpatches.Patch(color=plt.cm.Set1(0), label="Class 0: CPF-253"),
    mpatches.Patch(color=plt.cm.Set1(1), label="Class 1: SL-284")
]

plt.legend(handles=legend_patches, loc="upper right")
plt.title("Sugarcane Classification")
plt.axis("off")
plt.show()
