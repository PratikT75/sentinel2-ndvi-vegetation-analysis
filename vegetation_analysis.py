from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds
from rasterio.crs import CRS
import matplotlib.pyplot as plt


def get_utm_crs_from_bounds(bounds, src_crs):
    """Return appropriate UTM CRS from bounding box center."""
    minx, miny, maxx, maxy = transform_bounds(src_crs, CRS.from_epsg(4326), *bounds)
    lon = (minx + maxx) / 2.0
    lat = (miny + maxy) / 2.0
    zone = int(np.floor((lon + 180.0) / 6.0)) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)


def reproject_to_crs(src_path, dst_crs):
    """Reproject a single-band raster to target metric CRS."""
    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        dst_data = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        pixel_area_m2 = abs(transform.a * transform.e)
    return dst_data, pixel_area_m2


def main():
    base_dir = Path(__file__).resolve().parent
    red_path = base_dir / "data" / "B04.tif"
    nir_path = base_dir / "data" / "B08.tif"
    out_dir = base_dir / "output"
    out_dir.mkdir(exist_ok=True)

    with rasterio.open(red_path) as src:
        src_crs = src.crs
        dst_crs = get_utm_crs_from_bounds(src.bounds, src_crs)

    red, pixel_area_m2 = reproject_to_crs(red_path, dst_crs)
    nir, _ = reproject_to_crs(nir_path, dst_crs)

    denom = nir + red
    valid = np.isfinite(red) & np.isfinite(nir) & (denom > 0)

    ndvi = np.full(red.shape, np.nan, dtype=np.float32)
    ndvi[valid] = (nir[valid] - red[valid]) / denom[valid]
    ndvi = np.clip(ndvi, -1.0, 1.0)

    veg_mask = valid & (ndvi > 0.2)

    valid_pixels = int(np.sum(valid))
    veg_pixels = int(np.sum(veg_mask))
    total_area_km2 = (valid_pixels * pixel_area_m2) / 1e6
    veg_area_km2 = (veg_pixels * pixel_area_m2) / 1e6
    veg_pct = (veg_area_km2 / total_area_km2 * 100.0) if total_area_km2 > 0 else 0.0

    print(f"Source CRS: {src_crs}")
    print(f"Analysis CRS: {dst_crs}")
    print(f"Valid pixels: {valid_pixels:,}")
    print(f"Vegetated pixels (NDVI > 0.2): {veg_pixels:,}")
    print(f"Total area: {total_area_km2:.2f} sq. km")
    print(f"Estimated vegetation area: {veg_area_km2:.2f} sq. km ({veg_pct:.2f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    im0 = axes[0].imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
    axes[0].set_title("NDVI Map")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="NDVI")

    axes[1].imshow(veg_mask, cmap="Greens", vmin=0, vmax=1)
    axes[1].set_title("Vegetation Mask (NDVI > 0.2)")
    axes[1].axis("off")

    plt.tight_layout()
    out_file = out_dir / "ndvi_analysis.png"
    plt.savefig(out_file, dpi=200)
    plt.close()
    print(f"Saved map to: {out_file}")


if __name__ == "__main__":
    main()