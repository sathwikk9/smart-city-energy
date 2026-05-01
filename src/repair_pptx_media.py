from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT / "outputs/reports/Smart_City_Energy_Final_Presentation.pptx"
FIXED = ROOT / "outputs/reports/Smart_City_Energy_Final_Presentation.fixed.pptx"
ASSET_DIR = ROOT / "outputs/presentation_workspace/scratch/assets"

assets = [
    "02_target_distribution.png",
    "01_missing_values.png",
    "04_area_energy_scatter.png",
    "05_correlation_heatmap.png",
    "06_building_type_violin.png",
    "07_insulation_bar.png",
    "learning_curve_gradient_boosting.png",
    "11_predicted_vs_actual.png",
    "13_feature_importance.png",
]


def media_sort_key(name):
    stem = Path(name).stem
    if stem == "image":
        return 1
    return int(stem.replace("image", ""))


with ZipFile(PPTX, "r") as zin:
    names = zin.namelist()
    media = sorted(
        [name for name in names if name.startswith("ppt/media/image") and name.endswith(".png")],
        key=media_sort_key,
    )
    replacements = {name: (ASSET_DIR / asset).read_bytes() for name, asset in zip(media, assets)}
    with ZipFile(FIXED, "w", ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = replacements.get(item.filename, zin.read(item.filename))
            zout.writestr(item, data)

PPTX.write_bytes(FIXED.read_bytes())
FIXED.unlink()
print(f"repaired {len(replacements)} media files in {PPTX}")
