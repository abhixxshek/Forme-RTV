"""Pack a folder of garment-only top photos for the showroom owner page."""
import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "showroom"))
from import_looks import prepare


def pack(folder, output):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in
                   {".jpg", ".jpeg", ".webp", ".png"} and p.is_file())
    if not files:
        raise ValueError("Choose a folder containing garment photos.")
    output.mkdir(parents=True, exist_ok=False)
    batch, size, count = [], 0, 0

    def save():
        dest = output / f"tops-{count+1:03}.zip"
        manifest = io.StringIO(newline="")
        writer = csv.writer(manifest)
        writer.writerow(["image", "name", "category", "source"])
        with zipfile.ZipFile(dest.with_suffix(".tmp"), "x") as archive:
            for i, (title, category, style, data) in enumerate(batch):
                name = f"product-{i+1}.jpg"
                archive.writestr(name, data)
                writer.writerow([name, title, category, style])
            archive.writestr("products.csv", manifest.getvalue().encode("utf-8"))
        dest.with_suffix(".tmp").rename(dest)
        print(dest)

    for path in files:
        with path.open("rb") as stream:
            item = prepare(stream, path.stem[:80], "tops", "flat-lay")
        n = len(item[-1])
        if n > 11 * 1024**2:
            raise ValueError(f"Resize {path} before importing.")
        if batch and (len(batch) == 20 or size+n > 11 * 1024**2):
            save()
            count += 1
            batch, size = [], 0
        batch.append(item)
        size += n
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path, help="New directory for upload ZIPs")
    args = parser.parse_args()
    pack(args.folder, args.output)
