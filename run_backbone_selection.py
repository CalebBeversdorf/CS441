"""Run both frozen-backbone probes from the CS441 repository root."""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from timeguessr_ai import (
    get_default_device,
    load_cached_embeddings,
    load_dataset_and_tiles,
    train_linear_probe,
)


def main():
    splits, cells, _ = load_dataset_and_tiles(ROOT, tile_scheme="semantic_medium")
    device = get_default_device()
    settings = dict(epochs=25, batch_size=512, lr=0.001, dropout=0.2, seed=42)
    run_dir = ROOT / "outputs" / "backbone_selection" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True)
    print(f"Results: {run_dir}\nDevice: {device}")
    rows = []
    for model_id in ("geolocal/StreetCLIP", "google/siglip2-base-patch16-384"):
        features = load_cached_embeddings(model_id, splits, ROOT)
        run = train_linear_probe(
            embeddings=features, splits=splits, cells_df=cells,
            output_dir=run_dir / model_id.split("/")[-1],
            run_config={"model_id": model_id, "stage": "linear_probe", "tile_scheme": "semantic_medium", **settings},
            device=device, **settings,
        )
        best = max(run["history"], key=lambda epoch: epoch["val_total_score"])
        metrics = run["val_metrics"]
        rows.append({
            "model": model_id, "best_epoch": best["epoch"],
            "val_location": metrics["loc_score_mean"], "val_year": metrics["year_score_mean"],
            "val_total": metrics["total_score_mean"], "median_km": metrics["dist_err_median_km"],
            "year_mae": metrics["year_mae"],
        })
        del features, run

    scores = pd.DataFrame(rows).sort_values("val_total", ascending=False)
    scores.to_csv(run_dir / "validation.csv", index=False)
    print(scores.to_string(index=False))
    print("Best validation score:", ", ".join(scores.loc[scores.val_total == scores.val_total.max(), "model"]))


if __name__ == "__main__":
    main()
