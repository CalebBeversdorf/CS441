# Timeguessr backbone selection

We chose StreetCLIP for year and location prediction. On the same 9,584 validation photos, its median location error was 220 km and its mean absolute year error was 3.34 years. SigLIP 2 reached 287 km and 4.05 years.

| Frozen encoder | Best epoch | Location / 5,000 | Year / 5,000 | Total / 10,000 |
| --- | ---: | ---: | ---: | ---: |
| StreetCLIP (ViT-L/14) | 21 | 3,751.82 | 4,537.33 | 8,289.15 |
| SigLIP 2 (ViT-B/16) | 21 | 3,427.87 | 4,408.24 | 7,836.10 |

Both runs reused the team's cached image embeddings. The year and location heads were trained from scratch on 87,056 photos for 25 epochs on an NVIDIA GB10, using seed 42 and the team's Stage 1 settings. Each checkpoint was selected by its combined validation score.

To reproduce the comparison, run `python run_backbone_selection.py` from the team repository root with the embeddings and tiling files under `data/`. The training code used here is from commit [ea8e911](https://github.com/CalebBeversdorf/CS441/tree/ea8e911).

## Comparing StreetCLIP with its parent model

We sampled 2,048 training photos and 512 validation photos (seed 42). Each frozen encoder used the same photos and head architecture. Scores are from epoch 25.

| Encoder | Location / 5,000 | Year / 5,000 | Total / 10,000 |
| --- | ---: | ---: | ---: |
| OpenAI CLIP ViT-L/14@336 | 3,372.18 | 4,275.35 | 7,647.53 |
| StreetCLIP | 3,385.76 | 4,316.18 | 7,701.94 |

StreetCLIP led by 54.41 points on this sample, with 40.83 points of the difference coming from year prediction. A paired bootstrap over validation photos (5,000 resamples, seed 42) gave a 95% interval of −25.43 to +134.91 points for the total difference. The gap was too small to pick a winner on this sample.

## Comparing StreetCLIP with DINOv2-Large

We reused the 2,048 training photos and 512 validation photos from the parent-model comparison. Both image encoders were frozen. We trained the same location and year heads for 25 epochs with seeds 42, 43, and 44. The table averages the final-epoch metrics across the three runs.

| Encoder | Total / 10,000 | Median location error (km) | Mean absolute year error (years) |
| --- | ---: | ---: | ---: |
| StreetCLIP | 7,665.04 | 351.43 | 4.65 |
| DINOv2-Large | 6,071.35 | 1,002.64 | 9.43 |

StreetCLIP scored higher on both tasks in all three runs. [Executed notebook](../../notebooks/03f_dinov2_pilot.ipynb) · [Per-run results](dinov2_validation.csv)

Notebook 03d reads the team’s saved training logs and checks that gradients flow in frozen-probe and partial fine-tuning modes. The full-split scores above are from the separate training run in `run_backbone_selection.py`.
