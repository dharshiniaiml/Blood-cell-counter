# Blood cell counter

Finds and counts red cells, white cells and platelets in a microscope photo, using a small neural network trained from scratch.

**Not a medical device.** It counts cells in one photo. It does not give a blood test result.

<a href="https://dharshiniaiml.github.io/Blood-cell-counter/"><img src="assets/preview.gif" width="100%" alt="Tapping cells and counting them against the AI. Open the live demo."></a>

<p align="center"><a href="https://dharshiniaiml.github.io/Blood-cell-counter/"><img src="assets/open-demo.svg" height="52" alt="Play against the AI"></a></p>

## Interactive demo

[Open the live demo](https://dharshiniaiml.github.io/Blood-cell-counter/) on a phone or computer. Nothing needs installing, and photos you add never leave your device.

- **Explore:** tap any dot to zoom in, hide or show cell types, and change how strict the AI is.
- **What the AI sees:** a glowing view of the network's heatmaps.
- **Human labels:** compare the AI's finds with the dataset's boxes.
- **You against the AI:** mark red cells yourself, then compare counts.
- **Try your own photo:** the full network runs in the browser with TensorFlow.js.

A test checks that the browser network matches the Python one on the same pixels. Browsers may open JPG files slightly differently, so a borderline cell can be counted differently.

## Results

Tested once on 72 photos kept aside from training.

| Cell | Precision | Recall | F1 | Average count error per photo | Error if you always guess the usual count |
|---|---|---|---|---|---|
| White cells | 94.7% | 100% | 0.973 | 0.06 | 0.10 |
| Platelets | 81.7% | 84.1% | 0.829 | 0.33 | 0.88 |
| Red cells | 70.8% | 86.8% | 0.780 | 4.15 | 3.15 |

White cells and platelets are found well. Red cell counts disagree with the labels, and checking the photos showed one reason why.

## Missing labels in the dataset

![Yellow boxes are labels, black dots are model detections](reports/missing_labels.png)

Yellow boxes show the red cells people labelled. Black dots show what the model found. Many clear red cells have no label, and the first photo has none at all, so correct detections are counted as mistakes.

The scores above are therefore not a fair measure of red cell counting. The model also has real errors: it misses cells in dense, overlapping groups. A proper answer needs the test photos to be labelled again.

## How it works

1. Resize the photo to 320 x 240.
2. A U-Net style network with about 800,000 parameters makes one heatmap per cell type, with a peak at each cell's centre.
3. Keep the strongest peaks and count them.

## Design choices

- **Centres instead of boxes.** Counting doesn't need outlines, and centres suit touching cells.
- **Focal loss.** Cell centres are a tiny part of each photo, so ordinary loss would favour predicting "nothing here".
- **Augmentation.** Flips, zoom, shifts and colour changes help with only 205 training photos.
- **Thresholds chosen on 87 validation photos**, not on the test photos.

## Run it

Needs Python 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

This starts a simpler Python version of the demo. Retrain with `python train.py`, which takes about 10 minutes without a GPU, then run `python export_web.py` to update the web demo. Run tests with `pytest`.

## Limitations

- It is trained on one small set of similar photos. Other microscopes, stains or zoom levels will give wrong counts.
- It doesn't identify types of white cell or detect disease.

## Data

[BCCD Dataset](https://github.com/Shenggan/BCCD_Dataset), MIT licence. The sample photos in `samples` and `docs` come from its test set. `docs/vendor` holds TensorFlow.js, Apache 2.0 licence.

## More of my projects

[Hospital readmission risk](https://github.com/dharshiniaiml/Hospital-readmission-risk) · [Dengue early warning](https://github.com/dharshiniaiml/Dengue-early-warning) · [MissionReady](https://github.com/dharshiniaiml/MissionReadyconvoyplanner) · [All projects](https://github.com/dharshiniaiml/dharshiniaiml)
