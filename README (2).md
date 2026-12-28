# 🧾 Receipt Entity Extraction

Extracts the **company, address, date and total** from a receipt photo.
Built on the [SROIE 2019](https://rrc.cvc.uab.es/?ch=13) dataset of scanned Malaysian receipts, comparing five models,
from a logistic-regression baseline to a 2-billion-parameter vision-language model.

**🔗 Live demo:** [Open the app](https://receipt-entity-extraction-epcv2xcarxmdt93u5mzex5.streamlit.app/) *(free hosting: it may take a minute to wake up)*

![App demo](docs/screenshots/app_dark.png)

---

## Features

- Upload a receipt photo, or pick a sample, and get the four fields in about 20 seconds on a CPU
- Straightens tilted photos and warns when a photo is blurry
- For SROIE receipts, shows the **model's answer next to the official answer**, with the differing characters highlighted
- Download the result as JSON

## How it works

![Pipeline](docs/pipeline.png)

1. **Deskew:** straighten the photo
2. **OCR:** read the text lines with PaddleOCR (PP-OCRv5, English)
3. **Digit fix:** repair letter/digit mix-ups in postcodes, amounts and dates (e.g. `45SOO` → `45500`)
4. **Tagging:** a BiLSTM-CRF and a logistic-regression model label each word as company, address, date, total or other
5. **Post-processing:** join the tagged words into the four fields

## Results

Test set: 347 receipts. A field is correct only if it matches the official answer exactly.

| Model | Size | All fields correct | On new shops |
|---|---|---|---|
| Logistic regression (TF-IDF + layout features) | 0.23 M | 91.3% | 81.9% |
| BiLSTM-CRF | 0.6 M | 92.5% | 85.7% |
| **BiLSTM-CRF + LR** (used in the app) | 0.6 M | **93.4%** | **87.4%** |
| Custom model (word-image CNN + attention) | 0.95 M | 92.9% | 87.1% |
| LayoutLMv3 (pre-trained, fine-tuned) | 133 M | 93.1% | 86.0% |

![All models](results/10_fig_A_all_models.png)

**On real photos** (each system reads the image itself):

| System | All fields correct | Nearly correct (≥ 90% similar) | Speed |
|---|---|---|---|
| **OCR + BiLSTM-CRF + LR** (the app) | **82.0%** | **93.4%** | ~20 s per receipt on a CPU |
| Qwen3-VL-2B, zero-shot (no training) | 84.3% | 91.6% | ~6 s per receipt on a GPU |

![Real-world results](results/10_fig_B_real_world.png)

### Key findings

- **A small model is enough.** The 0.6 M-parameter BiLSTM-CRF + LR ties the 133 M-parameter LayoutLMv3 (statistically no difference).
- **OCR is the main source of errors on photos.** The address is exactly right in 62% of photos but nearly right in 95%: most errors are single-character OCR slips.
- **Training on OCR text helps.** Adding the OCR version of the training receipts raised accuracy on photos from 81.3% to 82.0% (a statistically significant gain).
- **A zero-shot vision-language model is slightly better on photos** (+2.3 points, borderline significant) and more robust to damaged photos, but it needs a GPU.
- **Straightening matters most for bad photos.** A 6° tilt drops the pipeline from 78% to 57%; deskewing brings it back to 74%.
- **Part of the remaining error is in the data.** Of the 13 validation fields that all five models get wrong, only one is a clear model error. The others are typos in the official answers (e.g. a postcode written `B1750` where the receipt says `81750`) or labelling conventions.

![Damaged photos](results/10_fig_C_damaged_photos.png)

## Screenshots

| Dark photo | Tilted photo straightened | Low-resolution photo |
|---|---|---|
| ![](docs/screenshots/app_dark.png) | ![](docs/screenshots/app_tilted.png) | ![](docs/screenshots/app_low_res.png) |
| 3 of 4 fields exact; the OCR read commas as full stops, highlighted in the address | The app detects and fixes a 6° rotation | OCR slips (`40300` read as `40WOO`) are highlighted character by character |

## Dataset

[SROIE 2019](https://rrc.cvc.uab.es/?ch=13) (ICDAR): 973 scanned Malaysian receipts.

| Split | Receipts |
|---|---|
| Train | 558 |
| Validation (shops not in train) | 63 |
| Test | 347 (125 near-copies of training receipts, 131 from known shops, 91 from new shops) |

All decisions were made on the validation set. Each model was evaluated on the test set once, and differences were checked with a paired bootstrap (95% interval).

## Project structure

```
receipt-entity-extraction/
├── app.py                  # Streamlit app
├── src/
│   ├── pipeline.py         # photo → 4 fields
│   ├── receipt_utils.py    # preprocessing, features, scoring
│   └── bilstm_crf.py       # BiLSTM-CRF model
├── notebooks/              # 01 EDA → 10 final results
├── models/                 # trained models used by the app
├── results/                # result tables and charts
├── app_samples/            # sample receipts
└── docs/                   # pipeline diagram and screenshots
```

| Notebook | Content |
|---|---|
| 01–02 | data exploration, preprocessing, splits |
| 03 | logistic-regression baseline |
| 04 | BiLSTM-CRF |
| 05 | own OCR, damaged-photo tests |
| 06 | LayoutLMv3 |
| 07 | custom model (word-image CNN + attention) |
| 08 | training on OCR text |
| 09 | Qwen3-VL zero-shot |
| 10 | final results |

## Run locally

```bash
git clone https://github.com/ankita22feb/receipt-entity-extraction.git
cd receipt-entity-extraction
python -m venv venv
venv\Scripts\activate          # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.13 or earlier. The first run downloads the OCR models (about 1–2 minutes).

## Tech stack

Python · PyTorch · scikit-learn · PaddleOCR · OpenCV · Hugging Face Transformers · Streamlit · Kaggle (GPU training)

## Limitations

- Trained only on Malaysian receipts, so company and address are less reliable for other countries.
- OCR takes most of the time (~20 s per receipt on a CPU).
- Damaged-photo tests use synthetic damage, not real phone photos.

## Credits

- Dataset: Huang et al., *ICDAR 2019 Competition on Scanned Receipt OCR and Information Extraction* (SROIE)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache 2.0), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) (Apache 2.0), [LayoutLMv3](https://huggingface.co/microsoft/layoutlmv3-base) (CC BY-NC-SA 4.0, used for evaluation only)

## Author

**Ankita** · [GitHub](https://github.com/ankita22feb) ·
