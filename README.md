# Breast Cancer Detection from Mammograms

**Machine Learning Semester Project \| 5th Semester \| Sukkur IBA
University**

A machine learning and deep learning project that classifies mammogram
images into two categories: **Benign (0)** and **Cancer (1)**.

The primary objective is to identify cancer cases while minimizing false
negatives. Since missing a cancer case is considered the most serious
error, this project focuses on **Recall (Sensitivity)** alongside
ROC-AUC and precision. Model decision thresholds are selected using the
validation set to target approximately 80% cancer recall.

> **Disclaimer:** This is an academic classroom project, not a
> clinically validated medical diagnostic tool. It must not be used for
> medical decisions.

------------------------------------------------------------------------

## Project Overview

Breast cancer screening plays an important role in early detection. In
this project, we explore how machine learning and deep learning
techniques can analyze mammogram images and distinguish between benign
and cancer cases.

We implement and compare four models:

-   ResNet18 (Frozen Feature Extractor)
-   ResNet18 (Fine-Tuned)
-   Random Forest
-   Support Vector Machine (SVM)

A majority-class baseline is also included for comparison.

The project additionally includes a Flask-based web application that
allows users to upload mammogram images and view model predictions.

## Team Members

  Name            Student ID    Role
  --------------- ------------- -------------
  Karan Kumar     023-24-0009   Group Lead
  Muhammad Aman   023-24-0026   Team Member

**Institution:** Sukkur IBA University\
**Semester:** 5th Semester

------------------------------------------------------------------------

## Model Performance

All models were evaluated on the same **540 test images**, containing
patients never seen during training.

Each model uses a decision threshold selected on the validation set to
target approximately 80% recall.

  Model                     Type                ROC-AUC      Recall   Precision
  ------------------------- --------------- ----------- ----------- -----------
  ResNet18 Fine-Tuned       Deep Learning     **0.703**       0.809       0.598
  Random Forest             Classical ML          0.682       0.798       0.573
  SVM                       Classical ML          0.642       0.794       0.584
  ResNet18 Frozen           Deep Learning         0.640   **0.831**       0.592
  Majority-Class Baseline   Baseline              0.500       1.000       0.504

### Results Analysis

-   **Best ROC-AUC:** Fine-tuned ResNet18 achieved the highest ROC-AUC
    of 0.703.
-   **Highest Recall:** Frozen ResNet18 achieved a recall of 0.831.
-   **Best Classical ML Model:** Random Forest achieved an ROC-AUC of
    0.682.
-   **Baseline Comparison:** The majority-class baseline demonstrates
    why accuracy alone is insufficient for evaluating this task.

### Honest Interpretation

Although fine-tuned ResNet18 achieved the highest ROC-AUC, the 95%
confidence intervals from patient-level bootstrapping overlap.
Therefore, the results do not establish that one model is clearly
superior to the others.

All models demonstrate modest performance. At the selected thresholds,
approximately 1 in 5 cancer cases is still missed, while more than half
of benign images are incorrectly flagged.

These findings highlight the challenges of mammogram classification and
the importance of evaluating models beyond accuracy.

------------------------------------------------------------------------

## Dataset

This project uses the **Mini-DDSM (JPEG-8)** dataset.

  Dataset Information   Details
  --------------------- -------------------
  Total Images          5,400
  Benign Images         2,684
  Cancer Images         2,716
  Total Patients        1,350
  Image Format          JPEG-8
  Classes Used          Benign and Cancer

Each patient contributes up to four mammogram images:

-   Left breast (CC view)
-   Left breast (MLO view)
-   Right breast (CC view)
-   Right breast (MLO view)

### Dataset Setup

The dataset is not included in this repository due to its licensing
restrictions.

Download the dataset and place the extracted folder inside the project
directory:

``` text
MINI-DDSM-Complete-JPEG-8/
```

**Important:** - Only Benign and Cancer classes are used. - Normal
images are excluded. - Mask and overlay files are excluded from training
and evaluation.

### Dataset Citation

Lekamlage, C. D., Afzal, F., Westerberg, E., & Cheddad, A. (2020).
*Mini-DDSM: Mammography-based Automatic Age Estimation.* DMIP 2020.

DOI: https://doi.org/10.1145/3441369.3441370

Based on the Digital Database for Screening Mammography (DDSM),
described by Heath et al.

------------------------------------------------------------------------

## Preventing Data Leakage

To ensure a fair evaluation, several precautions were implemented.

1.  **Patient-Level Splitting:** The dataset is divided into 80%
    training, 10% validation, and 10% testing using stratified splitting
    with random seed 42.
2.  **No Patient Overlap:** Images belonging to the same patient never
    appear in different dataset splits.
3.  **Validation-Based Threshold Selection:** Decision thresholds and
    model settings are selected using validation data only.
4.  **Independent Test Evaluation:** The test set is reserved for final
    evaluation.
5.  **Consistent Test Set:** All models are evaluated on exactly the
    same test images.
6.  **Mask Exclusion:** Tumour outline masks, which may contain
    information added after diagnosis, are excluded.

These steps help reduce data leakage and provide a more reliable
comparison between models.

------------------------------------------------------------------------

## Project Structure

``` text
Breast-Cancer-Detection/
│
├── deep_learning.ipynb
├── ml_models.ipynb
│
├── app.py
├── make_demo.py
│
├── templates/
├── static/
│
├── data_split.csv
├── features.npy
│
├── resnet18_best.pt
├── resnet18_finetuned.pt
│
├── dl_*.csv
├── ml_*.csv
├── all_results.csv
│
├── roc_all_models.png
├── error_examples.png
│
├── requirements.txt
└── README.md
```

### File Descriptions

  -----------------------------------------------------------------------
  File                                Description
  ----------------------------------- -----------------------------------
  `deep_learning.ipynb`               Dataset preparation, patient-level
                                      splitting, ResNet18 training, and
                                      evaluation.

  `ml_models.ipynb`                   Majority-class baseline,
                                      handcrafted features, SVM, Random
                                      Forest, and model comparison.

  `app.py`                            Flask application for uploading
                                      mammograms and viewing predictions.

  `make_demo.py`                      Creates four sample test images for
                                      the live demonstration.

  `data_split.csv`                    Shared training, validation, and
                                      testing split.

  `features.npy`                      Contains 20 handcrafted features
                                      per image.

  `resnet18_best.pt`                  Saved frozen ResNet18 model.

  `resnet18_finetuned.pt`             Saved fine-tuned ResNet18 model.

  `dl_*.csv`                          Deep learning predictions and
                                      results.

  `ml_*.csv`                          Classical machine learning
                                      predictions and results.

  `all_results.csv`                   Combined model evaluation results.

  `roc_all_models.png`                ROC curve comparison of all models.

  `error_examples.png`                Examples of incorrectly classified
                                      images.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Installation and Setup

### 1. Clone the Repository

``` bash
git clone https://github.com/karan-kumardev/Breast-Cancer-Detection-.git

cd Breast-Cancer-Detection-
```

### 2. Install Dependencies

Make sure Python is installed, then run:

``` bash
pip install -r requirements.txt
```

### 3. Prepare the Dataset

Download Mini-DDSM (JPEG-8) and place the extracted dataset folder
inside the project directory:

``` text
Breast-Cancer-Detection-/
└── MINI-DDSM-Complete-JPEG-8/
```

------------------------------------------------------------------------

## Running the Project

### A. Deep Learning Models

Open:

``` text
deep_learning.ipynb
```

**Steps 1 to 3.1:** - Locate and load the mammogram images. - Create the
patient-level training, validation, and testing split. - Resize images
to 224 × 224 pixels. - Prepare the image data for ResNet18.

These preprocessing steps can run on a normal laptop.

**Training (Step 3.2 onward):**

Model training was performed using a free Google Colab GPU (T4).

1.  Upload `data_split.csv` and `images_224.npy` to Google Drive.
2.  Open the notebook in Google Colab.
3.  Connect to a GPU runtime.
4.  Continue the training steps.

Training takes a few minutes under the reported Colab setup.

**Step 4:** Evaluate the saved models on the test set.

### B. Classical Machine Learning Models

Open:

``` text
ml_models.ipynb
```

This notebook implements:

-   Majority-class baseline
-   Handcrafted image feature extraction
-   Support Vector Machine (SVM)
-   Random Forest
-   Performance comparison

It runs on a normal laptop CPU.

**Required files:** - `data_split.csv` - `images_224.npy` -
`dl_predictions_test.csv`

### C. Flask Web Application

The project includes a web interface for testing mammogram images.

First, generate the demonstration images:

``` bash
python make_demo.py
```

Then start the Flask application:

``` bash
python app.py
```

Open the following address in your browser:

http://127.0.0.1:5000

The `make_demo.py` script creates four sample test images (two benign
and two cancer) in `static/demo/`. These sample images are generated
locally and are not stored in Git.

------------------------------------------------------------------------

## Limitations

Despite the implementation and evaluation of multiple models, this
project has several limitations:

1.  **Image Resolution:** Images were resized to 224 × 224 pixels, which
    may result in the loss of fine mammographic details.
2.  **Potential Dataset Bias:** Models may learn patterns related to
    brightness, tissue density, or film labels rather than tumour
    characteristics. This possibility was observed during error analysis
    but has not been proven.
3.  **Limited Dataset Diversity:** The models were evaluated using only
    one dataset and have not been tested across different scanners,
    hospitals, or patient populations.
4.  **Uncalibrated Scores:** The score displayed by the web application
    is not a calibrated probability.
5.  **Modest Performance:** The reported results show that all models
    still make a meaningful number of classification errors.

Further research using larger and more diverse datasets,
higher-resolution images, and external validation would be necessary
before considering any real-world clinical application.

------------------------------------------------------------------------

## AI Use Disclosure

Claude (Anthropic) was used as an assistant to explain concepts and help
write and check code. The team ran the code independently, and the
results and project write-up are the team's own.

------------------------------------------------------------------------

## Acknowledgements

We acknowledge the researchers who developed and made the Mini-DDSM
dataset available for research, as well as the authors of the original
DDSM database.

**Project developed as part of the Machine Learning course at Sukkur IBA
University.**
