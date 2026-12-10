# Publishing guide: GitHub → Kaggle → Hugging Face → Zenodo

How the pieces fit together:

| Platform | What goes there | Why it helps a PhD application |
|---|---|---|
| **GitHub** | The code (this repo). The hub everything links back to. | Shows you can write clean, reproducible research code. |
| **Kaggle** | A public notebook that runs the benchmark on a free GPU. | Produces the real results, and is a visible, citable public contribution. |
| **Hugging Face** | The trained weights + model card, and a live demo (Space). | Lets reviewers try your model in a browser in 10 seconds. |
| **Zenodo** | A frozen copy of a GitHub release with a DOI. | Gives the work a permanent citation you can put on a CV. |
| **ORCID** | Your researcher ID, listing all of the above. | Standard identity that PhD committees and journals use. |

Do the steps in this order: results come from Kaggle, and the Hugging Face upload needs those results.

Replace `YOUR_GITHUB_USERNAME`, `YOUR_HF_USERNAME` and `YOUR_KAGGLE_USERNAME` across the repo first
(`grep -rn YOUR_ .`).

## 1. GitHub (about 30 minutes)

1. Create a free account at github.com with a professional username (e.g. `mahmud-hossain`).
2. Create a **profile README**: a public repo named exactly like your username. A separate guide covers what to put in it.
3. Create an empty public repository named `breastdetectnet` (no README, no licence; this repo already has them).
4. Push:
   ```bash
   cd breastdetectnet
   git remote add origin https://github.com/YOUR_GITHUB_USERNAME/breastdetectnet.git
   git push -u origin main
   ```
5. On the repo page: add a description, the topics `deep-learning`, `medical-imaging`, `breast-cancer`,
   `ultrasound`, `tensorflow`, `computer-vision`, and pin the repo on your profile.

## 2. Kaggle: produce the real results (about 2 hours, mostly waiting)

1. Create a Kaggle account and verify your phone number (needed for GPU).
2. **Create → New Notebook → File → Import Notebook**, upload `notebooks/kaggle_busi_benchmark.ipynb`.
3. Right panel: **Add Input** → search "Breast Ultrasound Images Dataset" (by aryashah2k). Set
   **Accelerator: GPU T4** and **Internet: on**.
4. **Save Version → Save & Run All**. When it finishes, make the notebook public and give it a clear title,
   e.g. *BreastDetectNet on BUSI: a leakage-free benchmark (masks excluded)*.
5. Download `results/benchmark.md` and the best run folder from the notebook output. Commit
   `results/benchmark.md` to GitHub and fill in the results table in `README.md` and `MODEL_CARD.md`.

The "masks excluded" angle is a genuine contribution: many popular BUSI notebooks load the masks as
images. Write one or two paragraphs about it in the notebook. Comment helpfully on the dataset's
discussion page and link your notebook.

## 3. Hugging Face (about 30 minutes)

1. Create an account at huggingface.co and a **write** access token (Settings → Access Tokens).
2. Upload the weights and model card:
   ```bash
   pip install huggingface_hub
   huggingface-cli login
   python scripts/push_to_hub.py --model runs/clean/breastdetectnet/seed0/best.keras \
       --run-dir runs/clean/breastdetectnet/seed0 --repo YOUR_HF_USERNAME/breastdetectnet
   ```
3. Create the demo: **New → Space**, name `breastdetectnet`, SDK **Gradio**, free CPU hardware.
   Upload the three files in `hf_space/` (`app.py`, `requirements.txt`, `README.md`). If your model repo
   name differs, set a Space variable `MODEL_REPO`.
4. Add a few sample images only if the dataset terms allow it; otherwise leave upload-only.
5. Uncomment the badges at the top of the GitHub README.

## 4. Zenodo DOI (about 10 minutes)

1. Sign in to zenodo.org with GitHub, open **GitHub** in your Zenodo settings and switch on `breastdetectnet`.
2. On GitHub create a release `v1.0.0` (after results are in). Zenodo archives it and gives a DOI.
3. Add the DOI badge to the README and the DOI to `CITATION.cff`.

## 5. ORCID (about 10 minutes)

Register at orcid.org, add Middlesex University under Education, and add the Zenodo record under Works
(Zenodo can push it to ORCID automatically). Put the ORCID iD into `CITATION.cff`.

## What to put on your CV / SOP

> **BreastDetectNet** (MSc project, extended). Designed a 2.8M-parameter Inception-style CNN for breast
> ultrasound classification and benchmarked it against ResNet50, VGG16 and EfficientNetB0 over 5 seeds.
> Identified and corrected a mask-leakage flaw common in BUSI evaluations. Code (GitHub), weights and
> live demo (Hugging Face), public benchmark (Kaggle), DOI (Zenodo).

Spotting and fixing a flaw in your own earlier evaluation is a strong research signal. Say it plainly.
