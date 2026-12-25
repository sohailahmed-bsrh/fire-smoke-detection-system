<div align="center">

<img src="https://github.com/sohailahmed-bsrh.png" width="112" alt="Sohail Ahmed GitHub avatar" />

# Fire & Smoke Detection Demo

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:111827,100:ea580c&height=155&section=header&text=Fire%20%26%20Smoke%20Detection&fontSize=38&fontColor=ffffff&animation=fadeIn" alt="Animated fire and smoke detection banner" />

[![Python](https://img.shields.io/badge/Python-Computer%20Vision-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Image%20%26%20Video%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-111827?style=for-the-badge)](https://docs.ultralytics.com/)

[Source repository](https://github.com/sohailahmed-bsrh/fire-smoke-detection-system) · [Portfolio](https://sohail.devsil.com) · [GitHub profile](https://github.com/sohailahmed-bsrh)

</div>

## Overview

A Streamlit computer-vision demo that runs the included YOLO weights on an uploaded image or video. For images it shows the original and annotated result, detection counts, classes, and the highest confidence. For videos it streams annotated frames in the page while processing.

Uploads are stored temporarily for inference and removed after processing. This is a portfolio prototype, not a certified alarm system or a substitute for emergency response equipment.

## Features

- Adjustable confidence threshold for image and video inference.
- Side-by-side image comparison with class and confidence summary.
- Frame-by-frame annotated video preview using YOLO tracking.
- Cached model instances to avoid loading weights on every Streamlit rerun.
- Clear model and media errors in the interface.

## Project structure

```text
.
├── streamlit_app/
│   ├── app.py                 # Streamlit interface and upload workflow
│   ├── models/
│   │   ├── best.pt            # Inference weights used by the app
│   │   └── last (1).pt        # Training checkpoint
│   └── utils/
│       ├── detector.py        # Image inference
│       └── video_utils.py     # Video frame inference
├── requirements.txt
├── .gitignore
└── README.md
```

## Run locally

Use Python 3.10 or newer and a machine with enough memory for the YOLO model:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Limitations

Detection quality depends on the training data, model weights, image quality, and runtime hardware. Validate the model on a representative dataset before any research use; never rely on it to identify or respond to a real fire.

## Author

<div align="center">
  <strong>Sohail Ahmed · AI Engineer and Data Scientist</strong><br />
  <a href="https://sohail.devsil.com">Portfolio</a> ·
  <a href="https://github.com/sohailahmed-bsrh">GitHub</a> ·
  <a href="https://www.linkedin.com/in/sohail-ahmed-devsil/">LinkedIn</a>
</div>