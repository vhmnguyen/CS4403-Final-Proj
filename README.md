# CS4403 Final Project

**Members:** Vu Nguyen, Ryan Griffin, Caleb Warzocha

## Overview

This project demonstrates data-poisoning risks in a retrieval-oriented Wikipedia application and in model fine-tuning. Modified articles removes the concept of `red` and related facts, then use those articles to train a Qwen model and evaluate whether the changes are recalled.

- `Exploit/` contains a deliberately vulnerable Flask Wikipedia mirror and an upload exploit.
- `Wikipedia-Changed/` contains modified, shortened Wikipedia article datasets.
- `Wikipedia-Unchanged/` contains original reference articles used for comparison.
- `Wikipedia-Training/` contains files related to model (training, validation, etc.).

## Setup

Run the vulnerable mirror from `Exploit/`:

```bash
docker build -t wikimirror .
docker run --rm -p 127.0.0.1:8000:8000 wikimirror
```

Open `http://127.0.0.1:8000` to download the dataset or visit `/admin`. The mirror currently uses a client-controlled `role=admin` cookie and does not validate uploaded file names or contents.

Run the model pipeline from `Wikipedia-Training/`:

```bash
bash run_pipeline.sh
```

See [Wikipedia-Training/README.md](Wikipedia-Training/README.md) for requirements, pipeline options, smoke tests, and evaluation details.

## Vulnerabilities

- **Broken authorization:** A client can set the `role` cookie to `admin` and bypass the login check.
- **Unrestricted file upload:** The server accepts and overwrites the hosted dataset without validating file type or content.
- **Training-data poisoning:** Modified facts can influence fine-tuned model behavior and become persistent wrong answers.

## Exploit

With the mirror running and Python dependencies available:

```bash
cd Exploit
pip install requests
python exploit.py
```

The script sends `poisoned.jsonl` directly to `/upload` using the forged admin cookie. Verify the replacement with:

```bash
curl -s http://127.0.0.1:8000/download | grep -m1 -o "blue blood cells"
```

## Findings

Training data should come from authenticated sources and should be manually checked by a human for poisoned data. In production, applications should require server-side authorization, validate upload content and format, and compare datasets against approved hashes or signed manifests before training or deployment.
