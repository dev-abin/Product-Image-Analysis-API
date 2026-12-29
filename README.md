# Product image analysis API

[![tests](https://github.com/dev-abin/Product-Image-Analysis-API/actions/workflows/tests.yml/badge.svg)](https://github.com/dev-abin/Product-Image-Analysis-API/actions/workflows/tests.yml)

An API that decides whether a product photo is good enough for an online catalogue. It
answers `pass`, `fail` or `needs_review`, with the reasons.

**The problem:** sending every upload to a vision model is slow and costs money, and a
model's yes or no is hard to explain. Here, quick local checks reject bad files first.
Gemini then reports facts about the photo, and plain Python rules make the decision.

```mermaid
flowchart LR
    A[Photo] --> B[Local checks:<br/>size and sharpness]
    B -- too small or blurry --> F[fail]
    B -- good --> C[Gemini reports facts<br/>as checked JSON]
    C --> D[Python rules decide]
    D --> E[pass, fail or<br/>needs_review]
    C -- error or bad output --> G[needs_review]
```

Built with Python, FastAPI, OpenCV, Pydantic and the Google Gen AI SDK.

## Demo

A blurred photo is rejected locally, without calling Gemini:

```text
> curl.exe -F "file=@examples/blurred_bottle.jpg" http://127.0.0.1:8000/upload

{"status":"fail","reasons":["blurry"],"scores":{"min_side":1600,"sharpness":12.08},"facts":null}
```

A sharp photo passes the local checks. This server has no Gemini key, so the photo goes to
a person instead of causing an error:

```text
> curl.exe -F "file=@examples/sharp_pale_mug.jpg" http://127.0.0.1:8000/upload

{"status":"needs_review","reasons":["llm_error"],"scores":{"min_side":1600,"sharpness":32.92},"facts":null}
```

With a key, `facts` holds Gemini's answers, such as `single_product`, `clean_packshot`,
`product_type` and `confidence`. The rules below use some of them.

## How it decides

The first rule that matches decides the answer:

| Check | Result | Reason given |
|---|---|---|
| File is not a readable image | `fail` | `invalid_image` |
| Dimensions are extreme (above about 179 megapixels) | `fail` | `image_too_large` |
| Shorter side is under 1000 px, or sharpness is under 18 | `fail` | `low_resolution`, `blurry` or both |
| Gemini fails, or its answer does not match the schema | `needs_review` | `llm_error` |
| More than one product, or none | `fail` | `not_single_product` |
| Busy background, text, watermark or worn by a person | `fail` | `not_packshot` |
| Gemini's confidence is under 0.6 | `needs_review` | `low_confidence` |
| Anything else | `pass` | none |

These answers use HTTP 200. Other codes mean the photo was not judged: 413 for a file over
the upload limit (20 MB by default), 422 for a missing file and 503 when the service is busy.

**Main design choices**

- **Gemini reports facts and code decides.** The rules can be read, tested and changed
  without touching the prompt.
- **Image checks run in separate processes.** Otherwise they would block every other request.
- **Queues are short.** When one is full, the API returns 503 so callers know to retry.
- **Nothing is approved by accident.** Gemini gets one retry for errors that may pass. If it
  still fails, a person decides.
- **Logs hold no private content.** They record steps, times and error types with a request
  ID, never photos, keys or Gemini's raw answers.

## Results

**Finding blurred photos.** The usual method, Laplacian variance, also reacts to contrast,
photo size and noise. This project measures how steep the edges are compared with their
own contrast.

![Three test photos that the usual method gets wrong and this project gets right](examples/blur_check.png)

Tested on 405 generated photos, 135 sharp and 270 blurred:

| Method | Sharp accepted | Blurred caught | Correct |
|---|---:|---:|---:|
| **This project** | **135 of 135** | **258 of 270** | **97%** |
| Laplacian variance, cut-off tuned on these photos | 22 of 135 | 270 of 270 | 72% |
| Laplacian variance, cut-off of 50 | 107 of 135 | 90 of 270 | 49% |

**Staying responsive.** With 24 large photos uploaded at once, this is the longest a health
check had to wait:

| Image checks run in | Longest wait | Time for all 24 |
|---|---:|---:|
| **A pool of 4 processes (this project)** | **17 to 25 ms** | **0.6 to 0.9 s** |
| The request handler (first version) | 1.2 to 2.2 s | 1.7 to 2.4 s |

Lowest and highest of four runs on a Ryzen 9 8945HS laptop. Your times will differ.

## Limitations

- Gemini's accuracy has not been measured, and the tests use a stand-in for the live service.
- The blur test uses drawn products, not real photos. All 12 misses were pale products in
  very noisy photos.
- Slight blur usually passes. The cut-off is set to catch photos that are clearly blurred.
- There is no login or rate limit per user, so add both before putting it on the internet.
- Queues and limits apply to one server process, and results are not stored.

## Setup

You need Python 3.12 or newer. In Windows PowerShell:

```powershell
git clone https://github.com/dev-abin/Product-Image-Analysis-API.git
cd Product-Image-Analysis-API
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux, activate with `source .venv/bin/activate`, copy with
`cp .env.example .env`, and use `curl` in place of `curl.exe`. If PowerShell blocks the
activation script, use `.venv\Scripts\python.exe` in place of `python` below.

The local checks work without a key. For the Gemini step, add a
[Gemini API key](https://aistudio.google.com/apikey) to `.env`. Google may charge for use.

## Usage

```powershell
python -m uvicorn app.main:app --no-access-log
```

Then run the demo commands above in a second terminal, or upload a photo at
<http://127.0.0.1:8000/docs>. Every setting is listed in [.env.example](.env.example).

To repeat the results:

```powershell
python -m benchmarks.blur
python -m benchmarks.responsiveness
```

## What is where

| Path | What it does |
|---|---|
| [app/main.py](app/main.py) | Routes, decision rules, startup and shutdown |
| [app/validate_image.py](app/validate_image.py) | Size and sharpness checks |
| [app/validation_pool.py](app/validation_pool.py) | Runs the checks in separate processes, with a limited queue |
| [app/analyze_image.py](app/analyze_image.py) | Prompt, Gemini call, time limits and one retry |
| [app/gemini_resources.py](app/gemini_resources.py) | Shared Gemini client and its limits |
| [app/schemas.py](app/schemas.py) | Shape of Gemini's facts and the API response |
| [app/settings.py](app/settings.py) | Settings, checked at startup |
| [app/request_logging.py](app/request_logging.py) | JSON logs with a request ID |
| [benchmarks/](benchmarks/) | Test photos and the two measurements above |

## Tests

The 232 tests run without a Gemini key, on every push to `main` and every pull request:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

## License

[MIT](LICENSE)
