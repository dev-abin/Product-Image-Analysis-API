# Product image analysis API

[![tests](https://github.com/dev-abin/Product-Image-Analysis-API/actions/workflows/tests.yml/badge.svg)](https://github.com/dev-abin/Product-Image-Analysis-API/actions/workflows/tests.yml)

An API that decides whether a product photo is good enough for an online catalogue. It
answers `pass`, `fail` or `needs_review`, with the reasons.

```mermaid
flowchart LR
    A[Photo] --> B[Local checks:<br/>size and sharpness]
    B -- too small or blurry --> F[fail]
    B -- good --> C[Vision model<br/>reports facts]
    C --> D[Python rules decide]
    D --> E[pass, fail or<br/>needs_review]
    C -- error or bad output --> G[needs_review]
```

The vision model is [d3](https://ollama.com/library/d3), which runs on your own computer through
Ollama, so there is no API key or cost per photo. Gemini is an option.

Built with Python, FastAPI, OpenCV, Pydantic, Ollama and the Google Gen AI SDK.

## Demo

```text
> curl.exe -F "file=@examples/blurred_bottle.jpg" http://127.0.0.1:8000/upload
{"status":"fail","reasons":["blurry"],"scores":{"min_side":1600,"sharpness":12.08},"facts":null}

> curl.exe -F "file=@examples/sharp_pale_mug.jpg" http://127.0.0.1:8000/upload
{"status":"needs_review","reasons":["low_confidence"],"scores":{"min_side":1600,"sharpness":32.92},"facts":{"single_product":true,"clean_packshot":true,"product_type":"mug","worn_on":"none","sits_in_room":false,"confidence":0.5792}}
```

## How it decides

The first rule that matches decides the answer:

| Check | Result | Reason given |
|---|---|---|
| Not a readable image | `fail` | `invalid_image` |
| Above about 179 megapixels | `fail` | `image_too_large` |
| Shorter side under 1000 px, or sharpness under 18 | `fail` | `low_resolution`, `blurry` or both |
| Vision model fails or gives a bad answer | `needs_review` | `llm_error` |
| More than one product, or none | `fail` | `not_single_product` |
| Busy background, text, watermark or worn by a person | `fail` | `not_packshot` |
| Model's confidence under 0.6 | `needs_review` | `low_confidence` |
| Anything else | `pass` | none |

The API returns 413 for a file over 20 MB, 422 for a missing file and 503 when it is busy.

## Results

**Blur check**, on 405 generated photos. It compares how steep edges are with their own contrast:

| Method | Sharp accepted | Blurred caught | Correct |
|---|---:|---:|---:|
| **This project** | **135 of 135** | **258 of 270** | **97%** |
| Laplacian variance, cut-off tuned on these photos | 22 of 135 | 270 of 270 | 72% |
| Laplacian variance, cut-off of 50 | 107 of 135 | 90 of 270 | 49% |

![Three test photos that the usual method gets wrong and this project gets right](examples/blur_check.png)

**Response time** of a health check while 24 large photos are uploaded at once:

| Image checks run in | Longest wait | Time for all 24 |
|---|---:|---:|
| **A pool of 4 processes (this project)** | **17 to 25 ms** | **0.6 to 0.9 s** |
| The request handler (first version) | 1.2 to 2.2 s | 1.7 to 2.4 s |

**Local model**, in a small trial of 12 pictures on an 8 GB RTX 4060 laptop GPU:

| Model | Correct checks | Time per photo |
|---|---:|---:|
| **d3:4b (this project)** | **15 of 16** | **2.7 s** |
| qwen3.5:9b | 14 of 16 | 3.0 s |

## Limitations

- Only 2 pictures in the model trial were real photos, and Gemini's accuracy has not been
  measured. Test with your own photos first.
- The blur test uses drawn products, and slight blur usually passes.
- There is no login or rate limit per user. Add both before putting it on the internet.

## Setup

You need Python 3.12 or newer and [Ollama](https://ollama.com/download) 0.40.9 or newer. In
Windows PowerShell:

```powershell
git clone https://github.com/dev-abin/Product-Image-Analysis-API.git
cd Product-Image-Analysis-API
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull d3:4b
```

On macOS or Linux, use `source .venv/bin/activate` and `cp .env.example .env`.

To use Gemini instead, set `ANALYSIS_PROVIDER=gemini` in `.env` and add a
[Gemini API key](https://aistudio.google.com/apikey). Photos are then sent to Google.

## Usage

With Ollama running:

```powershell
python -m uvicorn app.main:app --no-access-log
```

Upload a photo at <http://127.0.0.1:8000/docs>. The first one takes longer while the model loads.
All settings are in [.env.example](.env.example).

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

The blur and response time results can be repeated with `python -m benchmarks.blur` and
`python -m benchmarks.responsiveness`.

## License

[MIT](LICENSE)
