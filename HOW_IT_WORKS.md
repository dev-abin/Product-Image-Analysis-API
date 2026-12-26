# How it works

## The rules

The first rule that matches decides the answer.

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
the upload limit (20 MB by default), 422 for a missing file and 503 when the service is full.

Gemini also reports `product_type`, `worn_on` and `sits_in_room`. The rules do not use them.
They are returned so that a catalogue can file the photo.

## Main design choices

| Choice | Why | What it costs |
|---|---|---|
| Gemini reports facts and code decides | Rules can be read, tested and changed without touching the prompt | Only as good as the facts |
| Local checks run first | Bad photos cost nothing and get an answer quickly | A wrong rejection never reaches Gemini |
| Sharpness is edge slope divided by edge contrast, at one working size | Pale products and large photos are judged fairly | Heavy noise can hide blur on pale products |
| Image checks run in separate processes | Image work would otherwise block every other request | Photos are copied between processes, and memory use is higher |
| Queues are short, and a full queue returns 503 | Callers learn quickly that they should retry | Bursts above the limit are refused |
| One retry, only for errors that may pass | Avoids adding load when Gemini is struggling | A longer outage sends photos to review |
| Gemini failures become `needs_review` | A person decides, and no photo is approved by accident | More manual work during an outage |
| The answer is checked again after Gemini returns it | A wrong type, extra field or missing field is never trusted | A small mistake rejects the whole answer |

## The sharpness score

1. Shrink the photo so its shorter side is at most 1000 px, and smooth it lightly.
2. Around every pixel, take the difference between the lightest and darkest value nearby.
   Keep the places where it is strongest: the edges.
3. Divide the steepest slope near each edge by that difference.
4. Report the 75th percentile, as a percentage.

A sharp edge climbs its full height within a few pixels, whatever that height is, so a pale
mug and a black bottle both score about 33. Blurring spreads the climb out and lowers the
score. The cut-off of 18 was set using simple shapes and ordinary photographs before the
benchmark photos were drawn.

## Time limits

| Step | Default |
|---|---:|
| Waiting for a free image process | 3 s |
| Waiting for a free Gemini slot (5 at once, 20 waiting) | 3 s |
| One Gemini attempt | 10 s |
| All Gemini work for one photo, including waiting and the retry | 30 s |

If time runs out before Gemini is called, the caller gets a 503. After that, the photo goes
to review.

## Logs

Each request writes JSON lines with a shared request ID to the terminal and `logs/app.log`.
They record steps, times and error types, never photos, keys or Gemini's raw answers. If the
log queue fills up, new lines are dropped so that requests are not slowed down.

## Handling much more traffic

The caller currently waits for the answer. For tens of thousands of photos a day, the next
step would be to store each photo, return a job ID at once and let separate workers process
a shared queue. Limits on Gemini calls would then need to be shared by all workers.
