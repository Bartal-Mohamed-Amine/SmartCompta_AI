# Final evaluation run

Run once in Google Colab on the `eval-freeze` tag (commit `2dc8a3c`) on 1 December 2026, with a live Gemini key and
Tesseract installed. 44 real API calls, 26 cache hits, 0 failures.

Colab saved the notebook with its outputs, but the output folder itself was never committed. These files are copied out
of the notebook by `scripts/recover_final_run.py`. `benchmark_results.json` and the per-case predictions were lost with
the Colab session; `run_log.txt` still lists every failed case and why.
