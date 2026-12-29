<h1 align="center"><a href="https://github.com/nuvrix1/course-workflow/blob/main/docs/rights.md#readme-mascot"><img src="https://raw.githubusercontent.com/nuvrix1/course-workflow/6772d27847125b85609e429a3a9aa2395612d0a0/docs/previews/gpt-dragon.svg" width="52" align="absmiddle" alt="GPT, the white dragon girl" title="White dragon girl by ZipZipPipe · Noncommercial use"></a> Local Translate</h1>
<p align="center"><strong>GPT is the GOAT</strong></p>

Translate text, Markdown and PDF text with [llama.cpp](https://github.com/ggml-org/llama.cpp). The editor and CLI preserve code, paired math and link destinations. They translate supported Mermaid labels separately from graph syntax.

## Run

Use Python 3.11+ and a single instruction model with a chat template. Replace `model.gguf` with its path.

```sh
llama-server --model model.gguf --host 127.0.0.1 --port 8080
```

In another terminal, start the editor.

```sh
python3 web_server.py --model-port 8080
```

Open the printed URL. Paste text or open a UTF-8 file, enter a target language and select **Translate**. **Save** downloads Markdown. **Settings** controls sentence matching, glossary terms and masking.

## Command line

Use the CLI for requests over 512 KiB or for PDFs.

```sh
python3 translate.py input.md --target Spanish --model-port 8080 --output output.md
```

`--output` replaces the destination. Omit it to print the translation.

- **Glossary** — Pass `--glossary terms.json` with entries like `{"sun": "sol"}`. Add `--strict-glossary` to require literal matches after one retry.
- **PDF** — Install Poppler’s `pdfinfo` and `pdftotext`. Check reading order with `python3 translate.py input.pdf --extract-only`. Scans need separate OCR.
- **Server** — Each passage and its output must fit one slot. Split long paragraphs or adjust `--generation-tokens`. See `python3 translate.py --help` for other options.

## Privacy

Keep both servers on loopback. The editor has no authentication. Check model logs and review translations for missed identifiers, errors and unsafe markup.

`--redact` masks detected emails, IPs, international phone numbers and card numbers. `--redact-terms-file terms.txt` adds one term per line and enables masking. In the editor, matched pairs use masked text while the original stays visible.

Only the CLI caches translations on disk. Keep `--cache` private and change `--runtime-id` when the model or settings change. Masking disables caching.
