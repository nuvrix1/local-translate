# Local Translate

Translate UTF-8 documents through a local llama.cpp server. Use the streaming editor to review sentences side by side or the command line to process a file. Both clients protect code, paired math, link destinations and common Markdown structures. Supported Mermaid flowchart and sequence labels can be translated while preserving graph syntax.

## Run

Use Python 3.11 or newer. The clients use the Python standard library. Install llama.cpp separately and supply a compatible instruction model with a chat template. In a terminal, set `MODEL_PATH` to the path to your model and `MODEL_PORT` to an available port.

```sh
llama-server --model "$MODEL_PATH" --host 127.0.0.1 --port "$MODEL_PORT"
```

This client expects a single loaded model and the native endpoints `/props`, `/v1/models`, `/apply-template`, `/tokenize` and `/completion`. Check that your server reports a per-slot context size, supports streaming completions and includes the stop reason and truncation flag.

### Editor

In another terminal, set `MODEL_PORT` to the same value and run

```sh
python3 web_server.py --model-port "$MODEL_PORT"
```

Open the loopback URL printed by the command. Enter the target language name or code. Leave the source blank to let the model infer it. Use **Open file** for UTF-8 text or Markdown, then **Translate**. **Save** downloads Markdown after validation. The editor accepts JSON requests up to 512 KiB. Use the CLI for larger files.

Open **Settings** to match sentences, enter a glossary or mask sensitive terms. When masking is enabled, the source in matched pairs also uses masked text. The original editor retains the input.

### Command line

Set `TARGET` to a language name or code supported by the model. Run the command in a directory containing the scripts and replace the input and output paths as needed.

```sh
python3 translate.py input.md --target "$TARGET" --model-port "$MODEL_PORT" --output output.md
```

The CLI writes to standard output if you omit `--output`. A successful translation replaces the specified output file. Use `--source` to specify the source language. See `python3 translate.py --help` for additional options.

- Pass `--glossary terms.json` with a JSON object mapping source terms to translations. Use `--strict-glossary` to retry missing literal matches once and reject a result that still omits them. Review inflected terms and partial matches.
- Pass `--context-file reference.txt` to give the model additional text for reference.
- Use `--workers` to request up to four concurrent passages. The server must expose at least that many slots. Each passage and its output allowance must fit in one slot. Adjust `--generation-tokens` or split large paragraphs if necessary.
- For PDFs with embedded text, install Poppler's `pdfinfo` and `pdftotext`. Run `python3 translate.py input.pdf --extract-only --output input.md` to review reading order before translating. Apply OCR to image-only pages separately. Output is plain text or Markdown.

## Data handling

Both clients connect directly to 127.0.0.1. Use a trusted model server and review its logging and retention settings. The local editor has no authentication and is intended for a single user. Keep both servers on loopback.

Use `--redact` to mask recognized email addresses, IP addresses, international phone numbers and card numbers before model requests. Add `--redact-terms-file terms.txt` to mask specified terms, one per line. These checks can miss identifiers or mask unrelated text. Review documents, glossaries, model output and filenames before sharing. Format checks cannot verify accuracy or prevent generated text from adding unsafe markup.

The editor keeps no disk cache. CLI disk caching requires both `--cache` and `--runtime-id`. A cache stores translated text in SQLite. Use a private location and change the runtime ID whenever the model or its configuration changes. Redaction disables the CLI cache. Keep any documents, weights, configuration and output outside the source tree.
