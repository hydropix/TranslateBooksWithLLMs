# Command Line Interface (CLI)

Complete reference for the `translate.py` command.

---

## Basic Usage

```bash
python translate.py -i input_file -o output_file
```

---

## Options

### Required

| Option | Description |
|--------|-------------|
| `-i, --input` | Input file (.txt, .epub, .srt, .pgn, .docx, .pdf). Not needed with `--resume`. |

### Output

| Option | Description | Default |
|--------|-------------|---------|
| `-o, --output` | Output file path | Auto-generated as `{original} ({target_lang}).{ext}` |

### Languages

| Option | Description | Default |
|--------|-------------|---------|
| `-sl, --source_lang` | Source language | English |
| `-tl, --target_lang` | Target language | Chinese |

### Model & Provider

| Option | Description | Default |
|--------|-------------|---------|
| `-m, --model` | Model name | qwen3:14b |
| `--provider` | ollama / openrouter / openai / gemini / mistral / deepseek / poe / nim | ollama |
| `--api_endpoint` | API URL (overrides the provider endpoints below) | http://localhost:11434/api/generate for Ollama |
| `--parallel` | Chunks translated concurrently. Only cloud providers benefit; local providers (Ollama) are forced to 1. Values > 1 drop cross-chunk context | 1 |

### API Keys

> Tip: any `--*_api_key` flag also accepts comma-separated values
> (e.g. `--gemini_api_key key1,key2,key3`) for automatic rotation on HTTP 429.
> See [API_KEY_ROTATION.md](API_KEY_ROTATION.md).

| Option | Description |
|--------|-------------|
| `--openrouter_api_key` | OpenRouter API key |
| `--openai_api_key` | OpenAI API key (cloud only — not needed for local servers) |
| `--gemini_api_key` | Google Gemini API key |
| `--mistral_api_key` | Mistral API key |
| `--deepseek_api_key` | DeepSeek API key |
| `--poe_api_key` | Poe API key — get one at [poe.com/api_key](https://poe.com/api_key) |
| `--nim_api_key` | NVIDIA NIM API key — get one at [build.nvidia.com](https://build.nvidia.com/) |

### API Endpoints

`--api_endpoint`, when given, is used as is for every provider that reads an endpoint.
Without it, the `openai` and `nim` providers use their own endpoint below, read from
`.env` like the web interface; the other cloud providers always use their fixed endpoint.

| Option | Description |
|--------|-------------|
| `--openai_api_endpoint` | Endpoint of the `openai` provider (default: `OPENAI_API_ENDPOINT` from `.env`) |
| `--nim_api_endpoint` | Endpoint of the `nim` provider (default: `NIM_API_ENDPOINT` from `.env`) |

### Prompt Options

| Option | Description |
|--------|-------------|
| `--text-cleanup` | Enable OCR/typographic cleanup (fix broken lines, spacing, punctuation) |
| `--refine` | Run a refinement pass on the translated output to polish quality and literary style (TXT, SRT, EPUB, DOCX; ignored with a warning for PDF and PGN) |
| `--refine-only` | Run ONLY a refinement pass on an already-translated file (skips the translation phase). The input file is assumed to already be in the target language. |
| `--glossary` | Path to a glossary file (.json or .csv) injected per-chunk to keep entity translations consistent |
| `--glossary-id` | ID of a glossary saved from the web interface (glossaries.db), used like `--glossary`. Cannot be combined with `--glossary` |
| `--custom-instruction` | File name, with its `.yaml`/`.yml`/`.txt` extension, of a custom instruction preset in the `Custom_Instructions` folder (managed from the web interface) |
| `--auto-glossary` | Derive a throwaway glossary from the input document with one extra LLM call before translating (no file, nothing saved). Ignored when `--glossary` or `--glossary-id` is given, or with `--refine-only`. |
| `--auto-style` | Derive style instructions from the input document with one extra LLM call before translating (no preset file, nothing saved). |

### Term Fix

| Option | Description |
|--------|-------------|
| `--fix-terms RULES` | Correct a term in an already-translated file (TXT, Markdown, SRT, EPUB, DOCX) without retranslating it. `RULES` is a `.txt` file with one `wrong\|other -> correct` rule per line (or a `.json` file). Only the sentences holding a match change; a `.term-fix.md` report listing every change is written next to the output. `-tl` names the language the file is written in. See [TERM_FIX.md](TERM_FIX.md). |
| `--fix-terms-mode` | `smart` (default): the LLM rewrites only the sentences holding a match, so the correct term is inflected and agreement fixed. `literal`: case-preserving replacement with no LLM call; `*` wildcards are refused. |
| `--fix-terms-scan` | With `--fix-terms`: count the matches per rule and print sample sentences, without writing anything or calling the LLM. A trailing `*` on a form (e.g. `Drakbrand*`) matches every word starting with it. |

`--fix-terms` does not use `--glossary`, `--glossary-id`, `--auto-glossary`, `--custom-instruction`, `--auto-style` or `--tts`. Each one is ignored with a ⚠️ warning, or rejected with exit code 2 under `--strict`, and the selected preset or glossary is not checked. `TTS_ENABLED=true` in `.env` does not trigger either.

### TTS (Text-to-Speech)

| Option | Description | Default |
|--------|-------------|---------|
| `--tts` | Generate audio from translated text using Edge-TTS | disabled |
| `--tts-voice` | TTS voice name | Auto-selected based on target language |
| `--tts-rate` | Speech rate adjustment (e.g., `+10%`, `-20%`) | +0% |
| `--tts-bitrate` | Audio bitrate (e.g., `64k`, `96k`) | 48k |
| `--tts-format` | Audio output format: `opus` or `mp3` | opus |

### Display

| Option | Description |
|--------|-------------|
| `--strict` | Exit with code 2 before translation if the CLI emits a ⚠️ notice that an option is ignored. With `--resume`, also reject a custom-instruction or glossary selection that was not stored successfully. New jobs always reject explicitly selected presets or glossaries that cannot be used. Also stops the job when the level set in `REASONING_EFFORT` cannot be applied (see [Exit Code and Resume](#exit-code-and-resume)). |
| `--no-color` | Disable colored output |

### Exit Code and Resume

The command exits with `0` only when every unit was translated and the output was written; a partial, failed, interrupted or rate-limited run exits with `1`. A run in which not a single unit could be translated (for example, every request to the model failed) is a failure, not a partial result, even though an output file holding the source text is written. A rate limit pauses the job and keeps its checkpoint; so do a partial run and a run that translated nothing, and the last line printed gives the command to continue it. The same command is printed when the job starts, and again if you stop it with Ctrl+C:

```bash
python translate.py --resume cli_1a2b3c4d
```

With `--strict`, a job also stops, with exit code `2`, as soon as the reasoning effort you set in `REASONING_EFFORT` turns out not to apply: the provider rejects it, OpenRouter does not list it for the model, or the OpenRouter catalog cannot be read. The message names the model and the level. Work already done is kept: change or clear `REASONING_EFFORT` (or drop `--strict`) and run the `--resume` command that is printed. If the job stops during `--auto-glossary` or `--auto-style`, nothing has been translated yet and no resume command is printed: run the original command again. Without `--strict`, the job continues and the ⚠️ warning says the level is not applied. The "off" value TBL sends by itself and `temperature` never stop a job.

`--resume` re-enters the phase that was running (a job paused during its `--refine` pass resumes the refinement, not the translation). API keys are never stored with the checkpoint: pass them again or keep them in `.env`.

Options typed next to `--resume` apply to the remaining work when they can change during a job: `-m`, `--provider`, `--api_endpoint`, `--openai_api_endpoint`, `--nim_api_endpoint`, `--parallel`, `--failure-report` and the API keys. Any other option (languages, output name, glossary, ...) is ignored with a ⚠️ warning, or rejected with exit code `2` under `--strict`, because the job keeps the settings it was started with.

A job already running in another terminal or in the web interface cannot be resumed a second time.

---

## Examples

### Basic Translation

```bash
# Text file (auto-generates "book (French).txt")
python translate.py -i book.txt -sl English -tl French

# Subtitles (auto-generates "movie (French).srt")
python translate.py -i movie.srt -tl French

# EPUB (auto-generates "novel (French).epub")
python translate.py -i novel.epub -tl French

# DOCX (auto-generates "report (French).docx")
python translate.py -i report.docx -tl French

# PDF (auto-generates "paper (French).pdf")
python translate.py -i paper.pdf -tl French

# Custom output filename
python translate.py -i book.txt -o my_custom_name.txt -tl French
```

PDF input must be a text PDF (scanned PDFs are rejected, there is no OCR). The output is a new, reflowed PDF that keeps headings, paragraphs, lists and images, rebuilds ruled tables as tables, and preserves paragraph colours, background boxes and the font family (serif, sans-serif, monospace), but not the original page layout or bold and colour inside a sentence; multi-column layouts are best effort. Refinement is not available for PDF yet: `--refine` is ignored with a warning and `--refine-only` exits with an error.

### With Different Providers

```bash
# Ollama (default)
python translate.py -i book.txt -o book_fr.txt -m qwen3:14b

# OpenRouter
python translate.py -i book.txt -o book_fr.txt \
    --provider openrouter \
    --openrouter_api_key sk-or-v1-xxx \
    -m anthropic/claude-sonnet-5.5

# OpenAI
python translate.py -i book.txt -o book_fr.txt \
    --provider openai \
    --openai_api_key sk-xxx \
    -m gpt-6-luna

# Gemini
python translate.py -i book.txt -o book_fr.txt \
    --provider gemini \
    --gemini_api_key xxx \
    -m gemini-3.6-flash

# Mistral
python translate.py -i book.txt -o book_fr.txt \
    --provider mistral \
    --mistral_api_key xxx \
    -m mistral-large-latest

# DeepSeek
python translate.py -i book.txt -o book_fr.txt \
    --provider deepseek \
    --deepseek_api_key xxx \
    -m deepseek-v4-pro

# Poe
python translate.py -i book.txt -o book_fr.txt \
    --provider poe \
    --poe_api_key xxx \
    -m claude-sonnet-5.5

# NVIDIA NIM
python translate.py -i book.txt -o book_fr.txt \
    --provider nim \
    --nim_api_key xxx \
    -m meta/llama-3.1-8b-instruct

# OpenAI-compatible server (llama.cpp, LM Studio, vLLM, etc.)
python translate.py -i book.txt -o book_fr.txt \
    --provider openai \
    --api_endpoint http://localhost:9931/v1/chat/completions \
    -m your-model
```

### With Prompt Options

```bash
# OCR cleanup (fix broken lines, spacing from scanned documents)
python translate.py -i scanned_book.txt -tl French --text-cleanup

# Refinement pass for higher quality literary translation
python translate.py -i novel.epub -tl French --refine

# Both options combined
python translate.py -i scanned_book.txt -tl French --text-cleanup --refine

# Auto glossary + auto style: no glossary file, no preset, derived from the
# document itself with one extra LLM call each before translation starts
python translate.py -i novel.epub -sl Chinese -tl English --auto-glossary --auto-style
```

### Fixing a Term After Translation

```bash
# rules.txt:  Drakbrännaren|Drakbrand* -> Eldsdraken
# 1. Check what matches (nothing is written, no LLM call)
python translate.py -i "book (Swedish).epub" -tl Swedish --fix-terms rules.txt --fix-terms-scan

# 2. Apply with the LLM (auto-generates "book (Swedish) (term-fix).epub" and its .term-fix.md report)
python translate.py -i "book (Swedish).epub" -tl Swedish --fix-terms rules.txt

# Literal replacement, no LLM call (list each inflected form, no '*')
python translate.py -i "book (Swedish).txt" --fix-terms exact_rules.txt --fix-terms-mode literal
```

Literal replacement keeps the casing of each occurrence (`DRAKBRÄNNAREN` becomes `ELDSDRAKEN`) but cannot inflect the new term or fix agreement. Smart mode sends only the sentences holding a match, so a small, cheap model is usually enough.

### With TTS (Text-to-Speech)

```bash
# Generate audio with auto-selected voice
python translate.py -i book.txt -tl French --tts

# Specify voice and format
python translate.py -i book.txt -tl French --tts --tts-voice fr-FR-DeniseNeural --tts-format mp3

# Adjust speech rate and quality
python translate.py -i book.txt -tl French --tts --tts-rate "+10%" --tts-bitrate 96k
```

---

## Environment Variables

Instead of passing options every time, use a `.env` file:

```bash
# Provider
LLM_PROVIDER=ollama
DEFAULT_MODEL=qwen3:14b
API_ENDPOINT=http://localhost:11434/api/generate

# API Keys (any of these accepts comma-separated values for rotation)
OPENROUTER_API_KEY=sk-or-v1-...
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...
MISTRAL_API_KEY=...
DEEPSEEK_API_KEY=...
POE_API_KEY=...
NIM_API_KEY=...

# Performance
REQUEST_TIMEOUT=900
MAX_TOKENS_PER_CHUNK=450  # Token-based chunking (default: 450 tokens)

# Languages
DEFAULT_SOURCE_LANGUAGE=English
DEFAULT_TARGET_LANGUAGE=French

# TTS
TTS_ENABLED=false
TTS_VOICE=               # Auto-selected if empty
TTS_RATE=+0%
TTS_BITRATE=48k
TTS_OUTPUT_FORMAT=opus
```

---

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Error (check console output) |
| 2 | Invalid CLI usage, an unusable explicitly selected preset/glossary on a new job, a `--strict` preflight rejection, or a job stopped by `--strict` because the chosen reasoning effort cannot be applied |
