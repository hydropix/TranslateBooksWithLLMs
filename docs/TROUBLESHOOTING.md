# Troubleshooting Guide

Solutions to common problems with TranslateBookWithLLM.

---

## Table of Contents

- [Connection Issues](#connection-issues)
- [Model Issues](#model-issues)
- [Context Length Configuration](#context-length-configuration)
- [Performance Issues](#performance-issues)
- [Thinking Models](#thinking-models)
- [EPUB Issues](#epub-issues)
- [TXT Issues](#txt-issues)
- [SRT Issues](#srt-issues)
- [PDF Issues](#pdf-issues)
- [DOCX Issues](#docx-issues)
- [Style Preset Issues](#style-preset-issues)
- [Web Interface Issues](#web-interface-issues)
- [Configuration Issues](#configuration-issues)
- [Language Detection Issues](#language-detection-issues)
- [Checkpoint & Resume Issues](#checkpoint--resume-issues)
- [Quick Reference](#quick-reference)
- [Debugging](#debugging)
- [Getting Help](#getting-help)

---

## Connection Issues

### "Connection refused" / "Cannot connect to Ollama"

**Cause**: Ollama is not running or unreachable.

**Solutions**:
1. Check Ollama icon in system tray
2. Test connection: `curl http://localhost:11434/api/tags`
3. Restart Ollama from Start Menu
4. Check firewall (allow port 11434)
5. Verify endpoint in `.env`: `API_ENDPOINT=http://localhost:11434/api/generate`

### "Invalid API key" (cloud providers)

**Cause**: Wrong, expired, or missing API key.

**Solutions**:
1. Verify key is copied correctly (no extra spaces)
2. Check key is active on provider's website
3. Verify you have credits/quota remaining
4. Check the correct environment variable is set:
   - Gemini: `GEMINI_API_KEY`
   - OpenAI: `OPENAI_API_KEY`
   - OpenRouter: `OPENROUTER_API_KEY`
   - Mistral: `MISTRAL_API_KEY`
   - DeepSeek: `DEEPSEEK_API_KEY`
   - Poe: `POE_API_KEY`
   - NVIDIA NIM: `NIM_API_KEY`

### "Rate limit exceeded"

**Cause**: Too many requests to the API.

**Solutions**:
1. Wait a few minutes before retrying
2. The system will automatically retry with exponential backoff
3. Consider using a local model (Ollama) for large files
4. Check your API plan limits

---

## Model Issues

### "Model not found"

**Cause**: Model not downloaded or wrong name.

**Solutions**:
1. List installed models: `ollama list`
2. Download missing model: `ollama pull model-name`
3. Check exact model name (case-sensitive)
4. For cloud providers, verify the model ID is correct

### "Context length exceeded"

**Cause**: Chunk is too large for model's context window.

**Solutions**:
1. Reduce chunk size: `MAX_TOKENS_PER_CHUNK=200` (default: 450 — see [src/config.py](../src/config.py))
2. Increase context window: `OLLAMA_NUM_CTX=8192`
3. Enable adaptive context: `AUTO_ADJUST_CONTEXT=true` (default)
4. Use a model with larger context window

**Formula**: `required_context = prompt_tokens + (MAX_TOKENS_PER_CHUNK * 2) + 50`

**See also**: [Context Length Configuration](#context-length-configuration) to find your model's real limit.

### "Out of memory" / OOM errors

**Cause**: Not enough RAM/VRAM for the model.

**Solutions**:
1. Use a smaller model (8B instead of 14B)
2. Reduce context window: `OLLAMA_NUM_CTX=2048`
3. Close other applications
4. Try a cloud provider (OpenRouter, Gemini, OpenAI)

---

## Context Length Configuration

### "How do I set the context length?"

**Cause**: The context window belongs to the model server, not to TBL. Ollama and LM Studio decide how many tokens a loaded model can hold; TBL can only stay inside that budget, or ask Ollama for a bigger one. It cannot raise the limit of an OpenAI-compatible server such as LM Studio.

**Symptoms of a context window that is too small**: output truncated mid-chunk, the same sentence repeated until the response ends, or chunks left in the source language.

**Step 1 — check the model's real context window**

- **Ollama**: `ollama show <model>` prints the model's details, including its context length. Use `ollama list` to get the exact model name.
- **LM Studio**: the context length is a *load setting* of the model, chosen in the app before or when the model is loaded. Check the value there and reload the model if it needs to be larger.

An advertised context length is only an upper bound - a server can load the model with less.

**Step 2 — set the two TBL settings in `.env`**

| Setting | Default | Effect |
|---------|---------|--------|
| `MAX_TOKENS_PER_CHUNK` | `450` (`src/config.py`) | Hard token limit for the source text of one chunk. Editable in the web UI under Settings; values are floored at `MIN_CHUNK_SIZE_TOKENS` (50) with no upper bound. |
| `OLLAMA_NUM_CTX` | `4096` (`src/config.py`) | Context window requested from Ollama (`num_ctx`). **Ollama only** - other providers ignore it. |

**Formula**: `required_context = prompt_tokens + (MAX_TOKENS_PER_CHUNK * 2) + 50`, where `prompt_tokens` is roughly 500 (instructions) plus `MAX_TOKENS_PER_CHUNK` (source text), and the response buffer is doubled because a translation can be up to twice as long as its source.

| `MAX_TOKENS_PER_CHUNK` | Context needed |
|------------------------|----------------|
| 450 (default) | ~2048 |
| 700 | ~4096 |
| 800 | ~4096 |
| 1600 | ~8192 |

There is no hard ceiling on `MAX_TOKENS_PER_CHUNK`. Large-context cloud models (Gemini, GPT, Claude) will not run out of window at any realistic value; the practical limit is translation quality, since a model asked to translate a very long passage is more likely to condense or skip parts of it, and a failed chunk is retried in full.

**Solutions**:
1. **Ollama**: raise `OLLAMA_NUM_CTX` to at least the value the formula gives, or lower `MAX_TOKENS_PER_CHUNK` until it fits the model you already load.
2. **LM Studio, llama.cpp, vLLM and other OpenAI-compatible servers**: `OLLAMA_NUM_CTX` has no effect. Raise the context in the server's own load settings, or lower `MAX_TOKENS_PER_CHUNK` to fit what the server allocates.
3. Leave `AUTO_ADJUST_CONTEXT=true` (default, Ollama only): the runtime starts at `ADAPTIVE_CONTEXT_INITIAL` (2048) and grows by `ADAPTIVE_CONTEXT_STEP` (2048) when a prompt would not fit, instead of allocating `OLLAMA_NUM_CTX` upfront.
4. Remember that context costs memory - see ["Out of memory" / OOM errors](#out-of-memory--oom-errors) if raising it destabilizes the server.

---

## Performance Issues

### "Request timeout"

**Cause**: Request taking too long.

**Solutions**:
1. Increase timeout: `REQUEST_TIMEOUT=1800` (30 min, default: 300)
2. Reduce chunk size: `MAX_TOKENS_PER_CHUNK=200`
3. Try a smaller/faster model
4. Try a cloud provider

### Model enters repetition loop

**Symptoms**: Model repeats the same phrase endlessly (e.g., "I'm not sure. I'm not sure...")

**Cause**: Context window exceeded, model confusion, or thinking model issues.

**Solutions**:
1. The system automatically detects repetition loops and will retry
2. Increase context window: `OLLAMA_NUM_CTX=8192`
3. Reduce chunk size for simpler content
4. Use a different model
5. For thinking models, see [Thinking Models](#thinking-models) section

**Detection thresholds** (configurable):
- Standard models: 10 repetitions (`REPETITION_MIN_COUNT`)
- Thinking models: 15 repetitions (`REPETITION_MIN_COUNT_THINKING`)

---

## Thinking Models

### What are thinking models?

Some models (DeepSeek R1, Qwen3, QwQ, etc.) produce internal reasoning within `<think>` tags before responding. This is normal behavior.

### Classifications

| Type | Models | Behavior |
|------|--------|----------|
| **Controllable** | qwen3:8b, qwen3:14b, qwen3:4b | Can disable thinking with `think=false` |
| **Uncontrollable** | qwen3:30b, deepseek-r1, qwq, marco-o1, phi4-reasoning | Always thinks, cannot be disabled |
| **Standard** | Most other models | No thinking capability |

### "Thinking model produces very long responses"

**Cause**: Uncontrollable thinking models always include reasoning.

**Solutions**:
1. This is expected behavior - the system filters out `<think>` content
2. Use a controllable thinking model (qwen3:8b, qwen3:14b)
3. Use a standard (non-thinking) model
4. Increase context for thinking models: `ADAPTIVE_CONTEXT_INITIAL_THINKING=6144`

### "Model not detected as thinking model"

**Cause**: Model not in known lists or auto-detection failed.

**Solutions**:
1. Enable debug mode to see detection logs: `DEBUG_MODE=true`
2. The system auto-detects thinking behavior at runtime
3. Check if model name matches known patterns in `src/config.py`

---

## EPUB Issues

### "EPUB won't open" / "Invalid EPUB"

**Cause**: Reader rejects the EPUB format.

**Solutions**:
1. Test with Calibre (most permissive reader)
2. Validate EPUB: [validator.idpf.org](http://validator.idpf.org/)
3. Try a larger model (better at preserving structure)
4. Enable debug mode to see parsing errors

### "Placeholders visible in text" (`[id0]`, `[id1]`)

**Cause**: Model did not preserve placeholders during translation.

**Note**: The placeholder format is now `[id0]`, `[id1]`, etc. (not `⟦TAG0⟧`).

**Solutions**:
1. The system has a 3-phase fallback that handles most cases automatically:
   - **Phase 1**: Normal translation with placeholder preservation
   - **Phase 2**: Token alignment to reinsert missing placeholders
   - **Phase 3**: Proportional fallback based on position
2. If there are many formatting errors in the output file, use a more capable LLM
3. Enable adaptive context: `AUTO_ADJUST_CONTEXT=true`

### "Formatting lost" (bold, italic, styles)

**Cause**: Style tags not properly preserved.

**Solutions**:
1. The 3-phase fallback system handles this automatically
2. Try a larger model for better HTML handling
3. Enable debug mode to see tag preservation details

---

## TXT Issues

### "Part of the book is missing from the translation"

**Cause**: A chunk came back shorter than its source. The model hit its output token limit, or skipped or summarized a passage.

**What the app does now**:
1. Chinese and Japanese text is split on full-width punctuation (`。！？`), and files with one paragraph per line (no blank lines) are split line by line, so no chunk goes past `MAX_TOKENS_PER_CHUNK`
2. A response the provider marks as stopped at the output limit (`finish_reason: length`) fails the chunk instead of being saved half-translated
3. A translation with fewer tokens than `MIN_TRANSLATION_LENGTH_RATIO` (default `0.25`) times the source is retried, then the chunk is marked failed. The job ends `partial` and can be resumed
4. A failed chunk keeps its source text in the output, so a gap is always visible

**Solutions**:
1. Resume the job to retry the failed chunks
2. For reasoning models, disable reasoning so it does not use up the output budget
3. Lower `MAX_TOKENS_PER_CHUNK` if the model often stops early

### "Was this odd word in the model's output?"

Set `SAVE_RAW_LLM_RESPONSES=true` in `.env`. Each raw model response of a TXT or SRT job, before tag extraction, is then appended to `data/raw_responses/<translation_id>.jsonl`, with the chunk index, attempt number, token counts and finish reason. The TXT pipeline writes the extracted text as is, with no post-processing, so a word found in the raw response came from the model.

The per-chunk source and extracted translation are also kept in `data/jobs.db` (`checkpoint_chunks` table).

---

### "This file is not in UTF-8. It was read as ..."

Applies to TXT, Markdown and SRT files, common with old subtitles.

**Cause**: The file uses an older encoding (Windows, DOS, Shift-JIS, Big5...) and does not say which one. The most likely encoding is guessed from the text. The guess is reliable from about ten lines; on one or two lines it can be wrong.

**Solution**: Open the file in a text editor. If accents or letters look wrong in the translation, reopen the source with the right encoding, save it as UTF-8, then translate it again.

## SRT Issues

### "Timing desynchronized"

**Cause**: Subtitle timing metadata corrupted.

**Solutions**:
1. SRT uses fixed-count grouping: every block contains exactly `SRT_LINES_PER_BLOCK` subtitles (default 10), shared by translate and refine
2. Tune via `SRT_LINES_PER_BLOCK=10` in `.env` — lower for tiny models (e.g. 5 for 4B params), higher for big-context models
3. Try a smaller block size for better timing preservation

### "Subtitle numbers wrong"

**Cause**: Subtitle index corruption during translation.

**Solutions**:
1. The system preserves subtitle structure automatically
2. Try a larger model with better instruction-following
3. Reduce `SRT_LINES_PER_BLOCK` for simpler chunks

---

## PDF Issues

### "This PDF has no extractable text layer"

**Cause**: The PDF is a scan (its pages are images). OCR is not supported.

**Solution**: Run the file through an OCR tool (for example `ocrmypdf`) to add a text layer, then translate the OCR'd PDF.

### "This PDF is password-protected"

**Solution**: Open it with its password, save an unprotected copy, and translate that copy.

### "The translated PDF does not look like the original"

**Cause**: PDF output is a new, reflowed document, not an in-place translation. Headings, paragraphs, lists, images, ruled tables, paragraph colours, background boxes and the font family (serif, sans-serif, monospace) are kept. The original page positions, multi-column layouts, bold or colour inside a sentence, borderless tables and merged table cells are not reproduced.

**Solutions**:
1. If a table came out as plain paragraphs, it probably has no ruling lines: this is a known limit.
2. If you need the exact original layout, translate the source document (DOCX, EPUB) instead of its PDF export.

---

## DOCX Issues

### "The header or footer is still in the source language"

**Cause**: In the default mode the translated DOCX is a rebuilt document. Headings, paragraphs, bold, italic and underline, lists, tables (merged cells included), images, equations and hyperlinks in body paragraphs (link target kept, link text translated) are carried over; a link inside a heading, list item or table cell keeps its text but not its target. Headers and footers are copied from the source unchanged, page-number fields and images included, but their text is not translated. Only the first section's headers and footers are kept, and section breaks are not reproduced.

**Solution**: Edit the header and footer text in the translated document by hand. Plain Text Mode keeps neither headers nor footers.

---

## Style Preset Issues

| Symptom | Cause / fix |
|---|---|
| Extraction returns 0 rules | Raise **Total chars**, try more **Samples**, or the sampled passages may simply be too uniform to yield distinguishable style traits. See [docs/STYLE_EXTRACTION.md](STYLE_EXTRACTION.md#sampling-reference). |
| Preset not in the style dropdown | The filename must end in `.yaml`, `.yml`, or (legacy) `.txt` — other extensions are skipped when the list is built. If it has the right extension and still doesn't show up, check the server log for a YAML parse error. |
| Preset has no visible effect | Confirm the phase: a preset with only `translation` set does nothing during a refine-only run, and one with only `refinement` set does nothing during a translation-only run. Check the "Phases" column (`T`, `R`, `T+R`) in the Styles tab. |

See [docs/STYLE_EXTRACTION.md](STYLE_EXTRACTION.md) for the full guide.

---

## Web Interface Issues

### "Port already in use"

**Cause**: Port 5000 is used by another application.

**Solutions**:
1. Find what's using it:
   - Windows: `netstat -an | find "5000"`
   - Mac/Linux: `lsof -i :5000`
2. Change port in `.env`: `PORT=8080`
3. Kill the other process

### "File upload fails"

**Cause**: File too large or wrong format.

**Solutions**:
1. Check file format: `.txt`, `.epub`, `.srt`, `.docx`, `.pdf`
2. Check file size limits
3. Try a smaller file first
4. Check directory permissions: `data/uploads/` must be writable

### "WebSocket connection fails" / "No real-time updates"

**Cause**: Network issue, CORS, or proxy problem.

**Solutions**:
1. Check browser console for WebSocket errors
2. Verify `HOST=127.0.0.1` or `HOST=0.0.0.0` in `.env`
3. Check firewall allows WebSocket connections
4. Try a different browser
5. Disable proxy/VPN temporarily

### "Forbidden: the Host header of this request is not allowed" (HTTP 403)

**Cause**: DNS-rebinding protection. With `HOST=127.0.0.1` (the default) the server only answers requests addressed to `localhost`, `127.0.0.1` or `[::1]`. With `HOST=0.0.0.0` (Docker, LAN access) it also answers private addresses and local-network names (`nas`, `*.local`, `*.lan`, ...), but not a public domain name. A reverse proxy with a public name, a custom domain or a hosts-file alias sends another name. The server log shows the rejected `Host`.

**Solution**: add that name to `ALLOWED_HOSTS` in `.env` (comma-separated, optional port), for example `ALLOWED_HOSTS=translate.example.com`, then restart. If `ALLOWED_HOSTS` is set together with `HOST=0.0.0.0`, LAN clients must use one of the listed names too.

---

## Configuration Issues

### ".env file not found" warning

**Cause**: Missing `.env` file on first run.

**Solutions**:
1. Copy template: `cp .env.example .env` (or `copy` on Windows)
2. Edit with your configuration
3. Restart application
4. The system will prompt you with a 5-second grace period on first run

### "DEBUG_MODE not working"

**Cause**: Environment variable not loaded.

**Solutions**:
1. Set in `.env`: `DEBUG_MODE=true`
2. Set before running: `export DEBUG_MODE=true` (Mac/Linux) or `set DEBUG_MODE=true` (Windows)
3. Verify `.env` is in the working directory
4. Restart the application

### "Provider not recognized"

**Cause**: Invalid provider name in configuration.

**Valid providers**: `ollama`, `gemini`, `openai`, `openrouter`, `mistral`, `deepseek`, `poe`, `nim`

**Solutions**:
1. Check spelling in `.env`: `LLM_PROVIDER=ollama`
2. Provider names are case-insensitive
3. For Gemini models with Ollama, the system auto-switches if model starts with "gemini"

---

## Language Detection Issues

### "Wrong source language detected"

**Cause**: Too short text, mixed languages, or ambiguous content.

**Solutions**:
1. Use file with at least 50+ characters of text
2. Explicitly specify source language:
   - CLI: `-sl English`
   - Web: Select in dropdown
3. Ensure file content is primarily in one language
4. Detection confidence threshold is 70% for auto-fill

### "Language not supported"

**Cause**: Language not in the 40+ supported languages.

**Solutions**:
1. Check supported languages in `src/utils/language_detector.py`
2. Use ISO 639-1 language codes or full language names
3. For rare languages, specify manually instead of auto-detect

---

## Checkpoint & Resume Issues

### "Cannot resume translation"

**Cause**: Checkpoint data corrupted or session mismatch.

**Solutions**:
1. Check database exists: `data/jobs.db`
2. Verify uploaded file exists: `data/uploads/{job_id}/`
3. Start a new translation if checkpoint is corrupted
4. Check logs for specific checkpoint errors

### "Progress lost after restart"

**Cause**: Translation was interrupted before checkpoint was saved.

**Solutions**:
1. Checkpoints are saved periodically during translation
2. Very short translations may not have checkpoints
3. For long translations, progress should be preserved
4. Ensure `data/` directory is writable

---

## Quick Reference

| Problem | Quick Fix |
|---------|-----------|
| Ollama not connecting | Restart Ollama |
| Model not found | `ollama pull model-name` |
| Context exceeded | `MAX_TOKENS_PER_CHUNK=200` |
| Timeouts | `REQUEST_TIMEOUT=1800` |
| Out of memory | Try smaller model |
| Repetition loop | Increase `OLLAMA_NUM_CTX` |
| EPUB broken | Try larger model |
| Placeholders visible | System auto-recovers (3-phase fallback) |
| Thinking model slow | Use controllable model (qwen3:14b) |
| Port in use | Set `PORT=8080` in .env |
| No debug logs | Set `DEBUG_MODE=true` in .env |

---

## Debugging

### Enable Debug Mode

Set in `.env`:
```
DEBUG_MODE=true
```

This enables:
- Verbose configuration logging
- API request/response details
- Model detection logs
- Context window calculations
- Token counting details
- Tag preservation logs

### Log Types

The system uses structured logging with types:
- `TRANSLATION_START` - Translation job started
- `TRANSLATION_PROGRESS` - Progress updates
- `TRANSLATION_COMPLETE` - Job finished
- `ERROR` - Error occurred
- `WARNING` - Non-fatal issues
- `DEBUG` - Detailed debug info

### Key Debug Points

1. **Model Detection**: Look for "Testing thinking behavior"
2. **Context Calculation**: Context size detection logs
3. **Chunking**: Token count per chunk
4. **API Calls**: Request/response logging
5. **Error Recovery**: Retry attempts and strategies

---

## Getting Help

1. **Check this guide** for common solutions
2. **Enable debug mode** (`DEBUG_MODE=true`) for detailed logs
3. **Test with a small file** first to isolate issues
4. **Review console/terminal logs** for error messages
5. **Open an issue**: [GitHub Issues](https://github.com/hydropix/TranslateBookWithLLM/issues)

### When reporting issues, include:

- Operating system
- Python version
- LLM provider and model used
- Error message (full traceback if available)
- File type (EPUB, DOCX, PDF, TXT, SRT)
- Relevant `.env` settings (without API keys)
- Debug logs if available
