This script automatically removes personal information from interview transcripts.
How it works, step by step

1. reads a plain text interview transcript. The script processes the text line-by-line
   • It automatically splits large files into safe-sized sections
   • Even very large or poorly formatted transcripts are handled reliably

2. uses python and regex to find and redact with placeholder any instances of obvious PII, such as Email addresses, phone numbers, Social Security numbers, Dates of birth; placeholders like [[EMAIL]] or [[PHONE]]
3. Uses a free NLP library called Stanza for a more semantic find and redact.
   \*\*No costs yet incurred.
4. LLM audit pass as a final check for any missed or leaked PII (requires `OPENAI_API_KEY`).

5. Outputs each sentence as JSON to the `out/` directory. Flagged sentences (where LLM found leaked PII) are logged separately.

- Very low cost pipeline with minimal LLM output token costs.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)

## Installation

Install uv if you haven't already:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository and install dependencies:

```bash
git clone <repository-url>
cd invisible
uv sync
```

## Usage

Run the PII redaction script:

```bash
export OPENAI_API_KEY="your-api-key"
uv run redact_pii.py transcript.txt
```

The pipeline automatically:
- Runs regex + Stanza NER + LLM audit
- Outputs redacted text to stdout (or `-o out/` for file output)
- Writes `out/{name}_sentences.json` with all sentences
- Writes `out/{name}_flagged.json` with LLM-flagged sentences

### CLI Options

| Option | Description |
|--------|-------------|
| `-o, --output-dir DIR` | Output directory for redacted files |
| `--regex-only` | Use only regex-based redaction (fastest, no NER) |
| `--consistent-ids` | Use consistent entity placeholders (e.g., `[[NAME_1]]`) |
| `--gpu` | Use GPU for Stanza NER |

## Dependencies

- openai
- stanza

## Development

Add new dependencies:

```bash
uv add stanza openai
```

Remove dependencies:

```bash
uv remove <package-name>
```

Update dependencies:

```bash
uv sync --upgrade
```
