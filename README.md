# Memory Scout & LitScout

**Turn research papers and AI conversation histories into knowledge you can check, keep and reuse.** LitScout finds and explains relevant arXiv papers. Memory Scout reconstructs your learning and project history from exported AI conversations, then lets you review, organize and maintain it in a local workspace.

<a href="#demo-video"><img src="https://github.com/user-attachments/assets/ef06b5f0-cc1e-4e25-bb58-42b81d6078b3" alt="Watch the complete product demo — 4 minutes 34 seconds" width="960"></a>

**[Watch the demo](https://github.com/user-attachments/assets/6a7bb02f-1a2b-418b-aaa5-f0ab3140d44b)** · 4:34 · English captions · Fictional chat data · Real local Ollama inference and arXiv results

## What you can do

| Tool | Input | Result |
| --- | --- | --- |
| **LitScout** | A research question, including speech-to-text filler words, plus optional recommended arXiv DOIs | Relevant papers ranked by fit, real titles and links, abstract-supported reading reasons, summaries, study details, plain-language explanations and DOI verification |
| **Memory Scout** | ChatGPT or Claude exports and a natural-language request in English or Chinese | A coherent, editable memory document linked to original messages, a folder-based Memory Library, document versions, persistent extraction history and portable exports |

Both tools use local **Ollama / llama3.2**. User-facing model interactions use **`ollama.chat()`**. Memory Scout never sends imported conversations to arXiv or a cloud model. LitScout uses the public arXiv API for research queries and paper metadata.

## Requirements and installation

- Python 3.11 or later; development and verification used macOS.
- [Ollama](https://ollama.com/) installed and running locally.
- An installed `llama3.2` model. If needed, run `ollama pull llama3.2`, then confirm it appears in `ollama list`.
- Internet access for initial dependency/model downloads and for LitScout's arXiv requests. Memory Scout inference and storage remain local.

Clone the completed project branch:

```bash
git clone --branch phase3-memory-scout-mvp https://github.com/zehao-ge/litscout-phase2.git
cd litscout-phase2
```

### Start Memory Scout

From the repository root:

```bash
cd memory-scout-mvp
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

Open **http://127.0.0.1:8502**. On subsequent starts, run `memory-scout-mvp/.venv/bin/python memory-scout-mvp/run.py` from the repository root. The launcher listens only on `127.0.0.1`.

### Run LitScout

From the repository root, create its separate environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py request.json --output result.json
```

The optional `--audience` argument controls the explanation audience. If the input path is omitted, the program prompts for it. LitScout retains its original JSON command-line interface.

## Memory Scout: first use

1. Choose **New extraction**. In **02 Sources**, click **Load sample data** to explicitly import fictional multilingual learning/project history, or select your own export files and click **Import files**.
2. Select the saved imports to analyze. Choose **Conversations**, **Saved memories**, or **Both** when those types are available.
3. In **01 Extraction request**, describe the knowledge you want to reconstruct. For the sample, try:

   > Summarize my Python learning progress and local expense tracker. Include completed work, decisions, unresolved problems and next goals.

4. Check **03 Local model**, then open **04 Run extraction** and click **Extract information**. Retrieval searches the entire selected corpus. Selected evidence is processed in sequential batches within the model budget.
5. Read the consolidated document. Open the **Inspector** to check original speakers, timestamps, source types and excerpts. User statements, assistant suggestions and imported saved memories remain distinguishable. Source existence is checked; semantic accuracy still needs human review.
6. Edit the Markdown and apply your edits. Expand **Save draft to Memory Library**, choose a title and destination folder, then save. Extraction results start as drafts and do not automatically become Library documents.
7. Use the Explorer to create folders/subfolders and documents. Open multiple document tabs, search existing documents, rename or move them, save updates or create a copy, and delete items through explicit controls. Nonempty folders cannot be deleted.
8. Inspect document versions, compare changes, or restore an earlier version as a new one. Export Markdown or JSON containing the latest editor text and source references. Save changes to retain them after restarting the app.
9. **Extraction History** reopens prior drafts without inference, displays coverage and processing status, compares saved results and restores requests for another extraction. **Sources** shows import statistics, warnings and original records.

### Supported imports

| Platform / source | Supported content |
| --- | --- |
| ChatGPT JSON or ZIP export | Conversation mappings, with the active branch followed to avoid mixing alternative branches |
| Claude JSON or ZIP export | Conversations and visible message text; saved memories from `memories.json` |
| Multiple JSON files | Supported sources are identified from their actual JSON structure and combined |

Account information, Project metadata, attachments, thinking blocks and tool results are not imported as user statements. Visible text is preferred without duplicating copies in different fields. Missing dates are not invented. Saved memories remain AI-generated context, not automatically verified user testimony. Unsupported or skipped content is reported.

ZIPs are inspected in memory. The importer validates paths and enforces limits on entry count, compressed/uncompressed sizes and compression ratio. It rejects unsafe paths, encrypted archives and unsupported formats. Current limits include 100 MB total, 20 MB per member, 1,000 ZIP entries, a 200:1 compression ratio and 100,000 excerpts. Excluded records and evidence-budget omissions are visible to the user.

### Local workspace and privacy

Three independent layers are persisted in SQLite:

- **Sources:** imported original records, roles, timestamps, identifiers and provenance.
- **Memory Library:** user-saved folders, editable documents, immutable document versions and evidence locators.
- **Extraction History:** requests, source selections, processing status, coverage, drafts and references.

The default location is **`~/.memory_scout/`**, outside the Git repository:

```text
~/.memory_scout/
  workspace.db
  sources/
  backups/
  exports/
  logs/
```

An explicit **Import files** action retains original uploads and parsed records locally. Set `MEMORY_SCOUT_HOME` to a directory outside the repository for a separate workspace. Operational logs exclude full messages, prompts and model responses. The database and backups are not encrypted; protect your local account and disk.

Overview provides **Workspace backup, restore & clear**. Backups contain the database and original sources. Restore validates a selected backup, preserves a pre-restore snapshot and replaces the workspace. Close other sessions first. Source deletion preserves document text and marks missing original evidence unavailable; existing backups may retain deleted source data. Clear workspace removes its local data and backups, while files already downloaded elsewhere remain. Review confirmation controls before deleting or restoring.

### Retrieval and model limits

Full-corpus bilingual retrieval is independent of the LLM context budget. The default evidence budget is 24,000 serialized UTF-8 bytes; model context is 16,384 tokens and each call has a 120-second timeout. The model does not read every matching excerpt: inspect the coverage report for selected and budget-excluded candidates. A small model can miss relevance, leave duplicates or produce awkward prose. Technical details, chronology and attribution must be reviewed before reuse.

If Ollama is unavailable, check that its service is running at `127.0.0.1:11434` and that `llama3.2` is installed. A failed call reports its stage and diagnostic information; incomplete documents are not published. During demonstration preparation, a long request failed in query translation because model JSON output was truncated; the concise example above completed successfully. These runs do not establish a statistical reliability percentage.

## LitScout: research questions and recommended papers

Create a UTF-8 file such as `request.json`:

```json
[
  {
    "question": "Umm, how can self-supervised protein language models learn representations for protein property prediction?",
    "papers": [
      "10.48550/arXiv.2007.06225",
      {"doi": "10.48550/arXiv.1706.03762"},
      "10.48550/arXiv.2101.99999"
    ]
  }
]
```

`papers` is optional and may be empty. Recommended entries may be arXiv DOI strings or objects containing a `doi` and optional title/abstract. The program builds complementary search queries, fetches real arXiv records, screens relevance and ranks the accepted papers. It aims to return at least five relevant papers and explicitly warns when fewer are found. Recommendations use the retrieved abstracts rather than invented findings.

The JSON result includes ranked papers with titles, arXiv links and reading reasons; analysis for selected papers; and `doi_checks`. A recommended paper can be **`real_and_relevant`**, **`real_but_irrelevant`**, or **`broken`** when no matching paper exists. API failures remain distinct from nonexistent citations. General publisher DOI resolution outside arXiv is not supported.

arXiv requests are sequential, rate-limited and cached, with bounded retries and backoff. A network failure or rate limit can prevent completion; do not interpret it as proof a citation is fake. Relevance and generated explanations still require review. The original CLI retains duplicated output-saving/printing blocks, so console messages can repeat; its implementation was preserved.

## Verification and demo

The 4:34 video demonstrates real application operations using fictional ChatGPT/Claude exports, including import, extraction, evidence inspection, editing, folders, saved documents, versions, exports, history and backup download. It also shows a read-only report of a real run of LitScout's original JSON workflow; that report is a video presentation of its output, not a new product web interface. Waiting time is condensed. Music is an original locally synthesized instrumental; captions explain the actions.

- **Automated regression:** 134 Memory Scout tests passed on the integrated implementation. These are not a measured user-success rate.
- **Live local inference:** four sequential fictional-data acceptance scripts passed for document reconstruction, imports, multilingual retrieval and workspace operations. They use real Ollama and Streamlit widgets; inference is not mocked.
- **Browser demonstration:** all 172 selected excerpts were searched; 21 evidence excerpts produced 19 consolidated facts. Reviewed edits survived saving, version restoration and JSON/Markdown downloads. A fresh browser load reopened the saved document.
- **Live LitScout run:** the demo request returned seven ranked papers, analyzed five and classified the three supplied DOIs as relevant, unrelated and nonexistent. The real arXiv/Ollama run completed in 126.5 seconds. This is one live case, not a claim that all ten evaluation scenarios passed.

Run Memory Scout checks from `memory-scout-mvp/` with its environment active and Ollama running. Live scripts should run sequentially:

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -B tests/verify_local.py
.venv/bin/python -B tests/verify_imports_local.py
.venv/bin/python -B tests/verify_multilingual_local.py
.venv/bin/python -B tests/verify_workspace_local.py
```

See [integration verification and remaining limitations](memory-scout-mvp/INTEGRATION_REVIEW.md) for detailed evidence and [Memory Scout technical documentation](memory-scout-mvp/README.md) for storage, import security and diagnostics. Private archives, workspaces, caches and generated personal documents must stay out of Git.

## Demo video

https://github.com/user-attachments/assets/6a7bb02f-1a2b-418b-aaa5-f0ab3140d44b

## Repository layout

```text
main.py                  LitScout JSON entry point
arxiv_api.py             Real paper retrieval and DOI lookup
llm/                     Literature search, screening and paper analysis
score.py, data/           Original module grading utilities and cases
memory-scout-mvp/         Streamlit workspace, import/extraction engine and SQLite persistence
memory-scout-mvp/tests/   Fictional fixtures, regression tests and live acceptance scripts
```

The two applications share the goal of selecting useful information and checking it against original evidence. They have separate entry points and environments; Memory Scout's private sources stay local.
