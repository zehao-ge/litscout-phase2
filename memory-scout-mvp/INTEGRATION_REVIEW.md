# Phase 3 local integration review — December 11, 2026

Local branch: `integration/phase3-team-review`.
All four teammate branches were integrated locally with merge commits, preserving
their original history. Testing and fixes were completed before publication.
The user subsequently authorized publication and merge-commit integration into
`phase3-memory-scout-mvp`, with `main` and Phase 2 preserved. This report records
the tested implementation; GitHub PR history records publication/merge status.

## Teammate contributions retained

| PR | Owner | Reviewed head | Scope |
| --- | --- | --- | --- |
| #2 | Ye | `d8ed4cd` | Complete per-source assessment, relevance/type separation, bounded retries and 30 tests. |
| #3 | Jeen | `a8b2b73` | Inspector explanations, evidence labels and seven tests. |
| #4 | Judy | `b4f0201` | Project-aware deduplication, nonblank heading fallback and five tests. |
| #5 | Lanyi | `0f35d87` | Five retrieval tests; no retrieval implementation change was included. |

## Problems found and fixed

1. **Repeated history stopped consolidating.** The original live document test
   failed its duplicate-source assertion. Adding the exact theme to the duplicate
   key kept different projects separate but also separated repeated reports of
   one project when its conversation title changed. Consolidation now merges
   identical reports with matching or conservatively contained topic terms,
   while retaining distinct projects, source IDs and timestamps. It does not
   merge paraphrases or infer arbitrary project equivalence.
2. **A relevant negative update was discarded.** After the duplicate fix, the
   same live test failed its explicit non-adoption assertion. A fictional-only
   stage trace showed retrieval selected the update, initial assessment accepted
   it, and the subsequent one-source contrast check rejected it. The contrast
   instruction overemphasized missing lexical overlap. Its wording now requests
   a neutral semantic check and explicitly recognizes project constraints,
   rejected tools and later status updates. Unrelated-source checks and all
   existing assertions remain intact.
3. **Correct origin metadata did not ensure correct prose attribution.** Manual
   inspection of a fictional generated document found an AI recommendation
   rewritten as “The user suggested …”, despite its AI-origin label. Narrative
   instructions now use the appropriate speaker, and a deterministic English/
   Chinese check rejects this specific reversal so attributed source narration
   can be used instead. A model entailment vote cannot override this check.
4. **Inspector claim mapping bypassed preview protection.** The new mapping
   rendered untrusted headings/claims directly as Markdown. It now uses the
   existing `safe_preview()` neutralization for remote-image syntax and HTML.
   An actual Streamlit AppTest regression checks the emitted mapping text.
5. **Coverage wording overstated relevance.** Budget-excluded retrieval
   candidates include conversation context and have not all been semantically
   verified. Their label now says “matching/context candidates”.

The supplemental test file is `tests/test_integration_review.py`. Its four tests
reproduced the duplicate, attribution, Markdown-rendering and coverage-label
defects before their fixes and pass afterward. Existing tests/expected answers
were not changed. The request-audit fix was verified with the existing real
document test that had failed, not by weakening its negative-update assertion.

## Final verification on the corrected implementation

All runs use fictional ChatGPT/Claude data and disposable workspaces. User
archives and the personal workspace were not accessed. All four live scripts
ran sequentially against actual local `llama3.2:latest` through `ollama.chat()`.
Inference was not mocked. Observing fictional output/downloads does not replace
model calls.

| Check | Final result |
| --- | --- |
| Python syntax | PASS for Memory Scout implementation and test files. |
| Full unittest discovery | **134 passed**: 83 baseline + 47 teammate + 4 integration tests. |
| `tests/verify_local.py` | PASS, 22.83 s: all 165 excerpts searched; 14 facts, three themes; duplicate history, later resolution, technical details/non-adoption, edited exports and unrelated empty result. |
| `tests/verify_imports_local.py` | PASS, 20.54 s: Claude ZIP, Both / saved memories / conversations; 6 / 2 / 4 facts; attribution, excluded hidden blocks, source references and edited exports. |
| `tests/verify_multilingual_local.py` | PASS, 25.58 s: English-to-Chinese and Chinese-to-English retrieval; Chinese document searched all 165 excerpts, with 15 facts/four themes. |
| `tests/verify_workspace_local.py` | PASS, 27.23 s: combined ChatGPT/Claude ZIPs, all 172 excerpts searched, 18 facts; AI-suggestion and imported-memory assertions; save/edit/move/version/export; fresh-session reopening, evidence/history; source deletion, backup restore and clear. |
| Phase 2 protection | `main.py`, five Phase 2 LLM modules, `score.py` and `llm/utils.py` remain byte-identical to preserved Phase 2 main `f2249d9`. |

The final fictional English document was also inspected: its headings were
nonempty, every fact was represented, the later negative update was retained,
and AI advice was attributed to the AI instead of the user.

### Large-corpus check: offline retrieval only

The existing generator produced 10,494 fictional excerpts, with 240 matching/
context candidates. This separate check did **not** perform large-corpus LLM
inference and must not be described as a 10,494-record live extraction pass.

| Evidence budget (UTF-8 bytes) | Searched | Selected | Used bytes | Excluded by budget |
| ---: | ---: | ---: | ---: | ---: |
| 16,000 | 10,494 | 59 | 15,811 | 181 |
| 32,000 | 10,494 | 128 | 31,850 | 112 |
| 64,000 | 10,494 | 240 | 62,380 | 0 |

## Practical limits

- The earlier failures above are real; the passing final results follow fixes,
  not a selection of a lucky successful rerun on unchanged code.
- Small-model outputs and fact counts still vary. Grounded references and these
  tests do not mathematically guarantee semantic accuracy on arbitrary archives.
- Conservative fallbacks can retain source-language text or produce repetitive
  attribution. These runs do not prove polished prose for every research domain.
- Evidence-budget exclusions remain possible even when retrieval searches all
  records. No private full-archive reconstruction was rerun.
- This review exercised Streamlit's real native widget runtime and download
  payloads. It did not automate Chrome or operating-system save dialogs.
- No new dependencies, model substitution, context-limit increase, SQLite schema
  changes or Phase 2 changes were needed.

## Reproduce

From `memory-scout-mvp/`, with local Ollama running:

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -B -u tests/verify_local.py
.venv/bin/python -B -u tests/verify_imports_local.py
.venv/bin/python -B -u tests/verify_multilingual_local.py
.venv/bin/python -B -u tests/verify_workspace_local.py
```

Keep live runs sequential. Do not use private data as a reproduction fixture or
commit logs, generated memories, archives or SQLite files.
