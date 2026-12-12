"""Existing extraction and review workflow, integrated with persistent history."""
import os

import streamlit as st

from import_state import activate_files, clear_results as clear_state_results, invalidate_input
from extraction import ModelError, ModelCallError, local_models, preferred_model
from memory_pipeline import build_memory, export_memory_json, export_memory_markdown, safe_preview
from sample_history import export_bytes
from ui_sections import collapsible_section



def clear_results():
    clear_state_results(st.session_state)


def upload_changed():
    invalidate_input(st.session_state)


def scope_changed():
    clear_results()
    st.session_state.pop("allow_partial", None)


def show_source(record):
    with st.expander("View original source", expanded=False):
        for source in record["sources"]:
            st.text(source["conversation_title"])
            st.text(f"Platform: {source['platform']} · Type: {source['source_type']}\n"
                    f"Original speaker: {source['role']} · Source time: {source['message_time'] or 'Not available'}")
            if source["source_type"] == "saved_memory":
                st.warning("AI-generated saved memory — not a verified original user statement.")
            st.caption("Saved-memory update time, not an original message date." if source["source_type"] == "saved_memory"
                       else "Message time is from export metadata, not an inferred event date.")
            st.write("Original excerpt")
            st.text(source["excerpt"])
            st.write("Full original message")
            st.text(source["message_text"])
            st.text(f"Source ID: {source['source_id']}\nConversation / memory ID: {source['conversation_id']}\n"
                    f"Node ID: {source['node_id']}\nMessage ID: {source['message_id']}")
            for reference in source["evidence_references"]:
                st.text(f"File: {reference['source_filename']}\nRecord ID: {reference['record_id']}\n"
                        f"JSON location: {reference['record_path']}")


def render(workspace, workspace_options=None):
    request_content, request_summary = collapsible_section("01 Extraction request", "request", expanded=True)
    with request_content:
        if "extraction_request" not in st.session_state:
            st.session_state.extraction_request = "Reconstruct my Python learning and local expense tracker history: completed work, challenges, decisions, technical constraints, later updates, and next goals."
        request = st.text_area("Describe what you want to extract", key="extraction_request", height=440, max_chars=4000,
            help="One-time extraction, not a chat. Up to 4,000 UTF-8 bytes (about 1,300 Chinese characters).")
        st.caption("Write your request in English or Chinese. Select sources below, then run the extraction.")
    request_summary.caption(f"{len(request):,} characters · English or Chinese" if request.strip() else "No extraction request entered")
    source_content, source_summary = collapsible_section("02 Sources", "sources")
    with source_content:
        st.caption("Import files explicitly stores parsed evidence and original uploads in your local workspace. Nothing is uploaded to a cloud service.")
        uploaded = st.file_uploader("Choose ZIP export or JSON files", type=["json", "zip"],
                                    accept_multiple_files=True, on_change=upload_changed,
                                    key=f"upload_{st.session_state.get('upload_revision', 0)}")
        with st.expander("Import limits", expanded=False):
            st.caption("Up to 100 MB per selection; JSON / uncompressed entries up to 20 MB each. "
                   "ZIP: at most 1,000 entries, 100 MB uncompressed, maximum 200:1 compression ratio. "
                   "Individual text records over 100,000 characters are skipped with a reason. "
                   "Attachments, account details and Project metadata are not imported.")
        left, right = st.columns(2)
        if left.button("Import files", disabled=not uploaded, width="stretch"):
            # Check declared upload sizes before making copies of large selections.
            if sum(file.size for file in uploaded) > 100 * 1024 * 1024:
                invalidate_input(st.session_state)
                st.session_state.import_error = "Selection exceeds the 100 MB upload limit. Choose a smaller export."
            else:
                with st.spinner("Inspecting export files locally…"):
                    if activate_files(st.session_state, [(file.name, file.getvalue()) for file in uploaded]):
                        identifier = workspace.import_dataset(st.session_state.dataset, [(file.name, file.getvalue()) for file in uploaded],
                            name=", ".join(file.name for file in uploaded)[:200])
                        st.session_state.dataset_source_ids = [identifier]
                        st.session_state.dataset = workspace.dataset([identifier])
                        st.success("Export imported. Review the detected sources below.")
        if right.button("Load sample data", width="stretch"):
            if activate_files(st.session_state, [("fictional-history.json", export_bytes())], "Fictional multilingual history"):
                identifier = workspace.import_dataset(st.session_state.dataset, name="Fictional sample history")
                st.session_state.dataset_source_ids = [identifier]
                st.session_state.dataset = workspace.dataset([identifier])
                st.success("Fictional sample loaded into your local workspace. No private data is needed.")

        available = workspace.imports()
        if available:
            labels = {item["id"]: item["name"] + " · " + item["created_at"][:19] + " · " + item["id"][:6] for item in available}
            source_selection = st.multiselect("Workspace sources", list(labels), format_func=labels.get, key="extract_source_selection")
            if st.button("Use selected sources", disabled=not source_selection):
                clear_results()
                st.session_state.dataset = workspace.dataset(source_selection)
                st.session_state.dataset_source_ids = source_selection
                st.session_state.dataset_name = "Selected workspace sources"
                st.session_state.pop("source_scope", None)
                st.rerun()
        dataset = st.session_state.get("dataset")
        if dataset:
            st.caption(f"{dataset.conversations} conversations · {dataset.messages} messages · {dataset.memories} saved memories · {', '.join(dataset.platforms)}")
            for item in workspace.imports():
                if item["id"] in st.session_state.get("dataset_source_ids", []):
                    from archive_view import render_structure
                    render_structure(workspace, item)
            with st.expander("Import warnings & skipped records", expanded=False):
                for skipped in dataset.skipped_files:
                    st.text("Skipped: " + skipped["filename"] + " — " + skipped["reason"])
                for note in dataset.notes:
                    st.text(note)
            scopes = []
            if "conversation" in dataset.source_types:
                scopes.append("Conversations only")
            if "saved_memory" in dataset.source_types:
                scopes.append("Saved memories only")
            if len(scopes) == 2:
                scopes.insert(0, "Both")
            scope = st.radio("Sources to extract from", scopes, key="source_scope", on_change=scope_changed)
            selected_sources = [s for s in dataset.sources if scope == "Both" or
                                s.source_type == ("conversation" if scope == "Conversations only" else "saved_memory")]
            if st.button("Clear session data"):
                invalidate_input(st.session_state)
                st.session_state.upload_revision = st.session_state.get("upload_revision", 0) + 1
                st.rerun()

    if st.session_state.get("import_error"):
        st.error("Import failed. Extraction is disabled until a valid export or sample is loaded.")
        st.text(st.session_state.import_error)
    model_content, model_summary = collapsible_section("03 Local model", "model")
    with model_content:
        if "models" not in st.session_state or st.button("Refresh local models"):
            try:
                st.session_state.models = local_models()
                st.session_state.model_error = None
            except ModelError as error:
                st.session_state.models = []
                st.session_state.model_error = str(error)
        names = st.session_state.get("models", [])
        preferred = preferred_model(names)
        model = st.selectbox("Installed local model", names,
                             index=names.index(preferred) if preferred in names else None,
                             placeholder="Choose an installed local model")
        if st.session_state.get("model_error"):
            st.error(st.session_state.model_error)
        elif not names:
            st.warning("No local text model found. Install a local model in Ollama, then refresh.")
        elif preferred is None and os.environ.get("MEMORY_SCOUT_MODEL"):
            st.warning("MEMORY_SCOUT_MODEL is not installed. Choose an available model explicitly.")
        budget = st.number_input("Model evidence context budget (UTF-8 bytes)", min_value=8000,
                                 max_value=120000, value=24000, step=8000)
        st.caption("Retrieval always searches all imported sources in the selected scope. This budget limits only "
                   "the evidence read by the model, in small sequential batches. It is not a corpus cutoff.")
    model_summary.caption(f"{model} · {int(budget):,} bytes of evidence · Local Ollama" if model else "No local model selected · Open model settings to connect Ollama")
    if dataset:
        eligible = sum(s.role in ("user", "assistant", "saved_memory") for s in selected_sources)
        if not st.session_state.get("dataset_source_ids"):
            eligible = 0
            st.warning("This earlier session has not been saved as workspace sources. Import the original files explicitly or select saved workspace sources before extracting.")
    else:
        eligible = 0
    if dataset:
        selected_ids = st.session_state.get("dataset_source_ids", [])
        selected_names = [item["name"] for item in workspace.imports() if item["id"] in selected_ids]
        source_summary.caption(" · ".join(selected_names) + f"\n{len(selected_ids)} selected imports · {eligible:,} excerpts · "
                               + scope + " · Full-corpus search")
    else:
        source_summary.caption("No sources selected · Choose an archive or saved workspace sources")
    if workspace_options:
        workspace_options(workspace)
    run_content, run_summary = collapsible_section("04 Run extraction", "run", expanded=True)
    with run_content:
        if not dataset or not eligible:
            run_summary.caption("Waiting for sources · Configure section 02")
        elif not model:
            run_summary.caption("Waiting for a local model · Configure section 03")
        else:
            run_summary.caption(f"Ready · {eligible:,} excerpts will be searched locally")
        run_clicked = st.button("Extract information", type="primary", width="stretch",
            disabled=not (dataset and eligible and model and request.strip()))
    if run_clicked:
        clear_results()
        status = st.empty()
        history_id = workspace.start_extraction(request, {"source_ids": st.session_state.get("dataset_source_ids", []),
            "sources": [{"id": item["id"], "name": item["name"], "platforms": item["metadata"]["platforms"],
                         "filenames": item["metadata"]["filenames"]} for item in workspace.imports()
                        if item["id"] in st.session_state.get("dataset_source_ids", [])],
            "scope": scope, "model": model, "budget": int(budget), "eligible_excerpts": eligible})
        st.session_state.draft_history_id = history_id
        def progress(message):
            status.info(message)
            workspace.progress(history_id, message)
        try:
            with st.spinner("Searching the corpus, consolidating facts and checking the memory document…"):
                result = build_memory(selected_sources, request, model, int(budget),
                                      progress)
            workspace.finish_extraction(history_id, result=result)
            st.session_state.memory_result = result
            st.session_state.document_editor = result["document"]
            status.empty()
        except ModelError as error:
            status.empty()
            workspace.finish_extraction(history_id, error=str(error))
            st.error(str(error))
            if isinstance(error, ModelCallError):
                with st.expander("Failure diagnostics — metadata only", expanded=True):
                    st.json(error.metadata)

    if "memory_result" in st.session_state:
        render_result(workspace)


def render_result(workspace):
    result = st.session_state.memory_result
    report = result["retrieval"]
    st.divider()
    st.subheader("Extraction draft")
    st.text("Results for: " + result["request"])
    st.caption(f"Searched {report['searched_excerpts']:,}/{report['corpus_excerpts']:,} excerpts · "
               f"Model read {report['selected_excerpts']:,} evidence excerpts · "
               f"{len(result['facts'])} consolidated facts. Searching everything does not mean the model read everything.")
    if report["omitted_by_context_budget"]:
        st.warning(f"All {report['searched_excerpts']:,} excerpts were searched. The model evidence budget "
                   f"excluded {report['omitted_by_context_budget']:,} matching/context excerpts. Increase the "
                   "budget or narrow the request for a more complete reconstruction.")
    for note in result["notes"]:
        st.warning(note)
    if result["unused_fact_ids"]:
        st.caption(f"{len(result['unused_fact_ids'])} supporting facts were not used in the final prose; "
                   "they remain available in the evidence section.")
    if not result["document"]:
        st.info("No matching information found. No memory document was generated.")
    else:
        st.caption("AI-generated draft with checked source references. Automated evidence checks are imperfect; "
                   "review dates, status changes and technical details. Your edits are not automatically reverified.")
        st.markdown(safe_preview(st.session_state.get("document_editor", result["document"])))
        with st.form("document_review"):
            st.text_area("Edit your memory document (Markdown)", key="document_editor", height=420)
            applied = st.form_submit_button("Apply document edits & prepare downloads", type="primary")
        if applied:
            document = st.session_state.document_editor
            if not document.strip():
                st.error("Enter a document before preparing downloads. Remove unwanted paragraphs in the editor.")
            else:
                st.session_state.approved_document = document
                st.rerun()
        if st.session_state.get("approved_document") == st.session_state.document_editor:
            document = st.session_state.approved_document
            st.subheader("Download reviewed document")
            st.success("Applied. Downloads contain your edited document and its original evidence references.")
            left, right = st.columns(2)
            left.download_button("Download JSON", export_memory_json(result, document),
                                 file_name="memory-scout.json", mime="application/json", on_click="ignore")
            right.download_button("Download Markdown", export_memory_markdown(result, document),
                                  file_name="memory-scout.md", mime="text/markdown", on_click="ignore")
    if result["document"]:
        with st.expander("Save draft to Memory Library", expanded=True):
            title = st.text_input("Document title", value="Personal memory", key="draft_title")
            folders = workspace.folders()
            from workspace_ui import folder_choices, open_document
            choices = folder_choices(folders)
            destination = st.selectbox("Save in folder", list(choices), format_func=choices.get, key="draft_folder")
            existing = workspace.documents()
            target = st.selectbox("Update an existing document (optional)", [None] + [d["id"] for d in existing],
                format_func=lambda value: "Create a new document" if value is None else next(d["title"] + " · " + d["id"][:6] for d in existing if d["id"] == value), key="draft_target")
            content = st.session_state.get("document_editor", result["document"])
            if st.button("Save to Memory Library", disabled=not content.strip(), type="primary"):
                if target:
                    current = workspace.document(target)
                    workspace.save_document(target, title, content, destination, evidence=result,
                        expected_version=current["current_version"], note="Updated from extraction draft")
                    identifier = target
                else:
                    identifier = workspace.create_document(title, content, destination, evidence=result)
                open_document(identifier)
                st.session_state.workspace_notice = "Reviewed draft saved to Memory Library."
                st.rerun()
