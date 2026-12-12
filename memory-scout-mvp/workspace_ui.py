"""Native Streamlit workspace panels; storage and inference stay in their modules."""
import difflib
import json

import streamlit as st

from evidence_labels import claims_for_facts, coverage_summary, date_caveat, origin_label, source_status, speaker_label
from import_state import clear_results, invalidate_input
from memory_pipeline import safe_preview
from workspace import document_json, document_markdown


def folder_choices(folders):
    lookup = {f["id"]: f for f in folders}
    def path(identifier):
        parts, seen = [], set()
        while identifier in lookup and identifier not in seen:
            seen.add(identifier)
            parts.append(lookup[identifier]["name"])
            identifier = lookup[identifier]["parent_id"]
        return "/" + "/".join(reversed(parts))
    return {"": "/ (root)", **{i: path(i) for i in sorted(lookup, key=path)}}


def open_document(identifier):
    tabs = st.session_state.get("open_documents", [])
    if identifier not in tabs:
        tabs.append(identifier)
    st.session_state.open_documents = tabs
    st.session_state.active_document = identifier
    st.session_state.navigation = "Memory Library"


def activity_bar():
    entries = [("Overview", ":material/home:"), ("Memory Library", ":material/library_books:"),
               ("Sources", ":material/database:"), ("Extraction History", ":material/history:")]
    for label, icon in entries:
        if st.button(label, key="nav_" + label, width="stretch", icon=icon, help=label,
                     type="primary" if st.session_state.get("navigation", "Overview") == label else "secondary"):
            st.session_state.navigation = label
            st.rerun()


def begin_extraction():
    st.session_state.navigation = "Overview"
    st.session_state.show_inspector = False


def explorer(workspace):
    from workspace_tree import row, select_source, select_history
    st.markdown("### EXPLORER")
    st.button("New extraction", key="explorer_new_extraction", icon=":material/edit_note:",
              type="primary" if st.session_state.get("navigation", "Overview") == "Overview" else "secondary",
              width="stretch", on_click=begin_extraction)
    st.markdown("**MEMORY LIBRARY**")
    query = st.text_input("Search documents", placeholder="Search memory documents", label_visibility="collapsed")
    folders, documents = workspace.folders(), workspace.documents(query)
    expanded = st.session_state.setdefault("expanded_folders", [])
    def tree(parent=None, depth=0):
        for folder in (f for f in folders if f["parent_id"] == parent):
            identifier = folder["id"]
            is_open = identifier in expanded
            if row(workspace, "　" * depth + ("▾ " if is_open else "▸ ") + folder["name"],
                   "folder", folder, depth, st.session_state.get("selected_folder") == identifier):
                if is_open:
                    expanded.remove(identifier)
                else:
                    expanded.append(identifier)
                st.session_state.selected_folder = identifier
                st.rerun()
            if is_open or query:
                tree(identifier, depth + 1)
        for document in (d for d in documents if d["folder_id"] == parent):
            if row(workspace, "　" * depth + "▤ " + document["title"], "document", document, depth,
                   st.session_state.get("active_document") == document["id"] and st.session_state.get("navigation") == "Memory Library"):
                st.session_state.pop("selected_folder", None)
                open_document(document["id"])
                st.rerun()
    tree()
    if query and not documents:
        st.caption("No matching documents.")
    with st.expander("SOURCES", expanded=True, icon=":material/database:"):
        imports = workspace.imports()
        expanded_imports = st.session_state.setdefault("expanded_source_imports", [])
        if not imports:
            st.caption("No imported sources")
        for item in imports:
            identifier = item["id"]
            label = ("▾ " if identifier in expanded_imports else "▸ ") + item["name"]
            if row(workspace, label, "source", item, active=st.session_state.get("inspected_import") == identifier and st.session_state.get("navigation") == "Sources"):
                if identifier in expanded_imports:
                    expanded_imports.remove(identifier)
                else:
                    expanded_imports.append(identifier)
                st.session_state.source_browser = identifier
                st.session_state.inspected_import = identifier
                st.session_state.navigation = "Sources"
                st.rerun()
            if identifier in expanded_imports:
                from archive_view import render_structure
                render_structure(workspace, item)
    with st.expander("EXTRACTION HISTORY", expanded=True, icon=":material/history:"):
        items = workspace.history()
        if not items:
            st.caption("No extraction drafts")
        for item in items:
            label = item["created_at"][:10] + " " + item["request"][:38]
            if row(workspace, label, "history", item, active=st.session_state.get("inspected_history") == item["id"] and st.session_state.get("navigation") == "Extraction History"):
                select_history(item["id"])
    choices = folder_choices(folders)
    with st.expander("New folder / document"):
        name = st.text_input("New item name", key="new_item_name")
        parent = st.selectbox("Parent folder", list(choices), format_func=choices.get, key="new_parent")
        if st.button("Create folder", disabled=not name.strip()):
            identifier = workspace.create_folder(name, parent)
            st.session_state.selected_folder = identifier
            if parent and parent not in expanded:
                expanded.append(parent)
            st.rerun()
        if st.button("Create document", disabled=not name.strip()):
            identifier = workspace.create_document(name, folder=parent)
            if parent and parent not in expanded:
                expanded.append(parent)
            open_document(identifier)
            st.rerun()
    with st.expander("Manage folders"):
        if folders:
            selected = st.selectbox("Folder", [f["id"] for f in folders], format_func=choices.get, key="manage_folder")
            folder = next(f for f in folders if f["id"] == selected)
            rename = st.text_input("Folder name", value=folder["name"], key="folder_name_" + selected)
            parent = st.selectbox("Move folder to", list(choices), index=list(choices).index(folder["parent_id"] or ""),
                                  format_func=choices.get, key="folder_parent_" + selected)
            if st.button("Update folder"):
                workspace.update_folder(selected, rename, parent)
                st.rerun()
            confirm = st.checkbox("Confirm empty folder deletion")
            if st.button("Delete folder", disabled=not confirm):
                workspace.delete_folder(selected)
                st.rerun()
        else:
            st.caption("No folders yet. Create your own structure.")


def library(workspace):
    documents = {d["id"]: d for d in workspace.documents()}
    tabs = [i for i in st.session_state.get("open_documents", []) if i in documents]
    st.session_state.open_documents = tabs
    if not tabs:
        st.info("Select a document in the explorer, create a document, or save a reviewed extraction draft.")
        return
    active = st.session_state.get("active_document")
    if active not in tabs:
        active = tabs[-1]
    chosen = st.segmented_control("Open documents", tabs, default=active,
        format_func=lambda i: documents[i]["title"] + (" · " + i[:6] if sum(d["title"] == documents[i]["title"] for d in documents.values()) > 1 else ""),
        key="tab_" + active, selection_mode="single", label_visibility="collapsed", width="stretch") or active
    if chosen != active:
        st.session_state.active_document = chosen
        st.rerun()
    st.session_state.active_document = active
    document = workspace.document(active)
    buffers = st.session_state.setdefault("document_buffers", {})
    content = buffers.get(active, document["content"])
    choices = folder_choices(workspace.folders())
    st.caption(choices[document["folder_id"] or ""] + " / " + document["title"] + f" · Version {document['current_version']}")
    with st.expander("Document properties", expanded=st.session_state.get("document_properties") == active):
        title = st.text_input("Title", value=document["title"], key="doc_title_" + active)
        folder = st.selectbox("Folder location", list(choices), index=list(choices).index(document["folder_id"] or ""),
                              format_func=choices.get, key="doc_folder_" + active)
    key = "library_editor_" + active
    if key not in st.session_state:
        st.session_state[key] = content
    def changed():
        buffers[active] = st.session_state[key]
    content = st.text_area("Markdown document", key=key, height=580, on_change=changed, label_visibility="collapsed")
    # Keep the version the user actually loaded, for optimistic concurrency checks.
    base_key = "doc_base_" + active
    st.session_state.setdefault(base_key, document["current_version"])
    a, b, c = st.columns(3)
    if a.button("Save changes", type="primary", width="stretch"):
        workspace.save_document(active, title, content, folder, expected_version=st.session_state[base_key])
        st.session_state[base_key] = workspace.document(active)["current_version"]
        st.session_state.workspace_notice = "Document saved as a new version."
        st.rerun()
    if b.button("Save as new document", width="stretch"):
        identifier = workspace.create_document(title + " (copy)", content, folder, document["evidence"])
        open_document(identifier)
        st.rerun()
    if c.button("Close tab", width="stretch"):
        tabs.remove(active)
        st.session_state.open_documents = tabs
        st.rerun()
    export = {**document, "content": content, "title": title, "folder_id": folder}
    st.caption("Downloads contain the editor's current text, including unsaved edits. Save to retain a version.")
    a, b = st.columns(2)
    a.download_button("Export document Markdown", document_markdown(export), file_name="memory-document.md", mime="text/markdown")
    b.download_button("Export document JSON", document_json(export), file_name="memory-document.json", mime="application/json")
    with st.expander("Preview"):
        st.markdown(safe_preview(content))
    with st.expander("Document versions"):
        versions = workspace.versions(active)
        number = st.selectbox("Version", [v["number"] for v in versions],
            format_func=lambda n: next(f"v{v['number']} · {v['created_at']} · {v['note']}" for v in versions if v["number"] == n))
        previous = workspace.document(active, number)
        st.text(previous["content"])
        st.code("\n".join(difflib.unified_diff(previous["content"].splitlines(), content.splitlines(),
            fromfile=f"version-{number}", tofile="editor", lineterm="")), language="diff")
        if st.button("Restore version as new version"):
            workspace.save_document(active, title, previous["content"], folder, previous["evidence"],
                expected_version=st.session_state[base_key], note=f"Restored version {number}")
            buffers.pop(active, None)
            st.session_state.pop(key, None)
            st.session_state.pop(base_key, None)
            st.rerun()
    with st.expander("Delete document"):
        confirm = st.checkbox("Delete this document and all its versions")
        if st.button("Delete document", disabled=not confirm):
            workspace.delete_document(active)
            buffers.pop(active, None)
            st.rerun()


def sources(workspace):
    st.subheader("Sources")
    st.caption("Original evidence, separate from your Memory Library. Import from Overview. Uploaded archives are retained only when you click Import files.")
    imports = workspace.imports()
    if not imports:
        st.info("No sources imported. Use Overview to import a ZIP/JSON export or load fictional sample data.")
        return
    selected = st.selectbox("Imported source", [s["id"] for s in imports],
        format_func=lambda i: next(s["name"] + " · " + s["created_at"][:19] + " · " + i[:6] for s in imports if s["id"] == i), key="source_browser")
    st.session_state.inspected_import = selected
    item = next(s for s in imports if s["id"] == selected)
    meta = item["metadata"]
    st.text("Platform: " + ", ".join(meta["platforms"]))
    st.text(f"Imported: {item['created_at']}\nStatus: Parsed and available\n"
            f"{meta['conversations']} conversations · {meta['messages']} messages · {meta['memories']} saved memories")
    from archive_view import render_structure
    render_structure(workspace, item)
    with st.expander("Parsing warnings / skipped records"):
        for warning in meta["notes"]:
            st.text(warning)
        for skipped in meta["skipped_files"]:
            st.text(skipped["filename"] + " — " + skipped["reason"])
        if not meta["notes"] and not meta["skipped_files"]:
            st.caption("No parsing warnings.")
    st.caption("Archive structure only. Supported files are parsed automatically; no JSON file selection is needed.")
    if st.toggle("Inspect original records", key="inspect_records_" + selected):
        dataset = workspace.dataset([selected])
        query = st.text_input("Find source records", placeholder="Search original visible text")
        matches = [s for s in dataset.sources if query.casefold() in s.message_text.casefold()]
        pages = max(1, (len(matches) + 19) // 20)
        page = st.number_input("Source page", min_value=1, max_value=pages, value=1, key="source_page_" + selected + str(len(matches)))
        st.caption(f"{len(matches)} matching excerpts · 20 per page · all imported records remain searchable")
        for record in matches[(page - 1) * 20:page * 20]:
            with st.expander(record.conversation_title + " · " + record.role):
                st.text(f"{record.platform} · {record.source_type} · {record.role} · {record.message_time or 'Timestamp not available'}")
                if record.source_type == "saved_memory":
                    st.warning("AI-generated saved context, not a verified user statement.")
                st.text(record.message_text)
    if st.button("Use this source for extraction"):
        clear_results(st.session_state)
        st.session_state.dataset = workspace.dataset([selected])
        st.session_state.dataset_source_ids = [selected]
        st.session_state.dataset_name = item["name"]
        st.session_state.pop("source_scope", None)
        st.session_state.navigation = "Overview"
        st.rerun()
    with st.expander("Remove source"):
        st.warning("Removes parsed original records and retained upload files. Documents and extraction history remain; their source links become unavailable. Derived text is retained.")
        confirm = st.checkbox("Remove this source and its original upload files")
        if st.button("Delete source", disabled=not confirm):
            workspace.delete_source(selected)
            invalidate_input(st.session_state)
            st.session_state.pop("inspected_import", None)
            st.rerun()


def history(workspace):
    st.subheader("Extraction History")
    history = workspace.history()
    if not history:
        st.info("No extractions yet. Generated results remain drafts until you save them into Memory Library.")
        return
    identifier = st.selectbox("Previous extraction", [h["id"] for h in history],
        format_func=lambda i: next(h["created_at"][:19] + " · " + h["status"] + " · " + h["request"][:70] + " · " + i[:6] for h in history if h["id"] == i), key="history_browser")
    selected = next(h for h in history if h["id"] == identifier)
    st.session_state.inspected_history = identifier
    st.text(selected["request"])
    st.caption(f"{selected['status']} · {selected['created_at']}")
    with st.expander("Selection & processing settings"):
        st.json(selected["selection"], expanded=False)
    if selected["status"] == "running":
        st.warning("This extraction is running in another session or was interrupted. No complete result has been published.")
        st.text(selected["stage"] or "Starting")
    if selected["error"]:
        st.error(selected["error"])
    if selected["result"]:
        if st.button("Reopen draft"):
            clear_results(st.session_state)
            st.session_state.memory_result = selected["result"]
            st.session_state.document_editor = selected["result"]["document"]
            st.session_state.draft_history_id = identifier
        other = st.selectbox("Compare with extraction", [None] + [h["id"] for h in history if h["result"] and h["id"] != identifier],
            format_func=lambda i: "None" if i is None else next(h["created_at"][:19] + " · " + h["request"][:45] + " · " + i[:6] for h in history if h["id"] == i))
        if other:
            previous = next(h for h in history if h["id"] == other)
            st.code("\n".join(difflib.unified_diff(previous["result"]["document"].splitlines(), selected["result"]["document"].splitlines(),
                fromfile="comparison", tofile="selected", lineterm="")), language="diff")
    if st.button("Repeat request with selected sources"):
        available = [s["id"] for s in workspace.imports()]
        identifiers = [i for i in selected["selection"]["source_ids"] if i in available]
        invalidate_input(st.session_state)
        st.session_state.extraction_request = selected["request"]
        if identifiers:
            st.session_state.dataset = workspace.dataset(identifiers)
            st.session_state.dataset_source_ids = identifiers
            st.session_state.dataset_name = "Previous selection (current available sources)"
        st.session_state.navigation = "Overview"
        st.session_state.workspace_notice = "Request restored. Review or change selected sources, scope and budget before running."
        st.rerun()
    if st.session_state.get("draft_history_id") == identifier and "memory_result" in st.session_state:
        from extraction_view import render_result
        render_result(workspace)


def inspector(workspace):
    st.markdown("### Inspector")
    navigation = st.session_state.get("navigation", "Overview")
    evidence = None
    if navigation == "Memory Library" and st.session_state.get("active_document"):
        if any(d["id"] == st.session_state.active_document for d in workspace.documents()):
            document = workspace.document(st.session_state.active_document)
            st.text(document["title"])
            st.caption(f"Version {document['current_version']} · {document['updated_at']}")
            evidence = document["evidence"]
    elif navigation in ("Overview", "Extraction History"):
        if navigation == "Extraction History":
            evidence = next((h["result"] for h in workspace.history() if h["id"] == st.session_state.get("inspected_history")), None)
        else:
            evidence = st.session_state.get("memory_result")
    if not evidence:
        st.caption("This document has no linked extraction evidence." if navigation == "Memory Library" else
                   "Select a document or extraction to inspect its sources, coverage and versions.")
        return
    evidence = workspace.resolve_result(evidence)
    if evidence.get("retrieval"):
        with st.expander("Source coverage", expanded=True):
            report = evidence["retrieval"]
            message, partial = coverage_summary(report)
            (st.warning if partial else st.caption)(message)
        with st.expander("Coverage technical details"):
            st.json(report, expanded=False)
    facts = evidence.get("facts", [])
    st.caption(f"{len(facts)} supporting facts · Labels: You reported / AI suggestion / Imported AI memory summary")
    if navigation == "Memory Library":
        st.caption("Saved text may have been edited after these facts were checked. Edits are not automatically reverified.")
    all_sources = evidence.get("sources", {})
    for fact in facts:
        with st.expander(fact["id"] + " · " + fact["kind"]):
            st.text(fact["quote"])
            st.caption(origin_label(fact["origin"]) + f" · {len(fact['source_ids'])} source(s); dates are listed per source below")
            status = source_status(fact, all_sources)
            if status == "unavailable":
                st.warning("All original sources for this fact are unavailable. The fact text remains but cannot be checked.")
            elif status == "partial":
                st.warning("Some original sources for this fact are unavailable.")
            for sid in fact["source_ids"]:
                source = all_sources.get(sid)
                if not source:
                    st.warning("Source unavailable: " + sid)
                    continue
                st.text(source["conversation_title"])
                st.caption(f"{source['platform']} · {source['source_type']} · {speaker_label(source)} · {source.get('message_time') or 'No timestamp'}")
                st.caption(date_caveat(source))
                if source["source_type"] == "saved_memory":
                    st.warning("Imported AI memory summary; unverified user context.")
                if not source.get("available", True):
                    st.warning("Original source unavailable — removed from workspace. Derived document and fact text remain.")
                else:
                    if source["excerpt"].strip() == fact["quote"].strip():
                        st.caption("Original excerpt matches the quote above.")
                    else:
                        st.text(source["excerpt"])
                    with st.expander("Full original message"):
                        st.text(source["message_text"])
                with st.expander("Provenance IDs"):
                    st.code(json.dumps(source.get("evidence_references", []), ensure_ascii=False, indent=2), language="json")
    with st.expander("Claim-to-fact mapping"):
        rows = claims_for_facts(evidence.get("sections", []))
        if not rows:
            st.caption("No claim mapping is stored for this draft.")
        for heading, text, fact_ids, origin in rows:
            st.markdown(safe_preview(f"**{heading}** — {text}"))
            st.caption(f"{origin_label(origin)} · supported by " + (", ".join(fact_ids) or "no facts"))


def workspace_tools(workspace):
    with st.expander("Workspace backup, restore & clear"):
        st.caption("Local database and original uploads contain personal data. Backups contain that data too. No cloud transfer. Restore replaces this workspace and preserves a pre-restore backup.")
        if st.button("Create workspace backup"):
            st.session_state.workspace_backup = workspace.backup()
        if st.session_state.get("workspace_backup"):
            st.download_button("Download workspace backup", st.session_state.workspace_backup,
                               file_name="memory-scout-workspace.zip", mime="application/zip")
        backup = st.file_uploader("Restore workspace backup", type=["zip"], key="workspace_restore")
        confirm = st.checkbox("Replace this workspace from the selected backup")
        if st.button("Restore workspace", disabled=not (backup and confirm)):
            workspace.restore(backup.getvalue())
            for key in list(st.session_state):
                del st.session_state[key]
            st.session_state.workspace_notice = "Workspace restored."
            st.rerun()
        confirm_clear = st.checkbox("Permanently clear all workspace sources, documents, history and backups")
        if st.button("Clear workspace", disabled=not confirm_clear):
            workspace.clear()
            for key in list(st.session_state):
                del st.session_state[key]
            st.session_state.workspace_notice = "Workspace cleared. Downloaded files outside the workspace are unaffected."
            st.rerun()
