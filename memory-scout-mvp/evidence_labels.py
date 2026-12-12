"""Plain-English labels for evidence shown in the Inspector (presentation only)."""

ORIGIN_LABELS = {
    "user_report": "You reported this",
    "assistant_suggestion": "AI suggestion — not completed work",
    "imported_memory": "Imported AI memory summary — unverified",
}


def origin_label(origin):
    return ORIGIN_LABELS.get(origin, f"Unknown origin ({origin})" if origin else "Unknown origin")


def speaker_label(source):
    if source.get("source_type") == "saved_memory":
        return "AI-generated saved memory"
    return {"user": "You (original speaker)", "assistant": "AI assistant (original speaker)"}.get(
        source.get("role"), f"Speaker: {source.get('role') or 'unknown'}")


def date_caveat(source):
    if source.get("source_type") == "saved_memory":
        return "Memory update time, not the date the event happened."
    return "Message time from export metadata, not an inferred event date."


def coverage_summary(report):
    """Return (message, is_partial) explaining searched versus actually-read evidence."""
    searched, corpus = report.get("searched_excerpts", 0), report.get("corpus_excerpts", 0)
    read, omitted = report.get("selected_excerpts", 0), report.get("omitted_by_context_budget", 0)
    text = (f"Searched {searched:,} of {corpus:,} excerpts. The model read only {read:,} of them. "
            "Searching the whole corpus does not mean every matching record was read.")
    if omitted:
        text += f" {omitted:,} matching/context candidates were left out by the model evidence budget."
    return text, bool(omitted)


def source_status(fact, sources):
    """Return 'ok', 'partial' or 'unavailable' for a fact's original evidence."""
    states = [bool(sources.get(sid)) and sources[sid].get("available", True) for sid in fact.get("source_ids", [])]
    if not states or not any(states):
        return "unavailable"
    return "ok" if all(states) else "partial"


def claims_for_facts(sections):
    """Flatten sections into (heading, sentence text, fact_ids, origin) rows."""
    rows = []
    for section in sections or []:
        for paragraph in section.get("paragraphs", []):
            for sentence in paragraph.get("sentences", []):
                rows.append((section.get("heading") or "(untitled section)", sentence.get("text", ""),
                             sentence.get("fact_ids", []), sentence.get("origin")))
    return rows
