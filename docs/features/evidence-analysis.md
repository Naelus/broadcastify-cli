# Incident analysis and evidence

## Responsibilities

Review and Ask use a consistent evidence snapshot. Range questions rank
date-scoped vector batches before loading text, reject stale text hashes and
reuse the indexed revision's timeline. Dense prompts budget the local context
for both question and answer. The response reports sampling when examples
are reduced; coverage and aggregate counts still include analyzed days with
no reported incidents.

In **Review & ask**, choose a date range, select **Report counts**, then
send the question. The web equivalent is **Report counts by category**.
Typing `Show report counts by category.` works in either client or the CLI.
This request counts the current extracted reports for analyzed days in SQLite,
including categories outside the model's top eight. It skips embeddings and
generation, and saves the counts and analyzed dates with the Q&A record.
Unanalyzed days are not zeros. A transcript alone cannot establish the number
of reports. These are extracted reports, not confirmed events or outcomes;
archive times may reflect delayed or selective broadcasts.

The analysis layer imports timestamped transcripts into SQLite, indexes passages
for retrieval, extracts structured incidents, writes daily and weekly briefs,
answers date-range questions, and prepares exact evidence clips.

The default local stack uses:

- BGE Small through FastEmbed for inexpensive semantic retrieval;
- quantized Gemma 4 12B through llama.cpp for structured extraction and prose;
- SQLite/FTS5 as the durable source of truth.

Dense radio is bounded by both elapsed time and transcript-prompt size before it
reaches the model. Each chunk stays within a conservative llama.cpp context
budget, carries a small segment overlap across artificial boundaries, and is
checkpointed independently. A failed model request therefore resumes from the
first incomplete chunk without repeating acquisition, ASR, or diarization.

A dense transcript can fit the input context but generate more incident JSON
than the output budget allows. The default local Gemma model starts with
quarters above 384 segments; local Qwen4-35B-A3B and NemoChonk Nano 95B A7B
start with halves above 256. These use the same midpoint boundaries as
truncation recovery. Each segment keeps its original ID. The parent checkpoint
is saved only after all parts succeed.

Loopback OpenAI-compatible incident extraction uses a 4,096-token budget
by default. A truncated local answer, even valid JSON, is not saved. A local
structured-output HTTP 502 that explicitly reports the length limit triggers
subdivision too, instead of retrying the same oversized request. Other gateway
errors keep normal retry behavior. External providers do not get extra calls.

The local model selector also recognizes numbered GGUF files such as
`-00001-of-00003.gguf` in the Hugging Face cache. All parts must be
present and nonempty in one snapshot. The server receives the first
part by its snapshot name so it can find the others beside it. This
checks availability, not model integrity or runtime compatibility.

Embeddings retrieve likely passages; they do not replace the generative model.
The model never becomes the evidence store.

## Incident acceptance

Schema-valid JSON is necessary but insufficient. A retained incident must:

- cite 1–12 distinct transcript segment IDs per report;
- keep evidence within a bounded time gap;
- share meaningful claim concepts with those citations;
- support critical claims such as shots, weapons, assault, fire, pursuit,
  collision, overdose, theft, welfare, or trespass in the cited ASR; and
- avoid unsupported guilt, identity, confirmation, resolution, or outcome
  language.

Category/priority contradictions are normalized from evidence. Unsupported
outcome sentences are removed or the incident is rejected. A narrow deterministic
critical-phrase pass can recover an explicitly spoken high-salience event that
the model omitted, but it must cite the exact matching segment.
New reports also check explicit model-generated name attributions against
person context in the cited words. A place or fragment alone is not enough.
An unsupported robbery or traffic-stop headline can be removed while
retaining the supported description. Unsupported assertions of those actions
in the description are grounds to reject the report. A collision described
as “injuries unknown” must not become “with injuries” or “with no injuries”
solely on the basis of that phrase.
Injury severity such as “non-life-threatening” does not establish a threat.
An instruction to stop a vehicle is not evidence that a traffic stop occurred.
Common unsupported response phrases such as “Officers responded to” are
recast as reports when the cited lines contain no evidence of a response.
This is a limited text check, not identity verification or a redaction of the
original transcript.

## Summaries and questions

Daily and weekly briefs are derived only from current versioned incidents.
Grounding checks reject unknown incident IDs, impossible counts, unsupported
outcomes, and invented category rankings. Deterministic fallbacks remain
available when the model fails those checks. New briefs include high-priority
examples dated from the stored recording timeline, or a labeled archive offset
when the clock mapping is unavailable. These are times of recorded mentions,
not event start times. Existing saved briefs are not rewritten on upgrade.

Range questions combine structured incidents with retrieved transcript evidence
and require E/I citations. Chat, transcript search, and Review use the committed
indexed transcript and its matching analysis, even when new downloads make the
local processing pipeline incomplete. Coverage explicitly identifies dates with
newer evidence pending and warns that answers may omit that activity. New audio
does not clear the chat or change its selected feed and date range. Background
list refreshes preserve that scope; explicit day selection still selects a day.
Imported transcripts with no duration remain selectable and display duration unknown.

Each question reads passages and incidents from one database snapshot, released
before model work. Imported transcripts retain their original archive timeline,
and the Q&A audit saves cited passage text and transcript hashes. For legacy
imports without a saved timeline, pending updates use a labeled archive offset
instead of a potentially replaced manifest. Embedding batches are checked against
the current passage content so a concurrent import cannot reuse an old vector
for a different passage. Quoted search text is treated as text, not query syntax.

Clip playback and export require audio that matches the indexed evidence.
Analysis using an older prompt version or mismatched indexed transcript remains
hidden. Saved weekly and area briefs carry an exact source fingerprint and are
hidden as stale when an indexed daily summary, incident set, or area profile
changes.

The native **Ask the archive** surface selects feeds by friendly name and keeps
a bounded recent conversation so follow-up phrases can refer to the prior turn.
Its visibly labeled question-scope controls use narrow-window rows, and **New
chat** returns to those controls instead of focusing the message box and
scrolling the month selector out of view.
Its month picker maps a past month to its complete calendar range and maps the
current month through today. An entire-feed action selects the earliest through
latest locally retained day while ignoring zero-file schedule placeholders and
keeping genuine internal gaps explicit. A local
coverage check distinguishes retained audio, question-ready indexed transcripts,
days still needing local processing, partial-audio days that still need archive
acquisition, and dates with no retained audio. Original
downloaded source blocks count as retained audio before daily combination, so a
complete raw-only day is reported as downloaded but awaiting local processing.
A raw-only day whose source snapshot is incomplete remains visibly queued for
archive acquisition rather than being mislabeled as local-only work. It never
contacts Broadcastify. Questions use
only the question-ready dates; partial coverage is injected into the model
context and appended as a backend-owned limitation so an uncovered date cannot
be described as a quiet day. Monthly retrieval considers a wider candidate set
and favors date diversity before filling the remaining relevance-ranked slots.
Earlier answers are context, never evidence: retrieval runs again for the
current question. In addition to E transcript passages and I incidents, the
backend computes P aggregate records for category counts, repeated extracted
locations, weekday counts, and six-hour archive-time blocks. Hotspot answers
must cite those exact aggregates and describe radio-report clusters—not crime
rates, dangerous places, or trends unsupported by comparable coverage. The
response must cite newly supplied E/I/P records. Every specific event described
in a range, month, or whole-feed answer must carry its retained archive date and
time. The backend appends a deterministic cited-event time index from the E/I
records, including representative I records behind cited P aggregates. When a
retained manifest cannot map an audio offset to wall-clock time, the answer says
that clock time is unavailable and labels the value as an archive offset rather
than presenting it as a time of day.
Questions and answers continue to be written to the local Q&A audit table.
Archive chat shares a single model-operation gate with background incident
analysis so download/transcription can continue while llama.cpp work is safely
serialized.

Local Gemma is the default. OpenAI Responses, compatible `/v1` endpoints, and a
saved-login Codex harness are optional and require explicit consent before
transcript excerpts leave the machine. See [model providers](../model-providers.md).

## Evidence clips

Each surfaced incident can produce a compact MP3 cut from the retained combined
audio around its strongest cited segment. The clip records source and clip
hashes, offsets, feed/day identity, confidence, and speaker context. A separate
surrounding-context option helps hear an earlier dispatch but is explicitly not
treated as citation evidence.

## Names and identifiers

Private-use output preserves names explicitly spoken in cited radio evidence.
Prompts and validators forbid guessing, correcting, or normalizing identities.
Phone numbers, dates of birth, emails, and long numeric identifiers remain
masked in derived/display text. The original audio and transcript stay local and
unchanged. See [evidence and privacy](../decisions/evidence-and-privacy.md).

## Versioning and reanalysis

Incident-window, day, week, and area results carry prompt versions and source
fingerprints. A policy change hides older claims until local reanalysis but
reuses downloads, combined audio, transcription, speaker labels, and embeddings
when their own identities remain valid.
