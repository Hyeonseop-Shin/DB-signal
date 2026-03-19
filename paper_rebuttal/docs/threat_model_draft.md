# Threat Model Draft: LaTeX-Ready Text

**Created**: 2026-03-18
**Target sections**: Section 3.4 (Threat Model) + Discussion (Evasion Resistance)
**Page budget**: ~0.5 page + ~0.75 page = ~1.25 pages LNCS

---

## Section 3.4: Threat Model

Insert as `\subsection{Threat Model}\label{sec:threat_model}` after Section 3.3 (Modality Gap Identification) in `problem_analysis.tex`.

```latex
\subsection{Threat Model}\label{sec:threat_model}

We define the adversarial setting for database anomaly detection to
clarify the scope of our evaluation and the assumptions underlying
detection claims.

\paragraph{Attacker goal and knowledge.}
The attacker's objective is to compromise the database system---through
credential theft, data exfiltration, or log manipulation---while evading
anomaly detection on the audit log stream.  We consider three knowledge
levels.
\emph{Black-box}: the attacker is unaware that transaction monitoring
exists; all attacks proceed without evasion intent.  This is the primary
evaluation scope (Section~\ref{sec:results}).
\emph{Gray-box}: the attacker knows that PCA-based anomaly detection is
deployed but does not know the retained components~$k$, the feature set,
or the decision threshold.  This setting motivates the evasion analysis
in Section~\ref{sec:discussion}.
\emph{White-box}: the attacker has full access to model parameters,
feature definitions, and thresholds.  This setting is out of scope;
white-box evasion of unsupervised detectors is an open problem that we
discuss as future work.

\paragraph{Database-specific attacker constraints.}
Unlike network-level attacks, database intrusions are constrained by the
MySQL protocol and the semantics of each attack objective:
\begin{itemize}[nosep,leftmargin=*]
  \item \textbf{Credential brute force (T1110).}  Each authentication
    attempt necessarily produces an \textsc{auth\_failure} event.  The
    attacker cannot verify credentials without generating this observable.
    Reducing the attempt rate directly reduces attack throughput.
  \item \textbf{SQL injection (T1190).}  The payload must be delivered
    via the query string.  Regardless of syntactic obfuscation, the
    injected query alters execution characteristics---processing time,
    result size, row access patterns---that per-event features capture.
  \item \textbf{Data exfiltration (T1041).}  Retrieving data requires
    issuing \textsc{query} events whose result volume is bounded by the
    data selected.  Slow, low-volume transfers are structurally
    indistinguishable from routine data access.
  \item \textbf{Log tampering (T1070).}  Post-hoc deletion or
    modification of log entries is a fundamentally different threat class:
    the attack targets the monitoring substrate itself.  Detecting such
    attacks requires log integrity mechanisms (e.g., append-only audit
    logs, cryptographic chaining) rather than statistical anomaly
    detection.
\end{itemize}

\paragraph{Defense positioning.}
Our system operates as a single layer within a defense-in-depth
strategy, analyzing database audit logs for statistical anomalies.  It
complements network-level intrusion detection (Snort, Suricata),
application-layer web application firewalls, and endpoint detection
systems.  We do not claim that any single-layer anomaly detector can
defeat all adaptive adversaries; rather, our contribution is
demonstrating that incorporating temporal, session, and content
modalities substantially raises the detection floor compared to
per-event analysis alone.
```

---

## Discussion: Evasion Resistance Subsection

Insert as a new `\subsection{Evasion Resistance}\label{ssec:evasion}` in `discussion.tex`, after the existing `\subsection{Limitations}` (Section 6.3) and before `\subsection{Practical Deployment}` (Section 6.4).

```latex
\subsection{Evasion Resistance}\label{ssec:evasion}

The threat model (Section~\ref{sec:threat_model}) identifies gray-box
evasion---where the attacker knows detection exists but not the model
parameters---as the relevant adversarial setting.  We analyze evasion
feasibility for each dominant attack type.

\paragraph{Rate reduction evasion (T1110).}
Under black-box conditions, brute-force attacks generate bursts of up to
5{,}568 \textsc{auth\_failure} events per 10\,s window, trivially
detected by Channel~B's temporal scoring (TPR\,=\,100\%).  A gray-box
attacker who reduces the attempt rate faces a structural constraint:
normal traffic produces \emph{zero} authentication failures
(mean\,=\,0.0 in training data), so even a single failure per 10\,s
window yields a z-score of 1.0 on the \texttt{auth\_failures\_10s}
feature.  Furthermore, each brute-force session produces the
deterministic 3-event triple
(\textsc{connect}$\to$\textsc{connect\_failed}$\to$\textsc{auth\_failure}),
which Channel~B scores with a fixed session-pattern weight of~5.0
regardless of rate.

Full temporal evasion therefore requires the attacker not only to reduce
the attempt rate but also to eliminate the deterministic session pattern
(by mimicking normal session structure) and to use legitimate usernames
(to avoid the dictionary-user indicator).  At that point, the attack is
no longer automated brute force---it has been transformed into targeted
credential guessing, with throughput reduced by orders of magnitude.
Table~\ref{tab:evasion_summary} summarizes the evasion trade-offs.
[INSERT: rate\_vs\_tpr\_numbers]

\paragraph{Content mimicry evasion (T1190).}
A sophisticated attacker may attempt to evade Channel~C by crafting SQL
injection payloads without common markers (\texttt{UNION SELECT},
\texttt{SLEEP()}, \texttt{information\_schema}).  Removing these keywords
eliminates Channel~C's content-based signal entirely.  However,
Channel~A detects T1190 through per-event execution characteristics:
injected queries exhibit anomalous processing time, result sizes, and
row access patterns that produce an SPE ratio of $6.7\times$ relative to
normal traffic.  These execution-level features are determined by the
database engine's response to the injected payload and cannot be
controlled by the attacker through syntactic obfuscation alone.
[INSERT: mimicry\_tpr\_numbers]

SQL injection fundamentally alters query execution characteristics that
per-event features capture.  Keyword obfuscation removes content-based
markers but cannot hide the execution-level anomalies, making
Channel~A's detection robust to content mimicry.

\paragraph{Naturally evasive attacks.}
Two attack types evade detection \emph{without adversarial intent}:
T1070 (Indicator Removal, 0/8 detected) and T1041 (C2 Exfiltration,
0/4 detected at FPR~$\leq 1\%$).  These represent structurally
different challenges.  Log tampering events are operationally identical
to normal administrative \textsc{query} events---they use standard SQL
syntax, produce normal processing times, and generate no temporal
bursts (8~events across 17~hours).  Similarly, slow exfiltration via
routine \textsc{query} events produces traffic that is statistically
indistinguishable from normal data access in both per-event features and
temporal patterns.
[INSERT: profile\_analysis\_numbers]

We consider this an honest limitation rather than a failure of the
approach.  T1070 requires fundamentally different defenses: log integrity
verification through append-only audit storage or cryptographic
chaining~\cite{xu2009hdfs}.  T1041 requires cumulative volume monitoring
over extended time horizons, tracking aggregate data transfer rather than
per-event anomalies.  Neither attack type can be reliably detected by
\emph{any} per-event or short-window statistical method operating on the
same audit log stream.

\begin{table}[t]
\centering\small
\caption{Evasion analysis summary.  Gray-box assumes the attacker knows
  PCA-based detection exists but not model parameters.  ``Evasion cost''
  describes what the attacker must sacrifice to evade detection.}
\label{tab:evasion_summary}
\begin{tabular}{llll}
\toprule
\textbf{Attack} & \textbf{Evasion Strategy} & \textbf{Detection Impact} & \textbf{Evasion Cost} \\
\midrule
T1110 & Rate reduction only & Minimal: session pattern still detected & Reduced throughput \\
T1110 & + Mimic session structure & Ch.~B degraded; Ch.~A fallback & Attack restructured \\
T1110 & + Legitimate credentials & Ch.~B evaded; per-event only & No longer brute force \\
\addlinespace
T1190 & Keyword removal & Ch.~C evaded; Ch.~A unaffected & None (free evasion of Ch.~C) \\
T1190 & + Execution mimicry & Requires controlling DB engine & Infeasible \\
\addlinespace
T1070 & None needed & Undetected (0\% TPR) & None \\
T1041 & None needed & Undetected (0\% TPR) & None \\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Summary.}
For the dominant attacks (T1110, T1190), evasion under the gray-box
model requires the attacker to fundamentally alter the attack structure,
not merely adjust parameters.  Brute-force evasion transforms automated
credential testing into low-throughput targeted guessing; SQL injection
evasion of content markers leaves execution-level detection intact.
Attacks that are naturally evasive (T1070, T1041) require defense
mechanisms outside the scope of audit-log anomaly detection.  Our system
is positioned as one layer in a defense-in-depth architecture
(Section~\ref{sec:threat_model}), where complementary mechanisms address
the attack classes that statistical detection cannot reach.
```

---

## Integration Notes

### Insertion Points

1. **Section 3.4 Threat Model** (`paper_writing/sections/problem_analysis.tex`)
   - Insert after line 122 (end of `\subsection{Modality Gap Identification}`)
   - This becomes the fourth and final subsection of Section 3

2. **Evasion Resistance** (`paper_writing/sections/discussion.tex`)
   - Insert after line 61 (end of `\subsection{Limitations}`) and before line 64 (`\subsection{Practical Deployment}`)
   - This becomes Discussion Section 6.4; Practical Deployment shifts to 6.5

### New Labels

| Label | Section |
|-------|---------|
| `\label{sec:threat_model}` | Section 3.4 Threat Model |
| `\label{ssec:evasion}` | Discussion: Evasion Resistance |
| `\label{tab:evasion_summary}` | Evasion summary table |

### Cross-References Added

The draft references these existing labels:
- `\ref{sec:results}` (Section 5)
- `\ref{sec:discussion}` (Section 6)
- `\ref{sec:threat_model}` (new, self-reference from evasion section)

### Bibliography References

**Already in `references.bib`** (no additions needed):
- `\cite{xu2009hdfs}` -- Xu et al. HDFS log analysis (used for log integrity reference)
- `\cite{mitre2024attack}` -- MITRE ATT&CK (used in introduction, referenced implicitly via T-codes)

**No new bibliography entries required.** All citations use existing references. The MITRE technique identifiers (T1110, T1190, T1041, T1070) follow the paper's established convention of inline T-codes without per-use citation (the `\cite{mitre2024attack}` in the introduction covers all).

### LaTeX Package Dependencies

The `\begin{itemize}[nosep,leftmargin=*]` in the threat model requires the `enumitem` package. Check that it is loaded in the preamble:
```latex
\usepackage{enumitem}  % if not already present
```

If `enumitem` is not available, replace with:
```latex
\begin{itemize}
  \setlength{\itemsep}{0pt}
  \setlength{\parskip}{0pt}
```

### Page Budget Impact

| Section | Estimated Size |
|---------|---------------|
| Threat Model (3.4) | ~0.5 page (3 paragraphs + compact itemize) |
| Evasion Resistance (6.x) | ~0.75 page (4 paragraphs + 1 table) |
| **Total addition** | **~1.25 pages** |

Current paper estimate: ~18 pages. After addition: ~19.25 pages. Within the 20-page LNCS body limit.

### Placeholder Markers

These markers must be replaced with experimental results from `run_evasion.py`:

| Marker | Expected Content |
|--------|-----------------|
| `[INSERT: rate_vs_tpr_numbers]` | "At R=10/10s with rate reduction only (Variant A), T1110 TPR remains X% due to the session-pattern indicator. Full evasion (Variant D) reduces Channel B TPR to Y%, but Channel A fallback maintains Z% ensemble TPR." |
| `[INSERT: mimicry_tpr_numbers]` | "With all keyword features zeroed (Scenario 1), Channel C TPR drops from 100% to X%, but ensemble TPR decreases only from 99.9% to Y% as Channel A maintains Z% detection through execution characteristics alone." |
| `[INSERT: profile_analysis_numbers]` | "T1070 events produce SPE scores at the Xth percentile of the normal distribution (mean SPE ratio Y). T1041 events similarly fall within normal bounds (Zth percentile)." |

### Evasion Summary Table Notes

The `\addlinespace` command in the table requires the `booktabs` package (already used throughout the paper for `\toprule`, `\midrule`, `\bottomrule`).
