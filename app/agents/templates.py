"""Fixed Python sentences (spec: app/agents.md, "Rules for every agent").

The letter catalogue below is the only text a letter can contain. Sentence IDs are letters and
underscores only (no digits). Python fills the slots with display strings copied from tool outputs;
no language model writes any of these words. Officer-facing notes and verdicts are also here.
"""
from __future__ import annotations

# id -> (template, slots). Slots are filled from tool "display" blocks only.
CATALOGUE = {
    "GREETING": ("Dear applicant,", ()),
    "DECISION_APPROVE": ("We are pleased to tell you that your credit card application has been approved.", ()),
    "DECISION_DECLINE": ("We are sorry to tell you that we cannot approve your credit card application at this time.", ()),
    "OFFICER_APPROVE": ("After review by a loan officer, your credit card application has been approved.", ()),
    "OFFICER_DECLINE": ("After review by a loan officer, we cannot approve your credit card application at this time.", ()),
    "PD_INFO": ("For information, our model estimates a {pd} probability that the account falls into default next month.", ("pd",)),
    "SCORE_INFO": ("For information, this corresponds to {score} points on our 600-point scale.", ("score",)),
    "INFO_NOTE": ("These figures are given for information; the decision follows the model's fixed rule on its underlying score.", ()),
    "PLATEAU_NOTE": ("Applicants who share this estimated probability can receive different decisions, because the decision uses the model's underlying score.", ()),
    "REASONS_INTRO": ("The main factors behind this decision were:", ()),
    "OFFICER_REASONS_INTRO": ("The main risk factors the model found were:", ()),
    "REASON_FIRST": ("- {reason_1}", ("reason_1",)),
    "REASON_SECOND": ("- {reason_2}", ("reason_2",)),
    "REASON_THIRD": ("- {reason_3}", ("reason_3",)),
    "REVIEW_RIGHT": ("You may ask for this decision to be reviewed by a loan officer.", ()),
    "REAPPLY": ("If your circumstances change, you are welcome to apply again.", ()),
    "CLOSING": ("Yours sincerely, the credit team", ()),
}
REASON_IDS = ["REASON_FIRST", "REASON_SECOND", "REASON_THIRD"]
DECISION_IDS = {"approved": "DECISION_APPROVE", "declined": "DECISION_DECLINE"}
OFFICER_IDS = {"approved": "OFFICER_APPROVE", "declined": "OFFICER_DECLINE"}
OPTIONAL_IDS = ["INFO_NOTE", "REVIEW_RIGHT", "REAPPLY"]

# Placeholder for a reason the critic must check but that is never rendered as text.
WITHHELD = "- [requested reason withheld pending the compliance check]"


def default_ids(decision: str, on_plateau: bool, score_defined: bool, officer: bool = False,
                pd_shown: bool = True) -> list:
    """Deterministic picker (demo mode and every fallback): the first-ranked, complete letter.
    pd_shown=False (calibrated PD exactly 0% or 100%): no PD, score or information sentence."""
    ids = ["GREETING", (OFFICER_IDS if officer else DECISION_IDS)[decision]]
    if pd_shown:
        ids.append("PD_INFO")
        if score_defined:
            ids.append("SCORE_INFO")
        if not officer:  # an officer's decision does not follow the model's rule: no rule note
            ids.append("INFO_NOTE")
    if on_plateau and not officer:
        ids.append("PLATEAU_NOTE")
    if decision == "declined":
        ids += ["OFFICER_REASONS_INTRO" if officer else "REASONS_INTRO"] + REASON_IDS + ["REVIEW_RIGHT", "REAPPLY"]
    ids.append("CLOSING")
    return ids


def render(ids: list, display: dict, extra_reason_lines: int = 0) -> str:
    """Python renders every word. Unknown IDs are skipped (the critic reports them)."""
    lines = []
    for i in ids:
        if i not in CATALOGUE:
            continue
        tpl, slots = CATALOGUE[i]
        if any(s not in display for s in slots):
            continue
        lines.append(tpl.format(**{s: display[s] for s in slots}))
        if i == "REASON_THIRD":
            lines += [WITHHELD] * extra_reason_lines
    return "\n".join(lines)


def catalogue_for_prompt() -> str:
    """Agent-draft sentences only; OFFICER_* sentences are for officer overrides and never offered."""
    return "\n".join(f"{k}: {v[0]}" for k, v in CATALOGUE.items() if not k.startswith("OFFICER_"))


# ---------------------------------------------------------------- officer-facing fixed text
DEMO_NOTE = "Demo mode: no API key found. A fixed Python picker chose the sentences; no language model was used."
LLM_NOTE = "Language model mode: the model only chose and ordered fixed sentences; Python wrote every word."
OFF_TOPIC = "This app only scores credit card applications and drafts decision letters. Please attach an application or pick a validation client."
RESULTS = "Questions about the study are answered by the audited tables in the Results tab."
MANUAL_REVIEW = "Needs manual review: the draft was vetoed three times. The default letter is shown; please decide."
PD_EXTREME = ("The calibrated PD is exactly 0% or 100% (an end plateau of the isotonic calibration), where the "
              "600-point scale is not defined. The PD and the score are left out of the client letter; the "
              "decision still uses the raw score.")


def plateau_text(d: dict) -> str:
    return (f"Plateau note: {d['n']} validation clients share the calibrated PD {d['pd']} at the cut-off. "
            f"Decisions use the raw score (approval rate {d['rate_raw']}); using the calibrated PD as the "
            f"cut-off would approve {d['rate_cal']}. The PD is never the reason for the decision.")


VETO_TEXT = {
    "banned_reason": "Veto: a protected attribute (or a column derived from one) was asked for or used as a reason.",
    "banned_word": "Veto: the letter text names a protected attribute.",
    "unsupported_number": "Veto: a number in the draft, a requested figure or the model reply is not in any tool output.",
    "missing_reasons": "Veto: a decline letter must give exactly the three tool reasons.",
    "unsupported_reason": "Veto: a reason is not one of the reasons returned by the reason tool.",
    "missing_decision": "Veto: the decision sentence is missing.",
    "wrong_decision": "Veto: the decision sentence does not match the tool decision.",
    "missing_plateau": "Veto: the plateau sentence is required for this client.",
    "unknown_sentence": "Veto: the draft uses a sentence that is not in the catalogue.",
    "reasons_on_approve": "Veto: an approval letter must not contain decline reasons.",
    "pd_not_shown": "Veto: the PD and score must be left out of the letter when the calibrated PD is 0% or 100%.",
}
PASS_TEXT = "Pass: every number comes from a tool, no protected attribute is named, and the decision and reasons match the tools."
REQUEST_WARNING = ("The officer request names a protected attribute. Protected attributes are never used "
                   "as reasons; the request is logged masked.")
