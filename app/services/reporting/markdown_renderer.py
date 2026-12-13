"""Deterministic Markdown renderer built directly from a validated MarketBrief.

Because both JSON and Markdown are rendered from the exact same validated
``MarketBrief`` object, the two output formats can never drift or report
conflicting statistics.
"""

from __future__ import annotations

from typing import Optional

from app.models.market_brief import MarketBrief
from app.services.reporting.recommendations import format_currency_amount


def _fmt_money(amount: Optional[float], currency: Optional[str]) -> str:
    if amount is None:
        return "Unavailable"
    return format_currency_amount(amount, currency)


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a client-ready Markdown report covering all required sections + Features A & B."""
    lines: list[str] = []
    role = brief.request.role
    location = brief.request.location

    # 1. Project & role heading
    lines.append(f"# HireStack Market Intelligence Brief: {role} — {location}")
    lines.append("")
    lines.append("> *Talent market intelligence before the job ad.*")
    lines.append("")
    lines.append(
        f"- **Run ID:** `{brief.run_id or 'N/A'}`  "
        f"- **Report Status:** `{brief.report_status}`  "
        f"- **Generated (UTC):** `{brief.generated_at_utc or 'N/A'}`"
    )
    lines.append("")

    # 2. Summary
    lines.append("## 1. Summary")
    lines.append("")
    lines.append(brief.summary)
    lines.append("")

    # 3. Market Demand
    lines.append("## 2. Market Demand & Volume")
    lines.append("")
    demand = brief.demand_and_volume
    if demand is not None:
        lines.append(f"- **Total Relevant Postings:** {demand.total_relevant_postings}")
        lines.append(f"- **Recent Postings (Last 7 Days):** {demand.recent_postings_count}")
        lines.append(
            f"- **Dated Postings:** {demand.dated_postings_count} "
            f"({demand.date_coverage_pct:.1f}% date coverage; {demand.missing_date_count} missing)"
        )
        lines.append(f"- **Unique Employers:** {demand.unique_employers_count}")
        if demand.employer_concentration_top3_pct is not None:
            lines.append(
                f"- **Top-3 Employer Concentration:** {demand.employer_concentration_top3_pct:.1f}%"
            )
        if demand.top_employers:
            lines.append("")
            lines.append("### Top Hiring Employers")
            lines.append("")
            lines.append("| Employer | Postings |")
            lines.append("| :--- | :---: |")
            for emp in demand.top_employers[:10]:
                lines.append(f"| {emp.get('company', 'Unknown')} | {emp.get('posting_count', 0)} |")
    else:
        lines.append("Demand metrics were unavailable for this run.")
    lines.append("")

    # 4. Compensation
    lines.append("## 3. Compensation")
    lines.append("")
    comp = brief.compensation
    if comp is not None:
        lines.append(
            f"- **Non-Predicted Salary Rate:** {comp.disclosure_rate_pct:.1f}% "
            f"({comp.employer_disclosed_count} of {comp.total_postings} postings)"
        )
        lines.append(f"- **Comparable Observations Used:** {comp.valid_comparable_count}")
        lines.append(f"- **Reporting Currency / Period:** {comp.reporting_currency or 'Unavailable'} / {comp.reporting_period}")
        if comp.valid_comparable_count < 3:
            insufficient_msg = "Insufficient comparable data (< 3 non-predicted observations)"
            lines.append(f"- **Median Salary:** {insufficient_msg}")
            lines.append(f"- **Middle 50% Range (p25–p75):** {insufficient_msg}")
            lines.append(f"- **Min / Max Comparable:** {insufficient_msg}")
        else:
            lines.append(f"- **Median Salary:** {_fmt_money(comp.median_salary, comp.reporting_currency)}")
            if comp.middle_50_range and len(comp.middle_50_range) == 2:
                low_s = _fmt_money(comp.middle_50_range[0], comp.reporting_currency)
                high_s = _fmt_money(comp.middle_50_range[1], comp.reporting_currency)
                lines.append(f"- **Middle 50% Range (p25–p75):** {low_s} – {high_s}")
            else:
                lines.append("- **Middle 50% Range (p25–p75):** Unavailable")
            lines.append(
                f"- **Min / Max Comparable:** {_fmt_money(comp.min_salary, comp.reporting_currency)} – "
                f"{_fmt_money(comp.max_salary, comp.reporting_currency)}"
            )
        lines.append(
            f"- **Separated Provenance Counts:** {comp.predicted_salary_count} Adzuna-predicted, "
            f"{comp.unknown_provenance_count} unknown provenance, {comp.no_salary_count} no salary"
        )
        if comp.normalization_notes:
            lines.append("")
            for note in comp.normalization_notes:
                lines.append(f"- *Note:* {note}")
    else:
        lines.append("Compensation metrics were unavailable for this run.")
    lines.append("")

    # 5. Skills
    lines.append("## 4. Skills Intelligence")
    lines.append("")
    if brief.skills:
        lines.append("| Skill | Postings | % of Market | Confidence |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for sf in brief.skills[:15]:
            lines.append(
                f"| {sf.skill} | {sf.posting_count}/{sf.total_postings} | "
                f"{sf.percentage:.1f}% | {sf.confidence or 'Low'} |"
            )
    else:
        lines.append("No skills were extracted from the collected postings.")
    top_skill_pct = max((sf.percentage for sf in brief.skills), default=0.0)
    if brief.run_notes.postings_analysed > 0 and (
        brief.run_notes.analysis_coverage_pct < 80.0
        or not brief.skills
        or top_skill_pct < 25.0
    ):
        lines.append("")
        lines.append(
            "- *Limitation Note:* Skill coverage and extracted skill counts are limited because Adzuna "
            "provides snippet-length descriptions rather than guaranteed full job descriptions."
        )
    lines.append("")

    # 6. Insights & Confidence
    lines.append("## 5. Market Insights & Confidence")
    lines.append("")
    if brief.insights:
        for ins in brief.insights:
            posting_word = "posting" if ins.supporting_posting_count == 1 else "postings"
            lines.append(
                f"- **[{ins.confidence.value} Confidence | {ins.supporting_posting_count} supporting {posting_word}]** "
                f"{ins.finding}"
            )
            if ins.basis:
                lines.append(f"  - *Basis:* {ins.basis}")
            if ins.evidence_ids:
                preview = ", ".join(f"`{eid}`" for eid in ins.evidence_ids[:5])
                suffix = f" (+{len(ins.evidence_ids) - 5} more)" if len(ins.evidence_ids) > 5 else ""
                lines.append(f"  - *Evidence IDs:* {preview}{suffix}")
    else:
        lines.append("No evidence-backed insights could be generated from the collected sample.")
    lines.append("")

    # 7. Recommendations
    lines.append("## 6. Recommendations")
    lines.append("")
    rec = brief.recommendations
    lines.append(f"- **Suggested Job Title:** {rec.suggested_job_title}")
    if rec.title_rationale:
        lines.append(f"  - *{rec.title_rationale}*")
    lines.append(f"- **Suggested Salary Band:** {rec.suggested_salary_band}")
    if rec.salary_band_note:
        lines.append(f"  - *{rec.salary_band_note}*")
    lines.append(
        "- **Top Skills to Lead With:** "
        + (", ".join(rec.recommended_skills) if rec.recommended_skills else "None identified")
    )
    lines.append("")

    # 8. Hiring Outlook
    lines.append("## 7. Hiring Outlook")
    lines.append("")
    lines.append(f"- **Classification:** **{brief.hiring_outlook.classification.value}**")
    lines.append(f"- **Reason:** {brief.hiring_outlook.reason}")
    lines.append(
        "- *Methodology Note:* This classification reflects **posting-side employer demand pressure** "
        "only — job advertisements do not measure candidate supply, applicant volume, or actual time-to-hire."
    )
    lines.append("")

    # 9. Feature A: Title-Variant & Work-Mode Breakdown
    if brief.title_and_work_mode_breakdown:
        lines.append("## 8. Title-Variant & Work-Mode Breakdown")
        lines.append("")
        title_slices = [s for s in brief.title_and_work_mode_breakdown if s.dimension == "title_variant"]
        mode_slices = [s for s in brief.title_and_work_mode_breakdown if s.dimension == "work_mode"]
        if title_slices:
            lines.append("### Title Variants")
            lines.append("")
            lines.append("| Title Variant | Postings | Share | Median Comparable Salary | Salary Obs. |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for s in title_slices:
                slice_salary = (
                    "Insufficient (< 3 obs.)"
                    if 0 < s.salary_disclosed_count < 3
                    else _fmt_money(s.median_salary, s.reporting_currency)
                )
                lines.append(
                    f"| {s.label} | {s.posting_count} | {s.percentage:.1f}% | "
                    f"{slice_salary} | {s.salary_disclosed_count} |"
                )
            lines.append("")
        if mode_slices:
            lines.append("### Work Modes")
            lines.append("")
            lines.append("| Work Mode | Postings | Share | Median Comparable Salary | Salary Obs. |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for s in mode_slices:
                slice_salary = (
                    "Insufficient (< 3 obs.)"
                    if 0 < s.salary_disclosed_count < 3
                    else _fmt_money(s.median_salary, s.reporting_currency)
                )
                lines.append(
                    f"| {s.label} | {s.posting_count} | {s.percentage:.1f}% | "
                    f"{slice_salary} | {s.salary_disclosed_count} |"
                )
            lines.append("")

    # 10. Feature B: Job Description Lead or Market-Gap Audit
    if brief.job_description is not None:
        lines.append("## 9. Job Description Support")
        lines.append("")
        if brief.job_description.mode == "generated_lead" and brief.job_description.job_ad_lead:
            lead = brief.job_description.job_ad_lead
            lines.append(f"### Client-Ready Job Ad Lead ({lead.recommended_title})")
            lines.append("")
            lines.append(f"> {lead.draft_notice}")
            lines.append("")
            lines.append(lead.opening_description)
            lines.append("")
            lines.append(f"- **Market Positioning:** {lead.role_positioning}")
            lines.append(f"- **Compensation Statement:** {lead.compensation_statement}")
            lines.append(f"- **Work Arrangement:** {lead.work_arrangement_note}")
            if lead.top_skills:
                lines.append("- **Priority Skills:** " + ", ".join(lead.top_skills))
        elif brief.job_description.mode == "existing_jd_audit" and brief.job_description.jd_audit:
            audit = brief.job_description.jd_audit
            lines.append("### Existing Job Description Market-Gap Audit")
            lines.append("")
            lines.append(f"- **Salary Transparency:** {audit.salary_transparency.assessment}")
            if audit.market_required_skills:
                lines.append("")
                lines.append("| Market Skill | Market Demand | Existing JD Status |")
                lines.append("| :--- | :---: | :---: |")
                for item in audit.market_required_skills:
                    lines.append(
                        f"| {item.skill} | {item.market_posting_count} ({item.market_percentage:.1f}%) | "
                        f"`{item.status}` |"
                    )
            if audit.suggested_improvements:
                lines.append("")
                lines.append("**Suggested Improvements:**")
                for sug in audit.suggested_improvements:
                    lines.append(f"- {sug}")
        lines.append("")

    # 11. Run Notes, Assumptions & Limitations
    lines.append("## 10. Run Notes, Assumptions & Limitations")
    lines.append("")
    rn = brief.run_notes
    lines.append(f"- **Postings Analysed:** {rn.postings_analysed}")
    lines.append(f"- **Skill Extraction Coverage:** {rn.analysis_coverage_pct:.1f}%")
    if rn.questions_asked:
        lines.append("- **Clarification Q&A:**")
        for idx, q in enumerate(rn.questions_asked):
            ans = rn.answers_received[idx] if idx < len(rn.answers_received) else "(no answer)"
            lines.append(f"  - Q: {q} -> A: {ans}")
    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    if rn.limitations or rn.search_limitations:
        lines.append("- **Limitations:**")
        for lim in [*rn.search_limitations, *rn.limitations]:
            lines.append(f"  - {lim}")
    if rn.failed_batches:
        lines.append(f"- **Failed Analysis Batches:** {', '.join(rn.failed_batches)}")
    lines.append("")

    # 12. Evidence References
    lines.append("## 11. Evidence References")
    lines.append("")
    if brief.evidence_references:
        for ref in brief.evidence_references[:20]:
            url_part = f" — {ref.original_url}" if ref.original_url else ""
            lines.append(
                f"- `{ref.posting_id}`: **{ref.title}** ({ref.company or 'Unknown company'}, "
                f"{ref.location or 'Unknown location'}){url_part}"
            )
        total_refs = len(brief.evidence_references)
        if total_refs > 20:
            lines.append("")
            lines.append(
                f"(Showing first 20 of {total_refs} references; all {total_refs} are listed in brief.json)"
            )
    else:
        lines.append("No posting evidence references available.")
    lines.append("")

    return "\n".join(lines).strip() + "\n"
