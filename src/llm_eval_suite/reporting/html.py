"""Standalone HTML report: one self-contained file with inline CSS and no scripts."""

from pathlib import Path

from jinja2 import Environment, select_autoescape

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import Run

ATTRIBUTION = "Evaluated with LLM Eval Suite"

_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eval report: {{ run.suite_name }} ({{ run.id }})</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 20px;color:#1f2328}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 10px;
border-bottom:1px solid #d0d7de;vertical-align:top}th{background:#f6f8fa}
.pass{color:#1a7f37;font-weight:600}.fail{color:#cf222e;font-weight:600}.muted{color:#57606a}
.card{border:1px solid #d0d7de;border-radius:6px;padding:10px 14px;margin:12px 0}
pre{background:#f6f8fa;padding:8px;border-radius:4px;white-space:pre-wrap;margin:4px 0}
footer{margin-top:32px;text-align:center}
</style></head><body>
<h1>{{ run.suite_name }}</h1>
<p class="muted">Run {{ run.id }} · target {{ run.target }} · status {{ run.status.value }}
{% if run.started_at %} · {{ run.started_at.strftime("%Y-%m-%d %H:%M") }}{% endif %}</p>
<h2 class="{{ 'pass' if passed == total else 'fail' }}">
{{ rate }} pass rate ({{ passed }} of {{ total }} cases)
{% if run.unsure_count() > 0 %}<p>{{ run.unsure_count() }} case(s) with an unsure check (counted as failed).</p>{% endif %}</h2>
<h3>Evaluators</h3>
<table><tr><th>Evaluator</th><th>Mean score</th><th>Passed</th></tr>
{% for e in evaluators %}<tr><td>{{ e.name }}</td><td>{{ e.mean }}</td><td>{{ e.passed }}/{{ e.total }}</td></tr>
{% endfor %}</table>
<h3>Cases</h3>
{% for c in run.case_results %}
<div class="card"><strong>{{ c.case_id }}</strong>
<span class="{{ 'pass' if c.passed else 'fail' }}">{{ "pass" if c.passed else "FAIL" }}</span>
{% if c.output.error %}<pre class="fail">Error: {{ c.output.error }}</pre>
{% else %}<pre>{{ c.output.text }}</pre>{% endif %}
<table>{% for r in c.results %}<tr><td>{{ r.evaluator }}</td>
<td class="{{ 'pass' if r.passed else 'fail' }}">{{ "pass" if r.passed else "fail" }}</td>
<td>{{ (r.score * 100)|round|int }}%</td><td class="muted">{{ r.reason }}</td></tr>
{% endfor %}</table></div>
{% endfor %}
{% if attribution %}<footer class="muted">{{ attribution }}</footer>{% endif %}
</body></html>
"""

_env = Environment(autoescape=select_autoescape(default=True), trim_blocks=False)
_template = _env.from_string(_TEMPLATE)


def render_html(run: Run, *, attribution: str | None = ATTRIBUTION) -> str:
    """Render ``run`` as one standalone HTML document."""
    per_evaluator: dict[str, list[tuple[float, bool]]] = {}
    for case in run.case_results:
        for result in case.results:
            per_evaluator.setdefault(result.evaluator, []).append((result.score, result.passed))
    evaluators = [
        {
            "name": name,
            "mean": f"{sum(s for s, _ in items) / len(items):.2f}",
            "passed": sum(1 for _, p in items if p),
            "total": len(items),
        }
        for name, items in sorted(per_evaluator.items())
    ]
    total = len(run.case_results)
    return _template.render(
        run=run,
        evaluators=evaluators,
        total=total,
        passed=sum(1 for c in run.case_results if c.passed),
        rate=f"{round(run.pass_rate() * 100)}%",
        attribution=attribution,
    )


class HtmlExporter:
    """Exporter plugin writing a standalone HTML report."""

    name = "html"

    def export(self, run: Run, dest: Path) -> Path:
        path = dest / f"{run.id}.html" if dest.is_dir() else dest
        try:
            path.write_text(render_html(run), encoding="utf-8")
        except OSError as exc:
            raise LLMEvalError(f"Cannot write report to {path}: {exc}") from exc
        return path
