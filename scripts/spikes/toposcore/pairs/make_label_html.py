"""Generate ONE self-contained static `label.html` (file://, zero network, blind pairs, localStorage, JSON export)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REASON_TAGS: tuple[str, ...] = (
    "poles",
    "loops at features",
    "even quads",
    "triangles placement",
    "silhouette",
    "other",
)


def build_label_html(
    pairs_public: list[dict[str, str]],
    *,
    dataset_name: str = "topo_pairs_v01",
    storage_key: str | None = None,
) -> str:
    """Return a single self-contained HTML string embedding ONLY pair_id + relative image path.

    Privacy & blinding invariant:
      - Zero arm names, model names, file paths outside relative sheet path, or metrics embedded.
      - Exported `labels.json` contains ONLY pair_id, choice ('A'|'B'|'='), and optional tag.
    """
    # Strictly sanitize embedded pair list to ONLY pair_id and image
    sanitized = [{"pair_id": str(p["pair_id"]), "image": str(p["image"])} for p in pairs_public]
    skey = storage_key or f"fymesher_{dataset_name}_labels_v1"
    pairs_json = json.dumps(sanitized, separators=(",", ":"))
    tags_json = json.dumps(list(REASON_TAGS), separators=(",", ":"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Topology Pair Labeller — {dataset_name}</title>
<style>
  :root {{
    --bg: #11161d;
    --panel: #1a222d;
    --border: #2c3849;
    --text: #e8eef5;
    --muted: #93a4ba;
    --accentA: #3b82f6;
    --accentB: #f59e0b;
    --accentEq: #10b981;
    --tagBg: #243041;
    --tagAct: #6366f1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 12px 16px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    gap: 10px;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
  }}
  .title-group {{ display: flex; align-items: baseline; gap: 12px; }}
  .pair-id {{ font-size: 1.25rem; font-weight: 700; letter-spacing: 0.03em; }}
  .progress-text {{ color: var(--muted); font-size: 0.92rem; }}
  .bar-wrap {{
    flex: 1 1 180px;
    max-width: 340px;
    height: 10px;
    background: #0d1117;
    border-radius: 99px;
    overflow: hidden;
    border: 1px solid var(--border);
  }}
  .bar-fill {{ height: 100%; width: 0%; background: linear-gradient(90deg, #3b82f6, #10b981); transition: width 0.15s; }}
  .actions {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  button {{
    background: var(--tagBg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 0.88rem;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s, transform 0.06s;
  }}
  button:hover {{ background: #2d3c52; }}
  button:active {{ transform: translateY(1px); }}
  button.primary {{ background: #2563eb; border-color: #3b82f6; font-weight: 600; }}
  button.primary:hover {{ background: #1d4ed8; }}
  button.danger {{ border-color: #7f1d1d; color: #fca5a5; }}
  .stage {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0b0f14;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px;
    min-height: 360px;
    overflow: hidden;
  }}
  .stage img {{
    max-width: 100%;
    max-height: calc(100vh - 215px);
    object-fit: contain;
    display: block;
    border-radius: 4px;
    user-select: none;
  }}
  .controls {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .choices {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  .choice-btn {{
    padding: 9px 22px;
    font-size: 1rem;
    font-weight: 700;
    min-width: 130px;
  }}
  .choice-btn.active-A {{ background: var(--accentA); border-color: #93c5fd; color: #fff; }}
  .choice-btn.active-B {{ background: var(--accentB); border-color: #fde68a; color: #111; }}
  .choice-btn.active-Eq {{ background: var(--accentEq); border-color: #a7f3d0; color: #052e16; }}
  .tags {{ display: flex; gap: 7px; align-items: center; flex-wrap: wrap; }}
  .tags-label {{ color: var(--muted); font-size: 0.85rem; margin-right: 4px; }}
  .tag-btn {{ padding: 5px 10px; font-size: 0.84rem; }}
  .tag-btn.active {{ background: var(--tagAct); border-color: #a5b4fc; color: #fff; font-weight: 600; }}
  .nav {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  .kbd {{
    display: inline-block;
    padding: 1px 5px;
    margin-right: 5px;
    font-size: 0.78rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    background: rgba(0, 0, 0, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 4px;
  }}
  .hint {{ color: var(--muted); font-size: 0.8rem; }}
  .banner {{
    display: none;
    background: #1e3a2f;
    border: 1px solid #10b981;
    color: #d1fae5;
    padding: 8px 14px;
    border-radius: 6px;
    font-size: 0.9rem;
    justify-content: space-between;
    align-items: center;
  }}
  .banner.show {{ display: flex; }}
  label.toggle {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.84rem; color: var(--muted); cursor: pointer; }}
</style>
</head>
<body>
<header>
  <div class="title-group">
    <span class="pair-id" id="pairTitle">Pair —</span>
    <span class="progress-text" id="progressText">0 / 0 labelled</span>
  </div>
  <div class="bar-wrap"><div class="bar-fill" id="barFill"></div></div>
  <div class="actions">
    <button id="btnNextUnlabelled" title="Jump to next unlabelled pair (U)"><span class="kbd">U</span>Next Unlabelled</button>
    <button id="btnImport" title="Resume from an existing labels.json">Import JSON</button>
    <input type="file" id="fileImport" accept=".json,application/json" style="display:none">
    <button class="primary" id="btnExport">Export labels.json</button>
    <button class="danger" id="btnReset" title="Clear saved progress">Reset</button>
  </div>
</header>

<div class="banner" id="sittingBanner">
  <span id="sittingMsg"></span>
  <button id="btnDismissBanner">Dismiss</button>
</div>

<div class="stage">
  <img id="sheetImg" alt="Pair comparison sheet">
</div>

<div class="controls">
  <div class="row">
    <div class="choices">
      <button class="choice-btn" id="btnA"><span class="kbd">A</span>Side A (Left)</button>
      <button class="choice-btn" id="btnEq"><span class="kbd">=</span>No Preference</button>
      <button class="choice-btn" id="btnB"><span class="kbd">B</span>Side B (Right)</button>
    </div>
    <div class="nav">
      <label class="toggle"><input type="checkbox" id="chkAutoNext"> Auto-next on A/B/=</label>
      <button id="btnPrev"><span class="kbd">&larr;</span>Prev</button>
      <button id="btnNext">Next<span class="kbd" style="margin-left:5px;margin-right:0;">&rarr;</span></button>
    </div>
  </div>
  <div class="row">
    <div class="tags" id="tagsWrap">
      <span class="tags-label">Optional reason tag:</span>
    </div>
    <span class="hint">Keys: <b>A</b>=Left, <b>B</b>=Right, <b>=</b>=Tie, <b>1-6</b>=Tag, <b>&larr;/&rarr;</b> or <b>Space/Enter</b>=Navigate, <b>U</b>=Next unlabelled</span>
  </div>
</div>

<script>
(() => {{
  const DATASET = {json.dumps(dataset_name)};
  const STORAGE_KEY = {json.dumps(skey)};
  const PAIRS = {pairs_json};
  const TAGS = {tags_json};

  let idx = 0;
  let store = {{}};
  let sittingShown = false;

  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {{
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") store = parsed;
    }}
  }} catch (e) {{}}

  const $ = (id) => document.getElementById(id);
  const elTitle = $("pairTitle");
  const elProg = $("progressText");
  const elBar = $("barFill");
  const elImg = $("sheetImg");
  const btnA = $("btnA");
  const btnB = $("btnB");
  const btnEq = $("btnEq");
  const btnPrev = $("btnPrev");
  const btnNext = $("btnNext");
  const chkAuto = $("chkAutoNext");
  const tagsWrap = $("tagsWrap");
  const elBanner = $("sittingBanner");
  const elBannerMsg = $("sittingMsg");

  // Build reason tag buttons
  const tagButtons = [];
  TAGS.forEach((tag, i) => {{
    const b = document.createElement("button");
    b.className = "tag-btn";
    b.dataset.tag = tag;
    b.innerHTML = `<span class="kbd">${{i + 1}}</span>${{tag}}`;
    b.addEventListener("click", () => toggleTag(tag));
    tagsWrap.appendChild(b);
    tagButtons.push(b);
  }});

  function saveStore() {{
    try {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
    }} catch (e) {{}}
  }}

  function labelledCount() {{
    let n = 0;
    for (const p of PAIRS) {{
      if (store[p.pair_id] && store[p.pair_id].choice) n++;
    }}
    return n;
  }}

  function firstUnlabelled(fromIdx) {{
    for (let k = 0; k < PAIRS.length; k++) {{
      const j = (fromIdx + k) % PAIRS.length;
      if (!store[PAIRS[j].pair_id] || !store[PAIRS[j].pair_id].choice) return j;
    }}
    return -1;
  }}

  function render() {{
    if (!PAIRS.length) {{
      elTitle.textContent = "No pairs";
      return;
    }}
    const p = PAIRS[idx];
    const rec = store[p.pair_id] || {{}};
    const nDone = labelledCount();
    elTitle.textContent = `Pair ${{p.pair_id}}  (${{idx + 1}} / ${{PAIRS.length}})`;
    elProg.textContent = `${{nDone}} / ${{PAIRS.length}} labelled`;
    elBar.style.width = `${{(100 * nDone) / PAIRS.length}}%`;

    if (elImg.getAttribute("src") !== p.image) {{
      elImg.src = p.image;
    }}
    // Preload next image for instant switching
    if (idx + 1 < PAIRS.length) {{
      const pre = new Image();
      pre.src = PAIRS[idx + 1].image;
    }}

    btnA.className = "choice-btn" + (rec.choice === "A" ? " active-A" : "");
    btnB.className = "choice-btn" + (rec.choice === "B" ? " active-B" : "");
    btnEq.className = "choice-btn" + (rec.choice === "=" ? " active-Eq" : "");

    for (const b of tagButtons) {{
      b.className = "tag-btn" + (rec.tag === b.dataset.tag ? " active" : "");
    }}

    btnPrev.disabled = idx === 0;
    btnNext.disabled = idx === PAIRS.length - 1;

    if (nDone === Math.floor(PAIRS.length / 2) && !sittingShown && PAIRS.length >= 20) {{
      sittingShown = true;
      elBannerMsg.textContent = `Halfway checkpoint (${{nDone}} / ${{PAIRS.length}}) — good place to pause between sittings and export a backup.`;
      elBanner.classList.add("show");
    }} else if (nDone === PAIRS.length) {{
      elBannerMsg.textContent = `All ${{PAIRS.length}} pairs labelled! Click "Export labels.json" to download your choices.`;
      elBanner.classList.add("show");
    }}
  }}

  function setChoice(ch) {{
    const p = PAIRS[idx];
    const prev = store[p.pair_id] || {{}};
    store[p.pair_id] = {{ choice: ch, tag: prev.tag || null }};
    saveStore();
    render();
    if (chkAuto.checked && idx < PAIRS.length - 1) {{
      setTimeout(() => {{ idx = Math.min(PAIRS.length - 1, idx + 1); render(); }}, 120);
    }}
  }}

  function toggleTag(tag) {{
    const p = PAIRS[idx];
    const prev = store[p.pair_id] || {{ choice: null, tag: null }};
    const nextTag = prev.tag === tag ? null : tag;
    store[p.pair_id] = {{ choice: prev.choice || null, tag: nextTag }};
    saveStore();
    render();
  }}

  function exportLabels() {{
    const out = [];
    for (const p of PAIRS) {{
      const rec = store[p.pair_id];
      if (rec && rec.choice) {{
        const row = {{ pair_id: p.pair_id, choice: rec.choice }};
        if (rec.tag) row.tag = rec.tag;
        out.push(row);
      }}
    }}
    const payload = {{
      schema: "fymesher.topo_pair_labels/1",
      dataset: DATASET,
      labels: out,
    }};
    const blob = new Blob([JSON.stringify(payload, null, 2) + "\\n"], {{ type: "application/json" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "labels.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }}

  btnA.addEventListener("click", () => setChoice("A"));
  btnB.addEventListener("click", () => setChoice("B"));
  btnEq.addEventListener("click", () => setChoice("="));
  btnPrev.addEventListener("click", () => {{ if (idx > 0) {{ idx--; render(); }} }});
  btnNext.addEventListener("click", () => {{ if (idx < PAIRS.length - 1) {{ idx++; render(); }} }});
  $("btnNextUnlabelled").addEventListener("click", () => {{
    const j = firstUnlabelled(idx + 1);
    if (j >= 0) {{ idx = j; render(); }}
  }});
  $("btnExport").addEventListener("click", exportLabels);
  $("btnDismissBanner").addEventListener("click", () => elBanner.classList.remove("show"));
  $("btnReset").addEventListener("click", () => {{
    if (confirm("Clear all saved labels in this browser's localStorage?")) {{
      store = {{}};
      saveStore();
      idx = 0;
      render();
    }}
  }});
  $("btnImport").addEventListener("click", () => $("fileImport").click());
  $("fileImport").addEventListener("change", (ev) => {{
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {{
      try {{
        const data = JSON.parse(String(reader.result));
        const arr = Array.isArray(data) ? data : (data.labels || []);
        for (const r of arr) {{
          if (r && r.pair_id && ["A", "B", "="].includes(r.choice)) {{
            store[r.pair_id] = {{ choice: r.choice, tag: r.tag || null }};
          }}
        }}
        saveStore();
        const j = firstUnlabelled(0);
        if (j >= 0) idx = j;
        render();
      }} catch (e) {{
        alert("Could not parse labels JSON: " + e);
      }}
    }};
    reader.readAsText(f);
    ev.target.value = "";
  }});

  document.addEventListener("keydown", (ev) => {{
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const k = ev.key;
    if (k === "a" || k === "A") {{ ev.preventDefault(); setChoice("A"); }}
    else if (k === "b" || k === "B") {{ ev.preventDefault(); setChoice("B"); }}
    else if (k === "=") {{ ev.preventDefault(); setChoice("="); }}
    else if (k >= "1" && k <= String(TAGS.length)) {{
      ev.preventDefault();
      toggleTag(TAGS[Number(k) - 1]);
    }} else if (k === "ArrowRight" || k === "Enter" || k === " ") {{
      ev.preventDefault();
      if (idx < PAIRS.length - 1) {{ idx++; render(); }}
    }} else if (k === "ArrowLeft") {{
      ev.preventDefault();
      if (idx > 0) {{ idx--; render(); }}
    }} else if (k === "u" || k === "U") {{
      ev.preventDefault();
      const j = firstUnlabelled(idx + 1);
      if (j >= 0) {{ idx = j; render(); }}
    }}
  }});

  // Start on first unlabelled pair when resuming
  const start = firstUnlabelled(0);
  if (start >= 0) idx = start;
  render();
}})();
</script>
</body>
</html>
"""


def write_label_html(manifest_path: Path, out_html: Path) -> Path:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = str(data.get("dataset", "topo_pairs_v01"))
    pairs_public = [
        {"pair_id": p["pair_id"], "image": p["sheet_rel"]}
        for p in data["pairs"]
    ]
    html = build_label_html(pairs_public, dataset_name=dataset)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate self-contained file:// label.html from pairs manifest.")
    ap.add_argument("manifest_json", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args(argv)
    write_label_html(args.manifest_json, args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
