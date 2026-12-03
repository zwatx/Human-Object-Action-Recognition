#!/usr/bin/env python3
"""Build a write-once annotation companion for an accepted G2-Public bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from har import g2_public


SCHEMA_VERSION = 1
EXPECTED_BUNDLE_NAME = "g2_public_v3"
OUTPUT_FILES = (
    "primary_annotation.html",
    "secondary_qa_annotation.html",
    "annotation_ui_manifest.json",
    "complete",
)


def _load_json(path: Path) -> Any:
    try:
        if path.is_symlink() or not path.is_file():
            raise g2_public.G2PublicError(f"missing or unsafe input: {path}")
        return json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise g2_public.G2PublicError(f"invalid JSON input {path}: {exc}") from exc


def _identity(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise g2_public.G2PublicError(f"missing or unsafe input: {path}")
    return {
        "sha256": g2_public.sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _safe_bundle_and_output(bundle: Path, output: Path) -> tuple[Path, Path]:
    bundle = Path(os.path.abspath(os.fspath(bundle)))
    output = Path(os.path.abspath(os.fspath(output)))
    if bundle.name != EXPECTED_BUNDLE_NAME:
        raise g2_public.G2PublicError(
            f"source bundle version must be {EXPECTED_BUNDLE_NAME}"
        )
    if bundle.is_symlink() or not bundle.is_dir():
        raise g2_public.G2PublicError("source bundle is missing or unsafe")
    if output.parent != bundle.parent:
        raise g2_public.G2PublicError("output must be an absent sibling of the bundle")
    if output == bundle or os.path.lexists(output):
        raise g2_public.G2PublicError("output already exists; retries in place are forbidden")
    if output.name in {"", ".", ".."}:
        raise g2_public.G2PublicError("unsafe output path")
    return bundle, output


def _validate_source(bundle: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    g2_public._validate_selection_publication(bundle)
    primary_path = bundle / "public" / "primary_assignment.json"
    secondary_path = bundle / "public" / "secondary_qa_assignment.json"
    primary = _load_json(primary_path)
    secondary = _load_json(secondary_path)
    g2_public._validate_public_assignment(
        primary, expected_role="primary", expected_count=80
    )
    g2_public._validate_public_assignment(
        secondary, expected_role="secondary_qa", expected_count=32
    )
    for path in (primary_path, secondary_path):
        g2_public.assert_no_public_leakage_bytes(path.name, path.read_bytes())

    selection_receipt_path = bundle / "private" / "selection_receipt.json"
    selection_receipt = _load_json(selection_receipt_path)
    g2_public._validate_receipt_artifacts(
        bundle,
        selection_receipt,
        expected_schema="har_g2_public_selection_receipt",
        expected_paths={
            "private/selection.json",
            "public/primary_assignment.json",
            "public/secondary_qa_assignment.json",
            "public/primary_annotation.html",
            "public/secondary_qa_annotation.html",
        },
    )
    media_receipt_path = bundle / "private" / "receipts" / "media_bundle.json"
    media_receipt = _load_json(media_receipt_path)
    artifact_paths = {
        item.get("path") for item in media_receipt.get("artifacts", [])
        if isinstance(item, dict)
    }
    expected_ids = {row["review_id"] for row in primary["rows"]}
    expected_media_names = {row["media_filename"] for row in primary["rows"]}
    expected_media_artifacts = {
        "private/media_manifest.json",
        *{f"clips/{name}" for name in expected_media_names},
        *{
            f"private/receipts/clips/{review_id}.json"
            for review_id in expected_ids
        },
        *{
            f"private/receipts/sources/{recording}.json"
            for recording in g2_public.RECORDINGS
        },
    }
    if artifact_paths != expected_media_artifacts:
        raise g2_public.G2PublicError("media receipt artifact set is invalid")
    g2_public._validate_receipt_artifacts(
        bundle,
        media_receipt,
        expected_schema="har_g2_public_media_bundle_receipt",
        expected_paths=artifact_paths,
    )
    media_manifest = _load_json(bundle / "private" / "media_manifest.json")
    if (
        not isinstance(media_manifest, dict)
        or media_manifest.get("schema") != "har_g2_public_private_media_manifest"
        or media_manifest.get("schema_version") != 1
        or not isinstance(media_manifest.get("clip_recipe"), dict)
        or not isinstance(media_manifest.get("sources"), list)
        or len(media_manifest["sources"]) != len(g2_public.RECORDINGS)
        or media_manifest.get("training_authorized") is not False
        or media_manifest.get("merger_training_justified") is not False
    ):
        raise g2_public.G2PublicError("media manifest identity or authorization drift")
    media_rows = media_manifest.get("rows")
    if (
        not isinstance(media_rows, list)
        or len(media_rows) != 80
        or {
            row.get("review_id") if isinstance(row, dict) else None
            for row in media_rows
        }
        != expected_ids
    ):
        raise g2_public.G2PublicError("media manifest assignment mapping drift")
    actual_media_names = {
        path.name for path in (bundle / "clips").iterdir()
        if path.is_file() and not path.is_symlink()
    }
    if actual_media_names != expected_media_names:
        raise g2_public.G2PublicError("clip file set does not match the assignment")
    return primary, secondary


def _option_group(
    name: str, legend: str, options: tuple[tuple[str, str, str], ...]
) -> str:
    choices = []
    for value, label, description in options:
        choices.append(
            f"""<label class="choice"><input type="radio" name="{name}" value="{value}">
<span><strong>{label}</strong><small>{description}</small></span></label>"""
        )
    return (
        f'<fieldset class="choice-group" data-group="{name}"><legend>{legend}</legend>'
        + "".join(choices)
        + "</fieldset>"
    )


def _annotation_html(
    assignment: dict[str, Any], assignment_identity: str, clip_prefix: str
) -> str:
    role = assignment["assignment_role"]
    is_primary = role == "primary"
    title = (
        "G2-Public primary annotation"
        if is_primary
        else "G2-Public independent QA annotation"
    )
    role_notice = (
        "You are the primary annotator. Complete every assigned clip from your own "
        "observation."
        if is_primary
        else "Independent QA only: you must be a genuinely different person from the "
        "primary annotator. Do not consult primary results."
    )
    assignment_json = json.dumps(
        assignment, sort_keys=True, separators=(",", ":")
    ).replace("<", "\\u003c")
    identity_json = json.dumps(assignment_identity)
    prefix_json = json.dumps(clip_prefix).replace("<", "\\u003c")
    usability = _option_group(
        "usable",
        "1. Is this clip usable?",
        (
            ("usable", "Usable", "The needed visual evidence can be judged reliably."),
            ("unusable", "Unusable", "The clip cannot support a reliable annotation."),
        ),
    )
    objects = _option_group(
        "object_alias",
        "2. Which item is observed?",
        (
            ("object_a", "Object A", "The long handled item."),
            ("object_b", "Object B", "The small rectangular workpiece."),
            ("unclear", "Unclear", "The item cannot be identified reliably."),
        ),
    )
    contact = _option_group(
        "contact_state",
        "3. What contact state is observed?",
        (
            ("no_contact", "No contact", "The hand never touches the target item."),
            ("contact", "Touch only", "The hand touches it without a firm hold."),
            ("grasped", "Grasped", "The hand establishes a firm hold or control."),
            ("released", "Released", "The hand lets go after holding or controlling it."),
            ("unclear", "Unclear", "The clip does not support a reliable call."),
        ),
    )
    visibility_groups = "".join(
        (
            _option_group(
                "object_visibility",
                "Object visibility",
                (
                    ("visible", "Visible", "The item is clearly seen."),
                    ("partly_visible", "Partly visible", "Enough is seen, but some is hidden."),
                    ("not_visible", "Not visible", "The item cannot be seen."),
                    ("unclear", "Unclear", "Visibility cannot be judged reliably."),
                ),
            ),
            _option_group(
                "contact_visibility",
                "Contact visibility",
                (
                    ("visible", "Visible", "Hand to item contact is clearly seen."),
                    ("partly_visible", "Partly visible", "Contact is partly hidden."),
                    ("not_visible", "Not visible", "Contact cannot be seen."),
                    ("unclear", "Unclear", "Contact visibility cannot be judged reliably."),
                ),
            ),
            _option_group(
                "boundary_visibility",
                "Boundary visibility",
                (
                    ("visible", "Visible", "Timing changes are clearly seen."),
                    ("partly_visible", "Partly visible", "Timing changes are partly hidden."),
                    ("not_visible", "Not visible", "Timing changes cannot be seen."),
                    ("unclear", "Unclear", "Boundary visibility cannot be judged reliably."),
                ),
            ),
            _option_group(
                "missingness_reason",
                "Missingness reason",
                (
                    ("none", "None", "No required evidence is missing."),
                    ("blur", "Blur", "Motion or focus hides needed evidence."),
                    ("hand_occlusion", "Hand occlusion", "A hand hides needed evidence."),
                    ("object_occlusion", "Item occlusion", "Another item hides needed evidence."),
                    ("out_of_frame", "Out of frame", "Needed evidence leaves the frame."),
                    ("other", "Other", "Another visible limitation applies."),
                ),
            ),
        )
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme:light; font:16px/1.45 system-ui,sans-serif; --accent:#176b87; --ink:#17242b; --line:#b8c5cb; --soft:#eef5f7; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; color:var(--ink); background:#f7fafb; }}
main {{ max-width:1180px; margin:auto; padding:20px; }}
h1,h2 {{ line-height:1.18; }}
.guide,.card {{ background:white; border:1px solid var(--line); border-radius:12px; padding:18px; margin-bottom:16px; }}
.role {{ border-left:5px solid var(--accent); background:var(--soft); padding:12px; font-weight:700; }}
.guide-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px 24px; }}
.workspace {{ display:grid; grid-template-columns:minmax(0,1.08fr) minmax(360px,.92fr); gap:18px; align-items:start; }}
.media-pane {{ position:sticky; top:10px; }}
video {{ width:100%; max-height:52vh; background:#111; border-radius:10px; }}
.progress {{ display:flex; flex-wrap:wrap; gap:10px 18px; margin:10px 0; }}
.progress strong {{ color:var(--accent); }}
fieldset {{ border:0; padding:0; margin:0 0 18px; min-width:0; }}
legend {{ font-weight:750; margin-bottom:8px; }}
.choice-group {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; }}
.choice-group legend {{ grid-column:1/-1; }}
.choice {{ display:flex; min-height:58px; border:2px solid var(--line); border-radius:10px; background:white; cursor:pointer; }}
.choice input {{ position:absolute; opacity:0; pointer-events:none; }}
.choice span {{ width:100%; padding:9px 11px; }}
.choice small {{ display:block; color:#4b5b63; font-weight:400; }}
.choice:has(input:checked) {{ border-color:var(--accent); background:var(--soft); box-shadow:0 0 0 1px var(--accent); }}
.choice:has(input:focus-visible),button:focus-visible,input:focus-visible,summary:focus-visible {{ outline:3px solid #f0a51b; outline-offset:2px; }}
button,input {{ font:inherit; }}
button {{ min-height:44px; padding:9px 14px; border:1px solid #0d5269; border-radius:9px; background:var(--accent); color:white; cursor:pointer; }}
button.secondary {{ background:white; color:var(--ink); border-color:var(--line); }}
button:disabled {{ opacity:.48; cursor:not-allowed; }}
.id-row input {{ display:block; width:min(100%,420px); min-height:44px; margin-top:6px; padding:8px; border:2px solid var(--line); border-radius:8px; }}
.boundary {{ border:1px solid var(--line); border-radius:10px; padding:11px; margin:8px 0; }}
.boundary output {{ display:inline-block; min-width:90px; font-weight:750; }}
.actions,.nav {{ display:flex; flex-wrap:wrap; align-items:center; gap:9px; }}
.nav {{ justify-content:space-between; margin-top:16px; }}
.details {{ margin:12px 0; }}
.details summary {{ cursor:pointer; font-weight:700; padding:9px 0; }}
.status {{ min-height:24px; color:#344850; }}
.error {{ min-height:24px; color:#9d241f; font-weight:700; }}
.complete {{ color:#17623a; font-weight:700; }}
[hidden] {{ display:none!important; }}
@media (max-width:820px) {{ .workspace,.guide-grid {{ grid-template-columns:1fr; }} .media-pane {{ position:static; }} }}
@media (max-width:480px) {{ main {{ padding:10px; }} .choice-group {{ grid-template-columns:1fr; }} }}
@media (prefers-reduced-motion:reduce) {{ * {{ scroll-behavior:auto!important; }} }}
</style>
</head>
<body>
<main>
<section class="guide" aria-labelledby="guide-title">
<h1 id="guide-title">{title}</h1>
<p class="role">{role_notice}</p>
<p>Answer only from what you can see. Usable means the needed evidence supports a reliable call. Unusable means it does not, and you must record why evidence is missing.</p>
<div class="guide-grid">
<p><strong>Object A:</strong> the long handled item. <strong>Object B:</strong> the small rectangular workpiece.</p>
<p><strong>No contact:</strong> the hand never touches the target item. <strong>Touch only:</strong> it touches without establishing a firm hold.</p>
<p><strong>Grasped:</strong> a firm hold or control is established. <strong>Released:</strong> the hand lets go after holding or controlling it. <strong>Unclear:</strong> the clip cannot support a reliable call.</p>
<p><strong>First contact:</strong> the first visible touch. <strong>Grasp boundary:</strong> when firm hold or control begins. <strong>Release boundary:</strong> when that hold or control ends.</p>
<p><strong>Visibility:</strong> visible is clear, partly visible is partly hidden, not visible cannot be seen, and unclear cannot be judged reliably.</p>
<p><strong>Missingness:</strong> choose the reason required evidence is absent. Choose None only when no required evidence is missing.</p>
</div>
<p>Save stays in this browser. Download creates the JSON file needed for the next pipeline step. Space plays or pauses the video when focus is outside a form control.</p>
</section>
<section class="workspace">
<div class="media-pane card">
<div class="progress" aria-live="polite">
<strong id="clipProgress"></strong><span id="completedProgress"></span>
<span id="remainingProgress"></span><span id="rowProgress"></span>
</div>
<p id="clipIdentity"></p>
<video id="media" controls preload="metadata"></video>
<div class="nav">
<button id="previous" class="secondary" type="button">Previous</button>
<button id="nextIncomplete" class="secondary" type="button">Next incomplete</button>
<button id="next" type="button">Next</button>
</div>
</div>
<form id="annotationForm" class="card" novalidate>
<section id="identitySection">
<h2>Start once</h2>
<label class="id-row"><strong>Annotator ID</strong>
<input id="annotatorId" name="annotator_id" required maxlength="64" autocomplete="username" pattern="[A-Za-z0-9_.@-]{{1,64}}" aria-describedby="idHelp"></label>
<p id="idHelp">Use 1 to 64 letters, numbers, periods, underscores, @ signs, or hyphens. This ID is applied to every clip.</p>
</section>
{usability}
{objects}
{contact}
<fieldset id="boundaries"><legend>Timing boundaries</legend>
<p>Only boundaries required by the selected contact state appear. Seek the video, then capture its exact current time.</p>
<div class="boundary" data-boundary="first_contact_time_seconds" hidden><strong>First contact</strong>
<output aria-live="polite">Not set</output><div class="actions"><button type="button" data-use-time>Use current video time</button><button type="button" class="secondary" data-clear-time>Clear</button></div></div>
<div class="boundary" data-boundary="grasp_boundary_seconds" hidden><strong>Grasp boundary</strong>
<output aria-live="polite">Not set</output><div class="actions"><button type="button" data-use-time>Use current video time</button><button type="button" class="secondary" data-clear-time>Clear</button></div></div>
<div class="boundary" data-boundary="release_boundary_seconds" hidden><strong>Release boundary</strong>
<output aria-live="polite">Not set</output><div class="actions"><button type="button" data-use-time>Use current video time</button><button type="button" class="secondary" data-clear-time>Clear</button></div></div>
</fieldset>
<fieldset><legend>4. How clear is the needed evidence?</legend>
<button id="visibilityPreset" type="button">Everything needed is clear</button>
<details id="visibilityDetails" class="details"><summary>Adjust visibility details</summary>{visibility_groups}</details>
</fieldset>
<p id="validationMessage" class="error" aria-live="assertive"></p>
<div class="actions"><button id="save" class="secondary" type="button">Save in this browser</button>
<button id="download" type="button" disabled>Download completed JSON</button></div>
<p id="saveStatus" class="status" aria-live="polite"></p>
</form>
</section>
</main>
<script>
"use strict";
const assignment={assignment_json};
const assignmentIdentity={identity_json};
const clipPrefix={prefix_json};
const exportFilename=assignment.assignment_role==="primary"?"primary_observations.json":"secondary_qa_observations.json";
const storageKey="g2_public_annotation_ui_v2_"+assignment.assignment_role+"_"+assignmentIdentity;
const idPattern=/^[A-Za-z0-9_.@-]{{1,64}}$/;
const form=document.getElementById("annotationForm");
const video=document.getElementById("media");
const boundaryNames=["first_contact_time_seconds","grasp_boundary_seconds","release_boundary_seconds"];
let index=0;
let answers={{}};
let persistentId="";
function checked(name){{const item=form.querySelector(`input[name="${{name}}"]:checked`);return item?item.value:"";}}
function setChecked(name,value){{for(const item of form.querySelectorAll(`input[name="${{name}}"]`))item.checked=item.value===value;}}
function emptyAnswer(){{return{{usable:"",object_alias:"",contact_state:"",first_contact_time_seconds:null,grasp_boundary_seconds:null,release_boundary_seconds:null,object_visibility:"",contact_visibility:"",boundary_visibility:"",missingness_reason:""}};}}
function restoredAnswer(value){{
 if(!value||typeof value!=="object"||Array.isArray(value))return null;
 const allowed={{
   usable:["","usable","unusable"],object_alias:["","object_a","object_b","unclear"],
   contact_state:["","no_contact","contact","grasped","released","unclear"],
   object_visibility:["","visible","partly_visible","not_visible","unclear"],
   contact_visibility:["","visible","partly_visible","not_visible","unclear"],
   boundary_visibility:["","visible","partly_visible","not_visible","unclear"],
   missingness_reason:["","none","blur","hand_occlusion","object_occlusion","out_of_frame","other"]
 }};
 const answer=emptyAnswer();
 for(const [name,values] of Object.entries(allowed)){{
   if(typeof value[name]!=="string"||!values.includes(value[name]))return null;
   answer[name]=value[name];
 }}
 for(const name of boundaryNames){{
   if(value[name]!==null&&(typeof value[name]!=="number"||!Number.isFinite(value[name])))return null;
   answer[name]=value[name];
 }}
 return answer;
}}
function restoredAnswers(value){{
 const clean={{}};
 if(!value||typeof value!=="object"||Array.isArray(value))return clean;
 for(const row of assignment.rows){{
   if(!Object.prototype.hasOwnProperty.call(value,row.review_id))continue;
   const answer=restoredAnswer(value[row.review_id]);
   if(answer)clean[row.review_id]=answer;
 }}
 return clean;
}}
function currentAnswer(){{const key=assignment.rows[index].review_id;if(!answers[key])answers[key]=emptyAnswer();return answers[key];}}
function requiredBoundaries(state){{return{{contact:["first_contact_time_seconds"],grasped:["first_contact_time_seconds","grasp_boundary_seconds"],released:boundaryNames}}[state]||[];}}
function syncFromForm(){{
 const answer=currentAnswer();
 for(const name of ["usable","object_alias","contact_state","object_visibility","contact_visibility","boundary_visibility","missingness_reason"])answer[name]=checked(name);
 persistentId=document.getElementById("annotatorId").value.trim();
}}
function validate(answer){{
 if(!idPattern.test(persistentId))return"Enter a valid annotator ID before continuing.";
 if(!answer.usable)return"Choose whether the clip is usable.";
 if(!answer.object_alias)return"Choose Object A, Object B, or Unclear.";
 if(!answer.contact_state)return"Choose the observed contact state.";
 for(const field of ["object_visibility","contact_visibility","boundary_visibility","missingness_reason"])if(!answer[field])return"Choose a visibility preset or complete all visibility details.";
 const required=requiredBoundaries(answer.contact_state);
 for(const field of required)if(answer[field]===null)return"Capture each timing boundary required by the selected contact state.";
 for(const field of boundaryNames)if(!required.includes(field)&&answer[field]!==null)return"Clear timing boundaries that are not required by the selected contact state.";
 const values=boundaryNames.map(name=>answer[name]).filter(value=>value!==null);
 const duration=assignment.rows[index].clip_timing.duration_seconds;
 if(values.some(value=>!Number.isFinite(value)||value<0||value>duration))return"A timing boundary is outside the clip duration.";
 if(values.some((value,place)=>place&&value<values[place-1]))return"Timing boundaries must be in chronological order.";
 const missing=[answer.object_visibility,answer.contact_visibility,answer.boundary_visibility].some(value=>value==="not_visible"||value==="unclear");
 if((answer.missingness_reason==="none")===missing)return"Choose a missingness reason exactly when required evidence is not visible or is unclear.";
 if(answer.usable==="unusable"&&answer.missingness_reason==="none")return"An unusable clip requires a missingness reason.";
 if(answer.object_visibility==="not_visible"&&answer.object_alias!=="unclear")return"When the item is not visible, choose Unclear for the observed item.";
 if(answer.contact_visibility==="not_visible"&&answer.first_contact_time_seconds!==null)return"When contact is not visible, clear the first contact boundary.";
 if(answer.boundary_visibility==="not_visible"&&(answer.grasp_boundary_seconds!==null||answer.release_boundary_seconds!==null))return"When boundaries are not visible, clear grasp and release boundaries.";
 return"";
}}
function isCompleteAt(place){{const old=index;index=place;const answer=answers[assignment.rows[place].review_id];const result=!!answer&&!validate(answer);index=old;return result;}}
function saveLocal(message="Saved in this browser."){{
 syncFromForm();
 try{{
   localStorage.setItem(storageKey,JSON.stringify({{assignment_identity:assignmentIdentity,annotator_id:persistentId,answers}}));
   document.getElementById("saveStatus").textContent=message;
 }}catch(error){{
   document.getElementById("saveStatus").textContent="Browser storage is unavailable. Your current work remains available for this session and can still be downloaded.";
 }}
 updateProgress();
}}
function showBoundaries(){{
 const required=requiredBoundaries(currentAnswer().contact_state);
 for(const box of document.querySelectorAll("[data-boundary]")){{
   const name=box.dataset.boundary;box.hidden=!required.includes(name);
   box.querySelector("output").textContent=currentAnswer()[name]===null?"Not set":currentAnswer()[name].toFixed(6)+" seconds";
 }}
}}
function updateProgress(){{
 const complete=assignment.rows.reduce((count,row,place)=>count+(isCompleteAt(place)?1:0),0);
 const message=validate(currentAnswer());
 document.getElementById("clipProgress").textContent=`Clip ${{index+1}} of ${{assignment.rows.length}}`;
 document.getElementById("completedProgress").textContent=`Completed: ${{complete}}`;
 document.getElementById("remainingProgress").textContent=`Remaining: ${{assignment.rows.length-complete}}`;
 const row=document.getElementById("rowProgress");row.textContent=message?"Current row incomplete":"Current row complete";row.className=message?"":"complete";
 document.getElementById("download").disabled=complete!==assignment.rows.length;
}}
function show(){{
 const row=assignment.rows[index],answer=currentAnswer();
 document.getElementById("annotatorId").value=persistentId;
 for(const name of ["usable","object_alias","contact_state","object_visibility","contact_visibility","boundary_visibility","missingness_reason"])setChecked(name,answer[name]);
 document.getElementById("clipIdentity").textContent=`Review ${{row.review_id}}, subject ${{row.subject_alias}}, ${{row.clip_timing.duration_seconds.toFixed(3)}} seconds`;
 video.src=clipPrefix+row.media_filename;
 document.getElementById("previous").disabled=index===0;
 document.getElementById("next").textContent=index===assignment.rows.length-1?"Finish":"Next";
 document.getElementById("validationMessage").textContent="";
 showBoundaries();updateProgress();
}}
function moveTo(place){{saveLocal();index=Math.max(0,Math.min(assignment.rows.length-1,place));show();}}
form.addEventListener("change",event=>{{
 syncFromForm();
 if(event.target.name==="contact_state"){{
   const required=requiredBoundaries(currentAnswer().contact_state);
   for(const name of boundaryNames)if(!required.includes(name))currentAnswer()[name]=null;
   showBoundaries();
 }}
 saveLocal();
}});
document.getElementById("annotatorId").addEventListener("input",()=>saveLocal());
for(const box of document.querySelectorAll("[data-boundary]")){{
 box.querySelector("[data-use-time]").addEventListener("click",()=>{{currentAnswer()[box.dataset.boundary]=Number(video.currentTime);showBoundaries();saveLocal();}});
 box.querySelector("[data-clear-time]").addEventListener("click",()=>{{currentAnswer()[box.dataset.boundary]=null;showBoundaries();saveLocal();}});
}}
document.getElementById("visibilityPreset").addEventListener("click",()=>{{
 for(const field of ["object_visibility","contact_visibility","boundary_visibility"]){{currentAnswer()[field]="visible";setChecked(field,"visible");}}
 currentAnswer().missingness_reason="none";setChecked("missingness_reason","none");saveLocal();
}});
document.getElementById("save").addEventListener("click",()=>saveLocal());
document.getElementById("previous").addEventListener("click",()=>moveTo(index-1));
document.getElementById("next").addEventListener("click",()=>{{
 syncFromForm();const message=validate(currentAnswer());document.getElementById("validationMessage").textContent=message;
 if(message)return;saveLocal();if(index<assignment.rows.length-1){{index++;show();}}else updateProgress();
}});
document.getElementById("nextIncomplete").addEventListener("click",()=>{{
 saveLocal();for(let step=1;step<=assignment.rows.length;step++){{const place=(index+step)%assignment.rows.length;if(!isCompleteAt(place)){{index=place;show();return;}}}}
}});
document.getElementById("download").addEventListener("click",()=>{{
 saveLocal();if(assignment.rows.some((row,place)=>!isCompleteAt(place)))return;
 const annotations=assignment.rows.map(row=>{{const a=answers[row.review_id];return{{review_id:row.review_id,annotator_id:persistentId,usable:a.usable,object_alias:a.object_alias,contact_observation:{{state:a.contact_state,first_contact_time_seconds:a.first_contact_time_seconds,grasp_boundary_seconds:a.grasp_boundary_seconds,release_boundary_seconds:a.release_boundary_seconds}},visibility:{{object:a.object_visibility,contact:a.contact_visibility,boundary:a.boundary_visibility,missingness_reason:a.missingness_reason}}}};}});
 const payload={{schema:"har_g2_public_observations",schema_version:1,assignment_role:assignment.assignment_role,training_authorized:false,merger_training_justified:false,annotations}};
 const blob=new Blob([JSON.stringify(payload,null,2)+"\\n"],{{type:"application/json"}});
 const link=document.createElement("a");link.href=URL.createObjectURL(blob);link.download=exportFilename;link.click();URL.revokeObjectURL(link.href);
}});
document.addEventListener("keydown",event=>{{
 const tag=event.target.tagName;if(event.code==="Space"&&!["INPUT","BUTTON","TEXTAREA","SELECT","SUMMARY"].includes(tag)){{event.preventDefault();video.paused?video.play():video.pause();}}
}});
try{{
 const restored=JSON.parse(localStorage.getItem(storageKey)||"null");
 if(restored&&typeof restored==="object"&&!Array.isArray(restored)&&restored.assignment_identity===assignmentIdentity){{
   persistentId=typeof restored.annotator_id==="string"?restored.annotator_id:"";
   answers=restoredAnswers(restored.answers);
 }}
}}catch(error){{document.getElementById("saveStatus").textContent="Saved browser data could not be read. You can continue without it.";}}
show();
</script>
</body>
</html>
"""


def _write_exclusive(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o444)
    except FileExistsError as exc:
        raise g2_public.G2PublicError(f"refusing to replace {path}") from exc
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def generate_annotation_ui(bundle: Path, output: Path) -> dict[str, Any]:
    bundle, output = _safe_bundle_and_output(bundle, output)
    primary, secondary = _validate_source(bundle)
    clip_prefix = os.path.relpath(bundle / "clips", output).replace(os.sep, "/") + "/"
    if not clip_prefix.startswith("../") or ":" in clip_prefix or "\\" in clip_prefix:
        raise g2_public.G2PublicError("unsafe relative clip path")
    html_payloads = {
        "primary_annotation.html": _annotation_html(
            primary,
            g2_public.sha256_file(bundle / "public" / "primary_assignment.json"),
            clip_prefix,
        ).encode(),
        "secondary_qa_annotation.html": _annotation_html(
            secondary,
            g2_public.sha256_file(bundle / "public" / "secondary_qa_assignment.json"),
            clip_prefix,
        ).encode(),
    }
    for name, payload in html_payloads.items():
        g2_public.assert_no_public_leakage_bytes(name, payload)

    source_paths = {
        "primary_assignment": bundle / "public" / "primary_assignment.json",
        "secondary_qa_assignment": bundle / "public" / "secondary_qa_assignment.json",
        "selection_receipt": bundle / "private" / "selection_receipt.json",
        "media_manifest": bundle / "private" / "media_manifest.json",
        "media_receipt": bundle / "private" / "receipts" / "media_bundle.json",
        "selection_claim": g2_public._selection_claim_path(bundle),
        "selection_complete": bundle / g2_public.SELECTION_COMPLETE_PATH,
    }
    source_bindings = {name: _identity(path) for name, path in source_paths.items()}
    script_identity = _identity(Path(__file__).resolve())
    manifest = {
        "schema": "har_g2_public_annotation_ui_manifest",
        "schema_version": SCHEMA_VERSION,
        "source_bundle": {
            "path": str(bundle),
            "name": bundle.name,
            "clip_relative_prefix": clip_prefix,
        },
        "source_bindings": source_bindings,
        "generator_script": script_identity,
        "generated_html": {
            name: {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
            }
            for name, payload in html_payloads.items()
        },
        "training_authorized": False,
        "merger_training_justified": False,
    }
    manifest_payload = g2_public.canonical_json(manifest).encode()
    g2_public.assert_no_public_leakage_bytes(
        "annotation_ui_manifest.json", manifest_payload
    )

    output.mkdir(mode=0o755, exist_ok=False)
    g2_public._fsync_directory(output.parent)
    try:
        for name in ("primary_annotation.html", "secondary_qa_annotation.html"):
            _write_exclusive(output / name, html_payloads[name])
        _write_exclusive(output / "annotation_ui_manifest.json", manifest_payload)
        for path in output.iterdir():
            if path.name != "complete" and (path.is_symlink() or not path.is_file()):
                raise g2_public.G2PublicError("unsafe generated output entry")
        complete = {
            "schema": "har_g2_public_annotation_ui_complete",
            "schema_version": SCHEMA_VERSION,
            "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
            "training_authorized": False,
            "merger_training_justified": False,
        }
        _write_exclusive(output / "complete", g2_public.canonical_json(complete).encode())
        g2_public._fsync_directory(output)
    except BaseException:
        g2_public._fsync_directory(output)
        raise
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = generate_annotation_ui(args.bundle, args.output)
    except (g2_public.G2PublicError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "primary_rows": 80,
                "secondary_qa_rows": 32,
                "manifest_sha256": hashlib.sha256(
                    g2_public.canonical_json(manifest).encode()
                ).hexdigest(),
                "training_authorized": False,
                "merger_training_justified": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
