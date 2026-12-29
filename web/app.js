"use strict";
const field = id => document.getElementById(id);
const form = document.querySelector("form");
const controls = document.querySelector("fieldset");
const output = field("result");
const pairs = field("pairs");
const save = field("save");
const error = field("error");

function resetOutput() {
  output.value = "";
  pairs.replaceChildren();
  save.disabled = true;
  error.hidden = true;
}

function fail(message) {
  resetOutput();
  error.textContent = message;
  error.hidden = false;
}

function showPairs({source, text, alignment}) {
  if (!alignment.length) return;
  const original = Array.from(source), translated = Array.from(text);
  for (const span of alignment) {
    if (span.kind === "protected") continue;
    const row = document.createElement("div");
    row.className = "pair";
    for (const value of [
      original.slice(span.source_start, span.source_end),
      translated.slice(span.target_start, span.target_end),
    ]) {
      const part = document.createElement("div");
      part.dir = "auto";
      part.textContent = value.join("");
      row.append(part);
    }
    pairs.append(row);
  }
}

form.addEventListener("input", resetOutput);
field("file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 512 * 1024) return fail("Use the CLI for files over 512 KiB.");
  controls.disabled = true;
  try {
    field("text").value = new TextDecoder("utf-8", {fatal: true}).decode(await file.arrayBuffer());
    resetOutput();
  } catch {
    fail("Open a UTF-8 text file.");
  } finally {
    controls.disabled = false;
    event.target.value = "";
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  resetOutput();
  const body = {};
  for (const key of ["text", "source", "target", "terms"]) body[key] = field(key).value;
  for (const key of ["strict", "redact", "align"]) body[key] = field(key).checked;
  try {
    body.glossary = JSON.parse(field("glossary").value.trim() || "{}");
  } catch {
    return fail("Enter glossary entries as JSON.");
  }
  controls.disabled = true;
  try {
    const response = await fetch("/translate", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    });
    if (!response.ok) return fail(await response.text());
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        const message = JSON.parse(line);
        if (message.event === "error") return fail(message.message);
        if (message.event === "append") output.value += message.text;
        else output.value = message.text;
        if (message.event === "result") {
          showPairs(message);
          save.disabled = false;
          return;
        }
      }
    }
    fail("The response ended early. Check the model server.");
  } catch {
    fail("Check the editor and model server connections.");
  } finally {
    controls.disabled = false;
  }
});

save.addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = "translation.md";
  link.href = URL.createObjectURL(new Blob([output.value], {type: "text/markdown;charset=utf-8"}));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
