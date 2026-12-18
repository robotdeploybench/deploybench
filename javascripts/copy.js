const copyButton = document.querySelector(".docs-copy");

if (copyButton) {
  const label = copyButton.querySelector("span");
  const initialLabel = label.textContent;
  const markdown = JSON.parse(document.getElementById("docs-markdown").textContent);
  let resetTimer;

  copyButton.hidden = false;
  copyButton.addEventListener("click", async () => {
    clearTimeout(resetTimer);
    try {
      await navigator.clipboard.writeText(markdown);
      label.textContent = "Copied!";
    } catch {
      // Keep the full source selectable when the browser blocks clipboard access.
      let source = document.querySelector(".docs-source");
      if (!source) {
        source = document.createElement("textarea");
        source.className = "docs-source";
        source.readOnly = true;
        source.value = markdown;
        source.setAttribute("aria-label", "Page Markdown");
        copyButton.closest(".docs-tools").after(source);
        source.addEventListener("blur", () => source.remove());
      }
      source.focus();
      source.select();
      label.textContent = "Copy selected text";
    }
    resetTimer = setTimeout(() => { label.textContent = initialLabel; }, 2500);
  });
}
