function openDocsSearch() {
  document.querySelector('[data-md-component="search-query"]').focus();
}

document.querySelectorAll(".docs-search").forEach(button => {
  button.addEventListener("click", openDocsSearch);
});

document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    openDocsSearch();
  }
});
