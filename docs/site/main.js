// Without JavaScript each demonstration remains visible below its heading.
const gallery = document.querySelector(".gallery");
const tasks = [...gallery.querySelectorAll("article")];

function selectTask(active) {
  for (const task of tasks) {
    const link = task.querySelector(".choice");
    const panel = task.querySelector(".panel");
    panel.hidden = task !== active;
    if (panel.hidden) panel.querySelector("video").pause();
    link.setAttribute("aria-controls", panel.id);
    link.setAttribute("aria-expanded", String(!panel.hidden));
  }
}

const stacked = matchMedia("(max-width: 819px)");

function openLink() {
  // Links to other sections keep the chosen task.
  const task = tasks.find(task => "#" + task.id === location.hash);
  if (!task) return;
  selectTask(task);
  // In the two-column layout an article has no box, so the browser cannot scroll to it.
  (stacked.matches ? task : gallery).scrollIntoView();
}

for (const task of tasks) {
  task.querySelector(".choice").addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    selectTask(task);
    history.replaceState(null, "", "#" + task.id);
    if (stacked.matches) task.scrollIntoView({ block: "nearest" });
  });
  const video = task.querySelector("video");
  video.addEventListener("error", () => {
    video.hidden = true;
    const still = new Image();
    still.src = video.poster;
    still.alt = "Video unavailable. Simulation still for " + task.id.replaceAll("-", " ");
    still.style.width = "100%";
    video.after(still);
  });
}
selectTask(tasks[0]);
gallery.classList.add("ready");
openLink();
window.addEventListener("hashchange", openLink);
