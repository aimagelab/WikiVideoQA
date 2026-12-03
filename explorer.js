(() => {
  const section = document.querySelector("#explorer");
  const find = (name) => section.querySelector(`#explorer-${name}`);
  const viewer = "https://huggingface.co/datasets/aimagelab/WikiVideoQA/viewer/default/";
  const splitButtons = [...section.querySelectorAll("[data-split]")];
  const entities = find("entities");
  const video = find("video");
  const image = find("image");
  const source = find("source");
  const reference = find("reference");
  const mediaStatus = find("media-status");
  const answer = find("answer");
  const previous = find("previous");
  const next = find("next");
  const status = find("status");
  const panel = find("panel");

  let data;
  let split = "train";
  let entityIndex = 0;
  let questionIndex = 0;
  let activeClip;

  function link(element, url) {
    element.hidden = !url;
    if (url) element.href = url;
    else element.removeAttribute("href");
  }

  function showMediaError(event) {
    if (event.currentTarget.hidden) return;
    event.currentTarget.hidden = true;
    if (event.currentTarget === video && activeClip.poster) {
      image.alt = "Still frame from this clip";
      image.src = activeClip.poster;
      image.hidden = false;
    }
    mediaStatus.hidden = false;
  }

  function showClip(clip) {
    if (clip === activeClip) return;
    activeClip = clip;
    video.hidden = true;
    image.hidden = true;
    mediaStatus.hidden = Boolean(clip.url);
    if (video.hasAttribute("src")) {
      video.removeAttribute("src");
      video.load();
    }
    image.removeAttribute("src");
    image.alt = "Media for this question";
    if (clip.poster) video.poster = clip.poster;
    else video.removeAttribute("poster");
    if (clip.url) {
      const isImage = clip.mime?.startsWith("image/") || /\.(?:gif|jpe?g|png|webp)(?:$|[?#])/i.test(clip.url);
      const media = isImage ? image : video;
      media.src = clip.url;
      media.hidden = false;
    }
  }

  function renderQuestion() {
    const entity = data[split][entityIndex];
    const sample = entity.questions[questionIndex];
    find("entity-title").textContent = entity.name;
    const clip = entity.clips[sample.clip];
    showClip(clip);
    link(source, clip.source || clip.url);
    link(reference, clip.reference);
    find("clip-count").textContent = `Clip ${sample.clip + 1} of ${entity.clips.length}`;
    const qid = find("qid");
    qid.textContent = entity.qid;
    qid.href = `https://www.wikidata.org/wiki/${entity.qid}`;
    const difficulty = find("difficulty");
    difficulty.dataset.difficulty = sample.difficulty;
    difficulty.textContent = sample.difficulty === "hard" ? "Hard" : "Base";
    find("question").textContent = sample.question;
    find("answer-text").textContent = sample.answer;
    find("evidence").textContent = sample.evidence;
    answer.open = false;
    find("count").textContent = `Question ${questionIndex + 1} of ${entity.questions.length}`;
    previous.disabled = questionIndex === 0;
    next.disabled = questionIndex === entity.questions.length - 1;
  }

  function selectSplit(value) {
    split = value;
    entityIndex = 0;
    questionIndex = 0;
    for (const button of splitButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.split === split));
    }
    section.dataset.split = split;
    find("full").href = viewer + split;
    const groups = data[split];
    const total = groups.reduce((sum, group) => sum + group.questions.length, 0);
    find("split-count").textContent = `${groups.length} featured entities · ${total} questions`;
    entities.replaceChildren(...groups.map((entity, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-pressed", String(index === 0));
      const name = document.createElement("span");
      name.textContent = entity.name;
      const count = document.createElement("small");
      count.textContent = `${entity.questions.length} questions`;
      button.append(name, count);
      button.addEventListener("click", () => selectEntity(index));
      return button;
    }));
    renderQuestion();
  }

  async function load() {
    status.hidden = false;
    status.textContent = "Loading examples…";
    try {
      const response = await fetch("assets/explorer-data.json");
      if (!response.ok) throw new Error(`Examples request failed (${response.status})`);
      data = await response.json();
      selectSplit("train");
      panel.hidden = false;
      status.hidden = true;
    } catch (error) {
      console.error(error);
      status.textContent = "Examples could not be loaded. Open the full dataset above.";
    }
  }

  for (const button of splitButtons) {
    button.addEventListener("click", () => {
      if (split !== button.dataset.split) selectSplit(button.dataset.split);
    });
  }
  function selectEntity(index) {
    if (entityIndex === index) return;
    entities.children[entityIndex].setAttribute("aria-pressed", "false");
    entityIndex = index;
    entities.children[entityIndex].setAttribute("aria-pressed", "true");
    questionIndex = 0;
    renderQuestion();
  }
  previous.addEventListener("click", () => {
    questionIndex -= 1;
    renderQuestion();
    if (previous.disabled) next.focus();
  });
  next.addEventListener("click", () => {
    questionIndex += 1;
    renderQuestion();
    if (next.disabled) previous.focus();
  });
  video.addEventListener("error", showMediaError);
  image.addEventListener("error", showMediaError);
  load();
})();
