(function () {
  const root = document.body.getAttribute("data-root") || ".";
  const here = document.body.getAttribute("data-page") || "";

  const tree = [
    {
      label: "Start here",
      items: [
        ["index.html", "Overview"],
        ["getting-started/introduction.html", "Introduction"],
        ["getting-started/installation.html", "Installation"],
        ["getting-started/quick-start.html", "Quick start"],
      ],
    },
    {
      label: "Tutorials",
      items: [
        ["tutorials/langgraph.html", "LangGraph graphs"],
        ["tutorials/llamaindex.html", "LlamaIndex workflows"],
        ["tutorials/core-engine.html", "Using the engine directly"],
        ["tutorials/storage.html", "Storage configuration"],
        ["tutorials/budgeting.html", "Budgeting a run"],
        ["tutorials/side-effects.html", "Replay-safe side effects"],
        ["tutorials/tuning.html", "Tuning every setting"],
        ["tutorials/execution-modes.html", "Replay and re-execution"],
        ["tutorials/invalidation.html", "Invalidating a subgraph"],
      ],
    },
    {
      label: "Articles",
      items: [
        ["articles/how-graphsentinel-works.html", "How GraphSentinel works"],
        ["articles/hashing-and-memoization.html", "Hashing and memoization"],
        ["articles/causal-invalidation.html", "Causal invalidation"],
        ["articles/how-budgeting-works.html", "How budgeting works"],
        ["articles/side-effects.html", "How side effects work"],
        ["articles/adapters.html", "How adapters work"],
        ["articles/storage-model.html", "How storage works"],
      ],
    },
    {
      label: "Reference",
      items: [
        ["reference/configuration.html", "All configuration"],
        ["reference/engine.html", "SentinelEngine"],
        ["reference/budget.html", "Budget API"],
        ["reference/effects.html", "Side-effect API"],
        ["reference/storage.html", "Storage API"],
        ["reference/adapters.html", "Adapter API"],
        ["reference/hashing.html", "Hashing API"],
        ["reference/errors.html", "Errors and statuses"],
      ],
    },
  ];

  const pages = tree.flatMap((group) => group.items);

  function href(path) {
    return root.replace(/\/$/, "") + "/" + path;
  }

  const sidebar = document.getElementById("sidebar");
  if (sidebar) {
    const brand = document.createElement("a");
    brand.className = "brand";
    brand.href = href("index.html");
    brand.innerHTML = "GraphSentinel<span>Documentation</span>";
    sidebar.appendChild(brand);

    tree.forEach((group) => {
      const wrap = document.createElement("details");
      wrap.className = "nav-group";
      wrap.open = true;
      const summary = document.createElement("summary");
      summary.textContent = group.label;
      wrap.appendChild(summary);
      const list = document.createElement("ul");
      group.items.forEach(([path, title]) => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = href(path);
        a.textContent = title;
        if (path === here) a.className = "active";
        li.appendChild(a);
        list.appendChild(li);
      });
      wrap.appendChild(list);
      sidebar.appendChild(wrap);
    });
  }

  const pager = document.getElementById("pager");
  if (pager) {
    const index = pages.findIndex(([path]) => path === here);
    if (index > 0) {
      const prev = document.createElement("a");
      prev.href = href(pages[index - 1][0]);
      prev.textContent = "← " + pages[index - 1][1];
      pager.appendChild(prev);
    } else {
      pager.appendChild(document.createElement("span"));
    }
    if (index >= 0 && index < pages.length - 1) {
      const next = document.createElement("a");
      next.href = href(pages[index + 1][0]);
      next.textContent = pages[index + 1][1] + " →";
      pager.appendChild(next);
    }
  }
})();
