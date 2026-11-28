(() => {
  const dark = matchMedia("(prefers-color-scheme: dark)");

  function draw(root) {
    root.querySelectorAll(".vl[data-spec]:not([data-drawn])").forEach((el) => {
      el.dataset.drawn = "1";
      const fg = getComputedStyle(document.body).color;
      const theme = dark.matches ? "dark" : undefined;
      // The CSP has no 'unsafe-eval' or 'unsafe-inline': Vega's expression codegen needs eval, and
      // vega-embed's default style is an injected <style>, so app.css carries those rules instead.
      vegaEmbed(el, JSON.parse(el.dataset.spec), {
        actions: false,
        renderer: "svg",
        ast: true,
        expr: vegaExpressionInterpreter,
        defaultStyle: false,
        tooltip: { disableDefaultStyle: true, theme: theme ?? "light" },
        theme,
        config: { background: null, text: { color: fg }, rule: { color: fg } },
      }).catch((err) => {
        el.textContent = "chart failed: " + err;
        el.classList.add("failed");
        console.error(err);
      });
    });
  }

  new MutationObserver(() => draw(document)).observe(document.body, { childList: true, subtree: true });
  draw(document);
  dark.addEventListener("change", () => location.reload());
})();
