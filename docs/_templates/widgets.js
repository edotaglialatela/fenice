// Fenice documentation, pages with interactive explorers only. Loaded before the explorers (docs/widgets) run: a canvas is
// drawn at twice its size or more, so that it stays sharp when the page stretches it, while its script still sees the size in
// the markup. Redraws once when the site's font has arrived.
(function () {
  "use strict";
  const proto = HTMLCanvasElement.prototype, getContext = proto.getContext;
  const width = Object.getOwnPropertyDescriptor(proto, "width"), height = Object.getOwnPropertyDescriptor(proto, "height");
  const done = new WeakSet();
  proto.getContext = function (kind, ...rest) {
    const ctx = getContext.call(this, kind, ...rest);
    if (kind !== "2d" || done.has(this) || !this.closest(".fv-widget")) return ctx;
    done.add(this);
    const w = this.width, h = this.height, s = Math.max(2, Math.ceil(devicePixelRatio || 1));
    width.set.call(this, w * s);
    height.set.call(this, h * s);
    Object.defineProperty(this, "width", { get: () => w });
    Object.defineProperty(this, "height", { get: () => h });
    ctx.scale(s, s);
    return ctx;
  };
  addEventListener("load", async () => {
    if (!document.fonts) return;
    await Promise.all(["12px 'IBM Plex Sans'", "bold 12px 'IBM Plex Sans'", "12px 'IBM Plex Mono'"].map(f => document.fonts.load(f))).catch(() => {});
    for (const w of document.querySelectorAll(".fv-widget")) {
      const control = w.querySelector("select, input");
      for (const type of ["input", "change"]) control?.dispatchEvent(new Event(type, { bubbles: true }));
    }
  });
})();
