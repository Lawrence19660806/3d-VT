/* =======================================================================
 * Pluggable Renderer registry & contract.
 *
 * Every renderer (2D midsagittal/Cartesian today, Three.js 3D interactive
 * cutaway next) implements the same minimal interface:
 *   - mount(containerEl)
 *   - unmount()
 *   - resize()
 *   - render(state)
 *
 * `state` is the normalized per-frame ArticulatorState snapshot produced
 * by the app/fusion loop, so DSP, vision, fusion, and replay stay 100%
 * independent of how the vocal tract is drawn.
 * ===================================================================== */

export class RendererHost {
  constructor(containerEl) {
    this.containerEl = containerEl;
    this.renderers = new Map();
    this.activeName = null;
    this.active = null;
  }

  register(name, renderer) {
    this.renderers.set(name, renderer);
    return this;
  }

  use(name) {
    if (this.activeName === name && this.active) return this.active;
    const next = this.renderers.get(name);
    if (!next) throw new Error("Unknown renderer: " + name);
    if (this.active && typeof this.active.unmount === "function") {
      this.active.unmount();
    }
    this.activeName = name;
    this.active = next;
    if (typeof this.active.mount === "function") {
      this.active.mount(this.containerEl);
    }
    return this.active;
  }

  resize() {
    if (this.active && typeof this.active.resize === "function") {
      this.active.resize();
    }
  }

  render(state) {
    if (this.active && typeof this.active.render === "function") {
      this.active.render(state);
    }
  }
}
