// Slide animations (GSAP). One animation per slide, as in the architecture document.
//
// Rule (user, 2026-12-09): the first AND the last frame of every animation is the full diagram.
// A slide is always shown full; `play` fades the diagram back to its starting point, rebuilds it and
// ends on exactly the full diagram again. Slides not listed here are static: `animate` does nothing.
//
// Numbers are presentation positions (1 = title slide), i.e. PPTX slide numbers.
// The per-slide choreography follows the proposal the user approves; until then every animated slide
// uses `buildUp`, a generic stand-in (diagram groups appear one after another).

import { gsap } from "gsap";

export type Anim = (svg: SVGSVGElement) => gsap.core.Timeline;

/** Generic stand-in: fade the diagram out, then bring its top-level groups back one by one. */
const buildUp: Anim = (svg) => {
  const root = svg.querySelector<SVGGElement>("#diagram") ?? svg;
  const parts = Array.from(root.children).filter((el) => el.tagName.toLowerCase() !== "defs");
  const tl = gsap.timeline({ paused: true });
  tl.to(parts, { opacity: 0, duration: 0.35, ease: "power1.in" })
    .fromTo(parts, { opacity: 0 },
      { opacity: 1, duration: 0.55, ease: "power2.out", stagger: Math.min(0.28, 2.4 / parts.length) }, "+=0.25")
    .set(parts, { clearProps: "opacity" });
  return tl;
};

export const ANIMS: Record<number, Anim> = {
  2: buildUp,   // Обучение и извод
  3: buildUp,   // Как протича изводът
  4: buildUp,   // Защо квантизация?
  6: buildUp,   // Основна стъпка на квантизацията
  11: buildUp,  // Статична и динамична квантизация
  15: buildUp,  // Квантизиране на KV кеша
  16: buildUp,  // Хардуерна и софтуерна квантизация
  22: buildUp,  // AWQ
  23: buildUp,  // Квантизиране с AWQ
  29: buildUp,  // Резултати от тестовете
};

/** Slide used by checklist item 6 (animation playback). */
export const SAMPLE_SLIDE = 22;
