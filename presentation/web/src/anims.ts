// Slide animations (GSAP).
//
// User decisions (2026-12-09):
//  - first AND last frame = the full diagram (a slide is always shown full);
//  - no slow step-by-step builds: one soft, gentle fade of the whole diagram. Animations may be dropped
//    altogether after the rehearsal: empty ANIMATED and `animate` does nothing anywhere.
// Numbers are presentation positions (1 = title slide) = PPTX slide numbers.

import { gsap } from "gsap";

export type Anim = (svg: SVGSVGElement) => gsap.core.Timeline;

/** The diagram dips out quickly and fades back in softly; the title stays. */
const softFade: Anim = (svg) => {
  const root = svg.querySelector<SVGGElement>("#diagram") ?? svg;
  return gsap.timeline({ paused: true })
    .to(root, { opacity: 0, duration: 0.25, ease: "sine.in" })
    .to(root, { opacity: 1, duration: 0.9, ease: "sine.out" }, "+=0.15")
    .set(root, { clearProps: "opacity" });
};

export const ANIMATED = [2, 3, 4, 6, 11, 15, 16, 22, 23, 29];
export const ANIMS: Record<number, Anim> = Object.fromEntries(ANIMATED.map((n) => [n, softFade]));

/** Slide used by the checklist's animation check. */
export const SAMPLE_SLIDE = 22;
