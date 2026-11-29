import React, { useEffect, useRef } from 'react';

const TIMELINE_X0 = 28;
const TIMELINE_WIDTH = 504;
const TIMELINE_Y_BASE = 256;
const TIMELINE_AMP = 56;
const WAVE_BAR_COUNT = 28;

// Smooth conceptual speech envelope: aligned syllable cluster in first half,
// followed by a second syllable cluster where audio lags lip movement by +Δu.
function visualEnvelope(u: number): number {
  const b0 = 0.34 * Math.exp(-Math.pow((u - 0.13) / 0.048, 2));
  const b1 = 0.88 * Math.exp(-Math.pow((u - 0.29) / 0.062, 2));
  const b2 = 0.94 * Math.exp(-Math.pow((u - 0.65) / 0.064, 2));
  const b3 = 0.42 * Math.exp(-Math.pow((u - 0.86) / 0.052, 2));
  return Math.min(1, 0.06 + b0 + b1 + b2 + b3);
}

function audioEnvelope(u: number): number {
  // In aligned window (u < 0.48), audio tracks visual speech cleanly.
  // In displaced window (u >= 0.48), audio lags by du = +0.072.
  const lag = 0.072 * (1 / (1 + Math.exp(-(u - 0.5) * 26)));
  const s = u - lag;
  const b0 = 0.34 * Math.exp(-Math.pow((s - 0.13) / 0.048, 2));
  const b1 = 0.88 * Math.exp(-Math.pow((s - 0.29) / 0.062, 2));
  const b2 = 0.92 * Math.exp(-Math.pow((s - 0.65) / 0.064, 2));
  const b3 = 0.42 * Math.exp(-Math.pow((s - 0.86) / 0.052, 2));
  return Math.min(1, 0.06 + b0 + b1 + b2 + b3);
}

function buildCurvePath(fn: (u: number) => number, samples = 96): string {
  const pts: string[] = [];
  for (let i = 0; i <= samples; i++) {
    const u = i / samples;
    const x = TIMELINE_X0 + u * TIMELINE_WIDTH;
    const y = TIMELINE_Y_BASE - fn(u) * TIMELINE_AMP;
    pts.push(`${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  return pts.join(' ');
}

const VISUAL_PATH = buildCurvePath(visualEnvelope);
const AUDIO_PATH = buildCurvePath(audioEnvelope);

// Precompute DTW correspondence rungs for Moment 4 (x = 28..356)
const DTW_X0 = 28;
const DTW_W = 328;
const DTW_RUNGS = Array.from({ length: 14 }, (_, idx) => {
  const u = idx / 13;
  const xv = DTW_X0 + u * DTW_W;
  const lag = idx >= 7 ? ((idx - 6) / 7) * 22 : 0;
  const xa = Math.min(DTW_X0 + DTW_W, xv + lag);
  return { idx, u, xv, xa };
});

// Precompute Warp Matrix trajectory (box x=406..522, y=298..380)
function matrixPoint(u: number): { x: number; y: number } {
  const x0 = 406;
  const w = 116;
  const y0 = 380;
  const h = 82;
  const bend = u > 0.46 ? Math.sin(((u - 0.46) / 0.54) * Math.PI) * 0.14 : 0;
  const v = Math.min(1, u + bend);
  return {
    x: x0 + u * w,
    y: y0 - v * h,
  };
}

const MATRIX_WARP_PATH = Array.from({ length: 48 }, (_, i) => {
  const p = matrixPoint(i / 47);
  return `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
}).join(' ');

export function HeroNarrativeStage() {
  const lipUpperRef = useRef<SVGPathElement>(null);
  const lipLowerRef = useRef<SVGPathElement>(null);
  const lipCavityRef = useRef<SVGPathElement>(null);
  const lipLeftDotRef = useRef<SVGCircleElement>(null);
  const lipRightDotRef = useRef<SVGCircleElement>(null);
  const lipTopDotRef = useRef<SVGCircleElement>(null);
  const lipBotDotRef = useRef<SVGCircleElement>(null);
  const bridgeDotRef = useRef<SVGCircleElement>(null);
  const wavePathRef = useRef<SVGPathElement>(null);
  const barRefs = useRef<(SVGRectElement | null)[]>([]);
  const scanLineRef = useRef<SVGLineElement>(null);
  const scanVisDotRef = useRef<SVGCircleElement>(null);
  const scanAudDotRef = useRef<SVGCircleElement>(null);
  const matrixDotRef = useRef<SVGCircleElement>(null);
  const rungRefs = useRef<(SVGLineElement | null)[]>([]);
  const phaseLabelRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const driftTagRef = useRef<SVGTextElement>(null);

  useEffect(() => {
    const applyState = (u: number) => {
      const v = visualEnvelope(u);
      const a = audioEnvelope(u);

      // 1. Facial lip articulation driven by visualEnvelope(u)
      const cx = 112;
      const cy = 92;
      const hw = 21 - v * 2.4;
      const open = 1.8 + v * 12.2;
      const topPeakY = cy - 5.2 - v * 1.9;
      const botRimY = cy + 3.5 + open * 1.04;

      lipUpperRef.current?.setAttribute(
        'd',
        `M ${(cx - hw).toFixed(1)} ${cy} Q ${(cx - hw * 0.42).toFixed(1)} ${(topPeakY - 1.2).toFixed(1)} ${cx} ${topPeakY.toFixed(1)} Q ${(cx + hw * 0.42).toFixed(1)} ${(topPeakY - 1.2).toFixed(1)} ${(cx + hw).toFixed(1)} ${cy}`
      );
      lipLowerRef.current?.setAttribute(
        'd',
        `M ${(cx - hw).toFixed(1)} ${cy} Q ${cx} ${botRimY.toFixed(1)} ${(cx + hw).toFixed(1)} ${cy}`
      );
      lipCavityRef.current?.setAttribute(
        'd',
        `M ${(cx - hw * 0.84).toFixed(1)} ${cy} Q ${cx} ${(cy - open * 0.32).toFixed(1)} ${(cx + hw * 0.84).toFixed(1)} ${cy} Q ${cx} ${(cy + open * 0.86).toFixed(1)} ${(cx - hw * 0.84).toFixed(1)} ${cy} Z`
      );
      lipLeftDotRef.current?.setAttribute('cx', (cx - hw).toFixed(1));
      lipRightDotRef.current?.setAttribute('cx', (cx + hw).toFixed(1));
      lipTopDotRef.current?.setAttribute('cy', topPeakY.toFixed(1));
      lipBotDotRef.current?.setAttribute('cy', (cy + open * 0.92).toFixed(1));

      // Bridge optical tracer pulse
      if (bridgeDotRef.current) {
        const bx = 200 + ((u * 4.5) % 1) * 66;
        bridgeDotRef.current.setAttribute('cx', bx.toFixed(1));
        bridgeDotRef.current.setAttribute('opacity', (0.28 + a * 0.65).toFixed(2));
      }

      // 2. Acoustic waveform driven by audioEnvelope(u)
      const waveTopPts: string[] = [];
      for (let i = 0; i < WAVE_BAR_COUNT; i++) {
        const norm = i / (WAVE_BAR_COUNT - 1);
        const taper = Math.sin(norm * Math.PI);
        const harmonic =
          0.55 +
          0.45 *
            Math.abs(
              Math.sin(norm * 13.5 + u * 28) * Math.cos(norm * 6.2 - u * 16)
            );
        const barH = Math.max(4, (4 + a * 44) * taper * harmonic);
        const bar = barRefs.current[i];
        const x = 286 + i * 8.7;
        const y = 88 - barH;
        if (bar) {
          bar.setAttribute('y', y.toFixed(1));
          bar.setAttribute('height', (barH * 2).toFixed(1));
        }
        waveTopPts.push(`${i === 0 ? 'M' : 'L'} ${(x + 1.5).toFixed(1)} ${y.toFixed(1)}`);
      }
      wavePathRef.current?.setAttribute('d', waveTopPts.join(' '));

      // 3. Shared Timeline Cursor
      const sx = TIMELINE_X0 + u * TIMELINE_WIDTH;
      const syVis = TIMELINE_Y_BASE - v * TIMELINE_AMP;
      const syAud = TIMELINE_Y_BASE - a * TIMELINE_AMP;
      scanLineRef.current?.setAttribute('x1', sx.toFixed(1));
      scanLineRef.current?.setAttribute('x2', sx.toFixed(1));
      scanVisDotRef.current?.setAttribute('cx', sx.toFixed(1));
      scanVisDotRef.current?.setAttribute('cy', syVis.toFixed(1));
      scanAudDotRef.current?.setAttribute('cx', sx.toFixed(1));
      scanAudDotRef.current?.setAttribute('cy', syAud.toFixed(1));

      if (driftTagRef.current) {
        const displaced = u >= 0.5;
        driftTagRef.current.textContent = displaced ? 'DISPLACED · +Δt' : 'ALIGNED · Δt ≈ 0';
        driftTagRef.current.setAttribute('fill', displaced ? '#8b422a' : '#247859');
      }

      // 4. DTW correspondence rung & warp matrix emphasis
      const mp = matrixPoint(u);
      matrixDotRef.current?.setAttribute('cx', mp.x.toFixed(1));
      matrixDotRef.current?.setAttribute('cy', mp.y.toFixed(1));

      for (let i = 0; i < DTW_RUNGS.length; i++) {
        const rungEl = rungRefs.current[i];
        if (!rungEl) continue;
        const dist = Math.abs(DTW_RUNGS[i].u - u);
        const active = dist < 0.085;
        rungEl.setAttribute('stroke', active ? '#153c30' : DTW_RUNGS[i].idx >= 7 ? '#8b6a3b' : '#85a692');
        rungEl.setAttribute('stroke-width', active ? '1.75' : '0.95');
        rungEl.setAttribute('opacity', active ? '1' : '0.68');
      }

      // Highlight subtle conceptual step caption (0..3)
      const activeStep = u < 0.24 ? 0 : u < 0.48 ? 1 : u < 0.76 ? 2 : 3;
      for (let i = 0; i < 4; i++) {
        const el = phaseLabelRefs.current[i];
        if (el) {
          el.setAttribute('data-active', i === activeStep ? 'true' : 'false');
        }
      }
    };

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (reducedMotion) {
      applyState(0.67);
      return;
    }

    let frameId = 0;
    const start = performance.now();
    const cycleMs = 10500;

    const tick = (now: number) => {
      const elapsed = (now - start) % cycleMs;
      const u = elapsed / cycleMs;
      applyState(u);
      frameId = window.requestAnimationFrame(tick);
    };

    applyState(0.28);
    frameId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frameId);
  }, []);

  return (
    <div className="hero-art" aria-label="Conceptual diagram illustrating how facial lip movement, speech waveform, temporal lag, and Dynamic Time Warping relate.">
      <div className="art-top">
        <span>CONCEPTUAL ILLUSTRATION · AUDIO-VISUAL TIME</span>
        <span>FIG. 01</span>
      </div>

      <div className="narrative-moments" aria-hidden="true">
        {[
          '01 FACE',
          '02 VOICE',
          '03 OFFSET',
          '04 DTW',
        ].map((label, idx) => (
          <span
            key={label}
            ref={(el) => {
              phaseLabelRefs.current[idx] = el;
            }}
            className="narrative-step"
            data-active={idx === 0 ? 'true' : 'false'}
          >
            {label}
          </span>
        ))}
      </div>

      <svg
        className="narrative-svg"
        viewBox="0 0 560 404"
        role="img"
        aria-label="Conceptual sequence: facial landmarks articulate speech, an acoustic waveform responds, the two signals drift in time, and Dynamic Time Warping maps their alignment."
      >
        <defs>
          <pattern id="syncReticle" width="28" height="28" patternUnits="userSpaceOnUse">
            <path
              d="M 28 0 L 0 0 0 28"
              fill="none"
              stroke="#3f584a"
              strokeWidth="0.5"
              strokeOpacity="0.1"
            />
          </pattern>
        </defs>

        {/* Precision scientific reticle backing */}
        <rect x="12" y="8" width="536" height="388" rx="6" fill="url(#syncReticle)" />

        {/* ── MOMENT 1: FACIAL LANDMARK ARTICULATION ──────────────────────── */}
        <g>
          <text x="24" y="24" className="svg-kicker">
            01 · EXPRESSION
          </text>
          {/* Face structural contour */}
          <path
            d="M 66 32 Q 65 82 88 117 Q 112 138 136 117 Q 159 82 158 32"
            fill="none"
            stroke="#395c49"
            strokeWidth="1"
            strokeOpacity="0.48"
          />
          {/* Brow & philtrum symmetry lines */}
          <path
            d="M 79 44 Q 93 40 103 45 M 121 45 Q 131 40 145 44 M 112 30 L 112 61 M 104 65 Q 112 70 120 65"
            fill="none"
            stroke="#395c49"
            strokeWidth="0.85"
            strokeOpacity="0.38"
          />
          {/* Cheekbone & jawline mesh lines */}
          <path
            d="M 71 60 L 92 92 L 88 117 M 153 60 L 132 92 L 136 117 M 88 117 L 112 128 L 136 117"
            fill="none"
            stroke="#247859"
            strokeWidth="0.65"
            strokeOpacity="0.26"
            strokeDasharray="2 2"
          />
          {/* Mouth ROI bounding corner ticks */}
          <path
            d="M 76 80 L 76 74 L 83 74 M 141 74 L 148 74 L 148 80 M 76 105 L 76 111 L 83 111 M 141 111 L 148 111 L 148 105"
            fill="none"
            stroke="#846a35"
            strokeWidth="0.9"
            strokeOpacity="0.6"
          />
          {/* Dynamic mouth cavity + lips */}
          <path ref={lipCavityRef} d="M 94 92 Q 112 88 130 92 Q 112 101 94 92 Z" fill="#153c30" fillOpacity="0.16" />
          <path ref={lipUpperRef} d="M 91 92 Q 103 85 112 86 Q 121 85 133 92" fill="none" stroke="#846a35" strokeWidth="1.5" strokeLinecap="round" />
          <path ref={lipLowerRef} d="M 91 92 Q 112 103 133 92" fill="none" stroke="#846a35" strokeWidth="1.5" strokeLinecap="round" />

          {/* Static structural landmarks */}
          {[
            [71, 60],
            [153, 60],
            [88, 117],
            [136, 117],
            [112, 128],
            [104, 65],
            [120, 65],
          ].map(([lx, ly], idx) => (
            <circle key={idx} cx={lx} cy={ly} r="1.5" fill="#395c49" fillOpacity="0.55" />
          ))}

          {/* Articulated lip landmarks */}
          <circle ref={lipLeftDotRef} cx="91" cy="92" r="2" fill="#846a35" />
          <circle ref={lipRightDotRef} cx="133" cy="92" r="2" fill="#846a35" />
          <circle ref={lipTopDotRef} cx="112" cy="86" r="1.9" fill="#846a35" />
          <circle ref={lipBotDotRef} cx="112" cy="99" r="1.9" fill="#846a35" />
        </g>

        {/* Optical linkage from mouth ROI to voice transducer */}
        <line
          x1="192"
          y1="92"
          x2="270"
          y2="92"
          stroke="#5f7b6a"
          strokeWidth="0.9"
          strokeDasharray="2.5 2.5"
        />
        <circle ref={bridgeDotRef} cx="224" cy="92" r="2.1" fill="#247859" />

        {/* ── MOMENT 2: THE VOICE WAVEFORM ─────────────────────────────────── */}
        <g>
          <text x="284" y="24" className="svg-kicker">
            02 · SPEECH SIGNAL
          </text>
          <text ref={driftTagRef} x="532" y="24" textAnchor="end" className="svg-kicker" fill="#247859">
            ALIGNED · Δt ≈ 0
          </text>
          <line x1="282" y1="88" x2="534" y2="88" stroke="#9eb9a6" strokeWidth="0.75" />
          {Array.from({ length: WAVE_BAR_COUNT }, (_, i) => (
            <rect
              key={i}
              ref={(el) => {
                barRefs.current[i] = el;
              }}
              x={286 + i * 8.7}
              y="80"
              width="3"
              height="16"
              rx="1.5"
              fill="#247859"
              fillOpacity="0.76"
            />
          ))}
          <path ref={wavePathRef} d="" fill="none" stroke="#153c30" strokeWidth="1" strokeOpacity="0.52" />
        </g>

        {/* Section divider */}
        <line x1="24" y1="154" x2="536" y2="154" stroke="#c2d4c7" strokeWidth="0.85" />

        {/* ── MOMENT 3: ALIGNED vs TEMPORAL DISPLACEMENT ───────────────────── */}
        <g>
          <text x="24" y="172" className="svg-kicker">
            03 · TIMELINE COMPARISON
          </text>
          <text x="156" y="186" textAnchor="middle" className="svg-axis-note">
            Aligned (Δt = 0)
          </text>
          <text x="410" y="186" textAnchor="middle" className="svg-axis-note">
            Temporal displacement (Δt)
          </text>

          {/* Split divider between conceptual aligned and displaced halves */}
          <line
            x1="282"
            y1="178"
            x2="282"
            y2="262"
            stroke="#9eb9a6"
            strokeWidth="0.8"
            strokeDasharray="2.5 2.5"
          />

          {/* Baseline axis */}
          <line x1="28" y1="256" x2="532" y2="256" stroke="#b2c6b8" strokeWidth="0.8" />

          {/* Conceptual Delta-t bracket over the displaced peak */}
          <line x1="355.6" y1="196" x2="391.9" y2="196" stroke="#8b422a" strokeWidth="1.1" />
          <line x1="355.6" y1="193" x2="355.6" y2="203" stroke="#846a35" strokeWidth="1" />
          <line x1="391.9" y1="193" x2="391.9" y2="203" stroke="#247859" strokeWidth="1" />
          <text x="373.8" y="192" textAnchor="middle" className="svg-delta-label">
            Δt
          </text>

          {/* Signal curves */}
          <path d={VISUAL_PATH} fill="none" stroke="#846a35" strokeWidth="1.75" strokeLinecap="round" />
          <path d={AUDIO_PATH} fill="none" stroke="#247859" strokeWidth="1.75" strokeLinecap="round" />

          {/* Moving cursor */}
          <line
            ref={scanLineRef}
            x1="170"
            y1="184"
            x2="170"
            y2="260"
            stroke="#153c30"
            strokeWidth="0.9"
            strokeOpacity="0.45"
          />
          <circle ref={scanVisDotRef} cx="170" cy="210" r="3" fill="#846a35" stroke="#dfeae2" strokeWidth="1" />
          <circle ref={scanAudDotRef} cx="170" cy="210" r="3" fill="#247859" stroke="#dfeae2" strokeWidth="1" />
        </g>

        {/* Section divider */}
        <line x1="24" y1="274" x2="536" y2="274" stroke="#c2d4c7" strokeWidth="0.85" />

        {/* ── MOMENT 4: DYNAMIC TIME WARPING SCIENCE ───────────────────────── */}
        <g>
          <text x="24" y="292" className="svg-kicker">
            04 · DYNAMIC TIME WARPING
          </text>
          <text x="406" y="292" className="svg-kicker">
            WARP PATH
          </text>

          {/* Top visual series track + bottom audio series track */}
          <line x1="28" y1="316" x2="356" y2="316" stroke="#846a35" strokeWidth="1.2" strokeOpacity="0.7" />
          <line x1="28" y1="366" x2="356" y2="366" stroke="#247859" strokeWidth="1.2" strokeOpacity="0.7" />

          <text x="28" y="309" className="svg-track-tag" fill="#70592a">
            v(t)
          </text>
          <text x="28" y="381" className="svg-track-tag" fill="#1d5f47">
            a(t)
          </text>

          {/* Correspondence rungs */}
          {DTW_RUNGS.map(({ idx, xv, xa }) => (
            <g key={idx}>
              <line
                ref={(el) => {
                  rungRefs.current[idx] = el;
                }}
                x1={xv}
                y1="318"
                x2={xa}
                y2="364"
                stroke={idx >= 7 ? '#8b6a3b' : '#85a692'}
                strokeWidth="0.95"
                opacity="0.68"
              />
              <circle cx={xv} cy="316" r="1.8" fill="#846a35" />
              <circle cx={xa} cy="366" r="1.8" fill="#247859" />
            </g>
          ))}

          {/* DTW Matrix box */}
          <rect
            x="406"
            y="298"
            width="116"
            height="82"
            rx="3"
            fill="#ebf3ed"
            fillOpacity="0.55"
            stroke="#b2c6b8"
            strokeWidth="0.9"
          />
          {/* Matrix subtle grid */}
          <path
            d="M 435 298 V 380 M 464 298 V 380 M 493 298 V 380 M 406 318 H 522 M 406 339 H 522 M 406 360 H 522"
            fill="none"
            stroke="#c5d6ca"
            strokeWidth="0.6"
          />
          {/* Identity y=x diagonal */}
          <line
            x1="406"
            y1="380"
            x2="522"
            y2="298"
            stroke="#7d9887"
            strokeWidth="0.85"
            strokeDasharray="2.5 2.5"
          />
          {/* Non-linear warp curve */}
          <path d={MATRIX_WARP_PATH} fill="none" stroke="#247859" strokeWidth="1.8" strokeLinecap="round" />
          <circle ref={matrixDotRef} cx="438" cy="357" r="3" fill="#153c30" stroke="#ebf3ed" strokeWidth="1.2" />
        </g>
      </svg>

      <div className="art-bottom">
        <div className="art-legend">
          <span>
            <i className="legend-dot visual" aria-hidden="true" /> Lip motion
          </span>
          <span>
            <i className="legend-dot audio" aria-hidden="true" /> Speech signal
          </span>
        </div>
        <a className="art-cue" href="#analysis">
          Test a real clip ↓
        </a>
      </div>
    </div>
  );
}
